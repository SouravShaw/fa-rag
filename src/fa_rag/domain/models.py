"""
Canonical Pydantic domain models and LangGraph `AnalysisState` schema (v2.6 — Phase 1).

Design invariants:
- `FindingSpec` stores replayable canonical keys (`{company_id}:{metric}:{period}:{basis}`)
  and immutable `chunk_id` links — never cached numeric figures.
- `DeltaSpec` carries an explicit signed `direction` (`up | down | flat`) bound to short
  aliases (`{{d:n}}`) so the Truth Verifier can catch directional verb/sign mismatches.
- `QuotedFigure` binds every narrative/concept figure to an immutable `chunk_id`, exact
  `value_text`, `text_origin`, and `is_historical_teaching_example` flag.
- `AnalysisState.clarify_count` is reset ONLY when `pending_clarification is None`.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

MAX_CHECKPOINT_FINDINGS = 250


def merge_by_key(
    existing: dict[str, FindingSpec] | None,
    updates: dict[str, FindingSpec] | None,
) -> dict[str, FindingSpec]:
    """
    LangGraph state reducer merging replayable `FindingSpec` entries by canonical key,
    bounded to the most recent `MAX_CHECKPOINT_FINDINGS` entries so long multi-turn
    PostgreSQL checkpoints never grow unboundedly ([MED-05]).
    """
    # Copy `existing` first so we never mutate the previous checkpoint's dict in place.
    merged = dict(existing or {})
    if updates:
        for k, v in updates.items():
            # Refresh insertion recency on repeated keys
            merged.pop(k, None)
            merged[k] = v
    if len(merged) > MAX_CHECKPOINT_FINDINGS:
        overflow = len(merged) - MAX_CHECKPOINT_FINDINGS
        for old_k in list(merged.keys())[:overflow]:
            merged.pop(old_k, None)
    return merged


# =====================================================================
# 1. INTAKE & ROUTING MODELS
# =====================================================================


class RawIntakeResult(BaseModel):
    """
    Output of `coupled_intake` — causal ordering puts `standalone_query` first.

    Why `standalone_query` is first: LLM structured output generates fields top-to-bottom,
    so rewriting anaphoric follow-ups (e.g., "What about its debt?") into a self-contained
    query first improves downstream classification of `intent`, `raw_metrics`, and `basis`.

    Example:
        RawIntakeResult(
            standalone_query="What is TCS's consolidated ROE for FY26?",
            intent="metric",
            company_action="keep_active",
            raw_company_mentions=["TCS"],
            raw_period_phrases=["FY26"],
            raw_metrics=["ROE"],
            basis="consolidated",
        )
    """

    # Self-contained rewrite of the user's message with pronouns/context resolved.
    standalone_query: str
    # High-level query classification used to route into one of the 6 LangGraph lanes.
    intent: Literal[
        "concept",
        "metric",
        "screen",
        "compare",
        "report",
        "filings_or_news",
        "multi_part",
        "summarize_thread",
    ] = "concept"
    # How this turn updates `AnalysisState.active_company` / `compare_with`.
    company_action: Literal["keep_active", "switch_active", "add_comparison", "none"] = "none"
    # Unresolved entity strings as written by the user (e.g., ["HDFC Bank", "ICICI"]).
    raw_company_mentions: list[str] = Field(default_factory=list)
    # Unresolved time expressions (e.g., ["FY26", "last 4 quarters", "Q2"]).
    raw_period_phrases: list[str] = Field(default_factory=list)
    # Unresolved metric names/aliases (e.g., ["PAT", "D/E", "NIM"]).
    raw_metrics: list[str] = Field(default_factory=list)
    # Explicit accounting basis requested, or "unspecified" to fall back to company default.
    basis: Literal["consolidated", "standalone", "unspecified"] = "unspecified"
    # True when the query requires spot market price / valuation multiples (e.g., P/E, EV).
    needs_live_price: bool = False
    # Optional note if the intake LLM detected ambiguous ticker, period, or metric phrasing.
    llm_ambiguity_note: str | None = None


class CompanyInfo(BaseModel):
    """
    Resolved company master metadata from PostgreSQL `companies`.

    Drives taxonomy-specific rules (e.g., `bank_igaap` blocks EBITDA and defaults to
    `standalone`; `has_nbfc_subsidiary=True` blocks consolidated EV/EBITDA and forces SOTP).

    Example:
        CompanyInfo(
            company_id="HDFCBANK",
            name="HDFC Bank Ltd.",
            nse_symbol="HDFCBANK",
            sector="Financial Services",
            industry="Private Sector Bank",
            company_type="bank",
            taxonomy_type="bank_igaap",
            analysis_archetype="bank",
            default_basis="standalone",
        )
    """

    company_id: str  # Canonical primary key in `companies` (usually NSE symbol)
    name: str
    nse_symbol: str
    sector: str
    industry: str
    company_type: Literal["non_financial", "bank", "nbfc", "insurer"]
    # Determines which XBRL/accounting taxonomy and metric mapping rules apply.
    taxonomy_type: Literal["c_and_i_indas", "nbfc_indas", "bank_igaap", "insurer_irdai_indas117"]
    # Maps to `config/archetype_skills.yaml` (e.g., "core_compounder", "bank", "psu_utility").
    analysis_archetype: str
    # Default reporting basis when the user does not specify consolidated vs. standalone.
    default_basis: Literal["consolidated", "standalone"]
    has_listed_subsidiaries: bool = False
    # True for conglomerates (e.g., BAJAJFINSV) with lending arms that distort EV/EBITDA.
    has_nbfc_subsidiary: bool = False
    status: str = "active_nifty50"


class ResolvedTurn(BaseModel):
    """
    Deterministic barrier-join result from `resolve_and_merge`.

    Merges `RawIntakeResult` with PostgreSQL master data, active thread state, and
    point-in-time (`as_of_date`) availability checks before retrieval or compute runs.

    Example:
        ResolvedTurn(
            standalone_query="Compare TCS and INFY FY26 PAT",
            intent="compare",
            company_ids=["TCS", "INFY"],
            resolved_periods=["FY26"],
            basis_by_company={"TCS": "consolidated", "INFY": "consolidated"},
            normalized_metrics=["pat"],
        )
    """

    standalone_query: str
    intent: str
    # Canonical company IDs in display order (active company first for comparisons).
    company_ids: list[str] = Field(default_factory=list)
    companies: dict[str, CompanyInfo] = Field(default_factory=dict)
    # Canonical period labels (e.g., ["FY26", "Q3FY26"]); empty if none resolved yet.
    resolved_periods: list[str] = Field(default_factory=list)
    # Per-company resolved basis (respecting `CompanyInfo.default_basis` & user overrides).
    basis_by_company: dict[str, Literal["consolidated", "standalone"]] = Field(default_factory=dict)
    # Canonical metric slugs matching `compute.py` / SQL columns (e.g., ["pat", "roe"]).
    normalized_metrics: list[str] = Field(default_factory=list)
    # Maps missing `(company/period/metric)` keys to human-readable gap explanations.
    coverage_gaps: dict[str, str] = Field(default_factory=dict)
    data_stale: bool = False
    # Populated when routing to the `clarify` lane (e.g., ambiguous ticker or missing period).
    clarification_prompt: str | None = None
    clarify_options: list[dict[str, str]] = Field(default_factory=list)
    # Company names mentioned by the user that are outside the Nifty 50 POC universe.
    out_of_scope_companies: list[str] = Field(default_factory=list)
    # Structured filter predicates when `intent == "screen"` (e.g., {"sector": "IT"}).
    screen_filter: dict[str, Any] | None = None


# =====================================================================
# 2. RETRIEVAL, COMPUTE STAGE & VERIFICATION MODELS
# =====================================================================


class ConceptPassage(BaseModel):
    """
    Retrieved grounded passage from `collection='concepts'` (Varsity + Lectures),
    `collection='filings'` (Annual Reports + Concalls + Self-Route sections), or
    quarantined `[Unaudited External News]`.

    Carries both the exact child chunk (`text`) for span-level `QuotedFigure` verification
    and a wider neighbor/parent window (`expanded_text`) for LLM reading comprehension.
    """

    chunk_id: str
    doc_id: str
    collection: Literal["concepts", "filings", "news"] = "concepts"
    source_name: Literal[
        "zerodha_varsity",
        "custom_lecture",
        "exchange",
        "nse",
        "bse",
        "company_ir",
        "external_news",
    ]
    doc_type: str
    chunk_type: str
    company_id: str | None = None
    fiscal_year: str | None = None
    fiscal_quarter: str | None = None
    canonical_tag: str | None = None
    speaker: str | None = None
    speaker_role: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    published_on: date | None = None
    url: str | None = None
    trust_tier: Literal["semi_trusted", "untrusted_news"] = "semi_trusted"
    title: str | None = None
    section: str | None = None
    chapter_no: int | None = None
    locator: str | None = None  # Page number, slide index, or URL anchor
    breadcrumb: str | None = None  # Hierarchical heading path (e.g., "Module 3 > Ch 12 > ROE")
    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] = "html"
    text: str  # Raw canonical text checked by QuotedFigure span verifier
    expanded_text: str  # Neighbor window [child-1, child, child+1] or full parent for tables
    rrf_score: float = 0.0  # Reciprocal Rank Fusion score combining vector + FTS ranks
    vector_score: float | None = None
    fts_score: float | None = None
    rerank_score: float | None = None


class DeltaSpec(BaseModel):
    """
    Signed comparison object bound to `{{d:n}}` for directional sign verification.

    The Answer node writes `{{d:1}}` in prose instead of computing differences itself;
    the Truth Verifier checks that nearby directional verbs ("rose", "fell", "flat")
    agree with `direction`.

    Example:
        DeltaSpec(
            alias="{{d:1}}",
            label="TCS vs INFY (pat, FY26)",
            from_key="INFY:pat:FY26:consolidated",
            to_key="TCS:pat:FY26:consolidated",
            abs_delta=20000.0,
            pct_delta=76.92,
            unit="inr_crore",
            direction="up",
            formatted="+₹20,000.00 Cr (+76.92%)",
            comparison_basis="peer_diff",
        )
    """

    alias: str  # e.g. "{{d:1}}"
    label: str
    from_key: str  # Baseline canonical key (`prior_period` or `peer_2`)
    to_key: str  # Target canonical key (`current_period` or `peer_1`)
    abs_delta: float  # `to_value - from_value`
    pct_delta: float | None = None  # `None` when `from_value <= 0` or unit is already a ratio/%
    unit: str = "inr_crore"
    direction: Literal["up", "down", "flat"]
    formatted: str
    comparison_basis: (
        Literal[
            "annual_yoy",  # 12M FY vs prior 12M FY
            "same_quarter_yoy",  # e.g. Q3FY26 vs Q3FY25 (avoids seasonality distortion)
            "half_yearly_yoy",  # e.g. H1FY27 vs H1FY26 (12M Same-Half YoY for Reg-33 BS ratios)
            "sequential_qoq",  # e.g. Q3FY26 vs Q2FY26
            "sequential_qoq_fallback",  # Used when same-quarter YoY prior is unavailable
            "sequential_hoh",  # e.g. H2FY26 vs H1FY26 (6M sequential half-on-half)
            "ttm_yoy",  # Trailing Twelve Months YoY
            "peer_diff",  # Cross-company comparison within the same period & duration bucket
        ]
        | None
    ) = None


class ComputeFact(BaseModel):
    """
    Verified SQL or computed numeric fact bound to `{{f:n}}` or `{{c:n}}`.

    Enforces Zero LLM Arithmetic: SQL rows get `{{f:n}}` (`source="sql"`) and derived
    ratios/margins get `{{c:n}}` (`source="calc"`). Qualitative threshold evaluations
    (e.g., "healthy", "elevated") are attached in `status_tag` so prose never states
    raw benchmark numbers like `> 15%`.

    Example:
        ComputeFact(
            alias="{{f:1}}",
            canonical_key="TCS:pat:FY26:consolidated",
            source="sql",
            company_id="TCS",
            metric="pat",
            period="FY26",
            basis="consolidated",
            value=46000.0,
            unit="inr_crore",
            formatted="₹46,000.00 Cr",
            status="reported",
        )
    """

    alias: str  # "{{f:1}}" (SQL fact) or "{{c:1}}" (computed ratio/metric)
    canonical_key: str  # "{company_id}:{metric}:{period}:{basis}"
    source: Literal["sql", "calc"]
    company_id: str
    metric: str
    period: str
    basis: Literal["consolidated", "standalone"]
    value: float | None = None  # `None` when `status` is `nm_negative_denom` or blocked
    unit: str
    formatted: str
    accounting_standard: str | None = None  # e.g., "ind_as_ci", "irdai_schedule_ii"
    source_doc_id: str | None = None
    available_from: date | None = None  # Point-in-time filing publication date
    period_end: date | None = None
    period_months: int | None = None  # 3 (quarter), 6 (half-year), 9 (9M), or 12 (FY)
    status: Literal["computed", "reported", "nm_negative_denom", "blocked_by_archetype"] = "reported"
    # Qualitative benchmark tag from `skills.py` (e.g., "strong", "watch", "elevated").
    status_tag: str | None = None
    peer_percentile_band: str | None = None
    note: str | None = None


class ComputeOutput(BaseModel):
    """
    Full deterministic output of `compute_stage` passed to `answer` & `verifier_and_renderer`.

    If `grounding_state == "S0"`, the Answer node must abstain rather than fabricate
    numbers (e.g., when all requested metrics are missing or blocked by archetype).

    Example:
        ComputeOutput(
            grounding_state="grounded",
            facts=[...],
            deltas=[...],
            alias_map={"{{f:1}}": "₹46,000.00 Cr", "{{d:1}}": "+₹20,000.00 Cr (+76.92%)"},
        )
    """

    grounding_state: Literal["S0", "grounded"]
    abstention_reason: str | None = None
    facts: list[ComputeFact] = Field(default_factory=list)
    deltas: list[DeltaSpec] = Field(default_factory=list)
    alias_map: dict[str, str] = Field(default_factory=dict)  # "{{f:1}}" -> "₹3,32,861.00 Cr"
    # Explanations for metrics suppressed by archetype rules (e.g., EBITDA for banks).
    blocked_notices: list[str] = Field(default_factory=list)
    # Cross-period seam alerts from `methodology_seams.yaml` (e.g., Ind-AS 116, DDT 2020).
    methodology_warnings: list[str] = Field(default_factory=list)
    coverage_gaps: dict[str, str] = Field(default_factory=dict)
    markdown_tables: list[str] = Field(default_factory=list)
    findings: dict[str, FindingSpec] = Field(default_factory=dict)


class QuotedFigure(BaseModel):
    """
    Context-bound figure quoted from Varsity, Custom Lecture, or Filing text.

    Every bare number permitted in a concept/filing quote must be registered here; the
    Truth Verifier checks that `value_text` literally appears in the referenced `chunk_id`
    and flags `is_historical_teaching_example` (e.g., pre-2020 DDT examples in Varsity).

    Example:
        QuotedFigure(
            source_type="varsity",
            value_text="15%",
            about_entity="illustrative company",
            about_metric="ROE",
            about_period="teaching example",
            chunk_id="varsity_fa_ch12_p04",
            doc_id="varsity_fundamental_analysis",
            page_or_chapter="Ch. 12",
            is_historical_teaching_example=True,
        )
    """

    source_type: Literal["filing", "concall", "annual_report", "news", "varsity", "lecture"]
    value_text: str  # Exact substring as it appears in the source chunk
    about_entity: str
    about_metric: str
    about_period: str
    chunk_id: str
    doc_id: str
    page_or_chapter: str
    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] = "html"
    is_forward_looking: bool = False
    is_historical_teaching_example: bool = False


class StructuredAnswer(BaseModel):
    """
    Tool-less Answer node structured output verified before rendering.

    Bear-Case-Before-Verdict causal ordering: `risks_and_bear_case` and `thesis_breaker`
    precede `sentences` in the JSON schema so report/research turns enumerate forensic risks
    and downside scenarios BEFORE synthesizing the summary stance.

    Example:
        StructuredAnswer(
            sentences=["TCS reported consolidated PAT of {{f:1}} in FY26."],
            citations=["doc:tcs_fy26_xbrl"],
        )
    """

    risks_and_bear_case: list[str] = Field(
        default_factory=list,
        description=(
            "For report/research/compare turns, enumerate forensic red flags, peak-margin "
            "mean-reversion risks, and downturn stress points FIRST (using ONLY aliases, "
            "never bare financial numbers). Leave empty on simple lookup/learn turns."
        ),
    )
    thesis_breaker: str | None = Field(
        default=None,
        description=(
            "For report/research turns, one concrete falsifiable condition that would break "
            "the investment thesis (zero bare financial numbers)."
        ),
    )
    sentences: list[str] = Field(
        description=(
            "Ordered explanation sentences using ONLY {{f:n}}, {{c:n}}, {{d:n}} aliases for "
            "audited SQL/computed numbers — never bare financial quantities."
        )
    )
    quoted_figures: list[QuotedFigure] = Field(default_factory=list)
    citations: list[str] = Field(
        default_factory=list,
        description=(
            "Only exact retrieved passage doc_id/chunk_id/title or 'SEBI Reg-33 XBRL / PostgreSQL'; "
            "never invent file paths or external URLs."
        ),
    )
    illustrative_example: str | None = Field(
        default=None,
        description=(
            "Optional synthetic toy math walkthrough ONLY when company_ids is empty "
            "(pure concept explanation)."
        ),
    )


class VerificationReport(BaseModel):
    """
    Multi-layer Truth Verifier audit result.

    Reports which sentence indices failed verification (unresolved aliases, bare numbers
    on company turns, directional mismatches on `{{d:n}}`, or unverified `QuotedFigure`
    spans) so `verifier_and_renderer` can strip bad sentences or trigger regeneration.

    Example:
        VerificationReport(
            passed=False,
            failed_sentence_indices=[2],
            reasons=["Sentence 2 contains bare number '18.5%' without alias."],
            stripped_count=1,
        )
    """

    passed: bool
    failed_sentence_indices: list[int] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    stripped_count: int = 0
    unverified_quotes: list[str] = Field(default_factory=list)
    temporal_leak_detected: bool = False  # True if post-`as_of_date` data leaked into prose
    causal_nli_flags: int = 0  # Count of ungrounded causal ("because/driven by") claims flagged


class FindingSpec(BaseModel):
    """
    Immutable replayable finding reference stored in long-term thread state.

    Stores *how* to re-derive or re-fetch a claim (`key`, `metric_or_op`, `data_version`)
    rather than caching raw numbers in thread memory, keeping multi-turn state auditable.

    Example:
        FindingSpec(
            key="TCS:pat:FY26:consolidated",
            source="sql",
            metric_or_op="pat",
            inputs=[],
            data_version="2026-06-01",
            turn_no=1,
        )
    """

    key: str  # f"{company_id}:{metric}:{period}:{basis}"
    source: Literal["sql", "calc", "quote"]
    metric_or_op: str
    inputs: list[str] = Field(default_factory=list)  # Upstream canonical keys for `calc`
    chunk_id: str | None = None  # Populated when `source == "quote"`
    data_version: str
    turn_no: int
    claim: str | None = None


# =====================================================================
# 2B. PHASE 4 QGLP REPORT DAG & SAVED REPORT MODELS
# =====================================================================

SectionStance = Literal["strength", "neutral", "watch", "risk", "coverage_gated"]

ReportSectionId = Literal[
    "executive_summary",
    "snapshot_macro",
    "quality_moat",
    "financial_trends_capital_allocation",
    "earnings_quality_balance_sheet",
    "valuation",
    "peer_comparison",
    "forensics_red_flags",
    "recent_events_news",
    "varsity_lecture_concepts",
]


class ReportSectionDraft(BaseModel):
    """
    Tool-less structured draft for a single Report DAG section (Sections 2..10).

    Enforces Bear-First causal ordering (`risks_and_bear_points` before
    `bull_and_strength_points` and `sentences`) and strict alias-only numeric discipline.
    """

    stance: Literal["strength", "neutral", "watch", "risk"] = "neutral"
    risks_and_bear_points: list[str] = Field(
        default_factory=list,
        description=(
            "Section-specific downside risks, forensic flags, or corpus limitations "
            "(strictly alias-only: {{f:n}}, {{c:n}}, {{d:n}}; zero bare financial numbers)."
        ),
    )
    bull_and_strength_points: list[str] = Field(
        default_factory=list,
        description=(
            "Section-specific structural strengths or favorable capital/operating trends "
            "(strictly alias-only; zero bare financial numbers)."
        ),
    )
    sentences: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered analytical narrative sentences for this section using ONLY "
            "{{f:n}}, {{c:n}}, {{d:n}} aliases — never bare financial quantities or target prices."
        ),
    )
    quoted_figures: list[QuotedFigure] = Field(default_factory=list)
    citations: list[str] = Field(
        default_factory=list,
        description=(
            "Only exact retrieved passage doc_id/chunk_id/title or 'SEBI Reg-33 XBRL / PostgreSQL'; "
            "never invent file paths or external URLs."
        ),
    )


class ExecutiveSummaryDraft(BaseModel):
    """
    Tool-less structured draft for Section 1 (`Executive Summary`), synthesized LAST
    from completed `SectionOutput` structs + the Shared Canonical Fact Sheet.
    """

    qglp_quality_grade: Literal["strong", "moderate", "weak", "insufficient_data"] = "moderate"
    qglp_growth_grade: Literal["strong", "moderate", "weak", "insufficient_data"] = "moderate"
    qglp_longevity_grade: Literal["strong", "moderate", "weak", "insufficient_data"] = "moderate"
    qglp_price_discipline: Literal[
        "attractive_expectations",
        "fair_expectations",
        "demanding_expectations",
        "cyclical_or_special_situation",
    ] = "fair_expectations"
    bear_case: list[str] = Field(
        default_factory=list,
        description=(
            "Balanced Bear Case bullets drawing from risk/watch sections, forensic flags, "
            "concall Q&A pushback, and adverse valuation spreads (strictly alias-only)."
        ),
    )
    thesis_breaker: str = Field(
        description=(
            "One concrete falsifiable condition that would break the investment thesis "
            "(zero bare financial numbers)."
        ),
    )
    bull_case: list[str] = Field(
        default_factory=list,
        description=(
            "Balanced Bull Case bullets drawing from strength sections, moat durability, "
            "and capital efficiency (strictly alias-only)."
        ),
    )
    verdict_sentences: list[str] = Field(
        default_factory=list,
        description=(
            "Executive synthesis sentences summarizing QGLP scorecard & expectations "
            "without emitting a single point-estimate Target Price (strictly alias-only)."
        ),
    )
    quoted_figures: list[QuotedFigure] = Field(default_factory=list)
    citations: list[str] = Field(
        default_factory=list,
        description=(
            "Only exact retrieved passage doc_id/chunk_id/title or 'SEBI Reg-33 XBRL / PostgreSQL'; "
            "never invent file paths or external URLs."
        ),
    )


class SectionOutput(BaseModel):
    """Completed, Truth-Verifier-audited output of one Report DAG section (1..10)."""

    section_no: int
    section_id: ReportSectionId
    title: str
    stance: SectionStance = "neutral"
    stance_adjusted_by_consistency_check: bool = False
    stance_adjustment_note: str | None = None
    coverage_gated_s0: bool = False
    degraded_sql_fallback: bool = False
    rendered_markdown: str
    bull_points: list[str] = Field(default_factory=list)
    bear_points: list[str] = Field(default_factory=list)
    markdown_tables: list[str] = Field(default_factory=list)
    verification: VerificationReport | None = None


class SavedReportPayload(BaseModel):
    """Serializable Phase 4 QGLP Report DAG artifact persisted in PostgreSQL `saved_reports`."""

    report_id: str
    user_id: str = "poc_default"
    company_id: str
    company_name: str
    analysis_archetype: str
    taxonomy_type: str
    basis: Literal["consolidated", "standalone"]
    has_nbfc_subsidiary: bool = False
    as_of_date: date
    data_version: str
    explicit_cache_used: bool = False
    explicit_cache_name: str | None = None
    explicit_cache_hit_rate: float = 0.0
    qglp_scorecard: dict[str, str] = Field(default_factory=dict)
    stance_consistency_notes: list[str] = Field(default_factory=list)
    sections: list[SectionOutput] = Field(default_factory=list)
    final_markdown: str


# =====================================================================
# 3. LANGGRAPH STATE SCHEMA (`AnalysisState`)
# =====================================================================


class AnalysisState(TypedDict, total=False):
    """
    Persistent + per-turn scratchpad state for the 6-lane LangGraph StateGraph.

    Persistent fields (above the scratchpad comment) survive across turns in the
    PostgreSQL checkpointer; per-turn scratchpad fields are cleared at `turn_start`
    (with `clarify_count` preserved while `pending_clarification` is active).
    """

    # --- Persistent conversation & analytical context ---
    messages: Annotated[list[Any], add_messages]  # LangGraph append-only chat history
    summary: str  # Rolling conversation summary for long threads
    as_of_date: date  # Point-in-time cutoff enforced on every SQL/retrieval read
    active_company: str | None  # Primary company_id in focus (e.g., "TCS")
    compare_with: list[str]  # Secondary company_ids for peer comparisons
    periods: list[str]  # Active period scope (e.g., ["FY26", "FY25"])
    basis: str  # Current active basis ("consolidated" | "standalone")
    metrics: list[str]  # Active metric slugs carried across follow-ups
    data_version: str  # Snapshot/ingestion version tag for FindingSpec replayability
    turn_no: int  # Monotonic 1-based turn counter
    findings: Annotated[dict[str, FindingSpec], merge_by_key]  # Replayable claim registry

    # --- Per-turn scratchpad (reset at `turn_start`, preserving `clarify_count` across resumes) ---
    user_query: str  # Raw user input for the current turn
    lane: Literal[
        "clarify", "degraded_sql", "learn", "lookup", "research", "report"
    ]
    raw_intake: RawIntakeResult | None
    resolved_turn: ResolvedTurn | None
    turn_evidence: dict[str, list[dict[str, Any]]]  # Retrieved passages keyed by source bucket
    compute_output: ComputeOutput | None
    draft_answer: StructuredAnswer | None
    verification: VerificationReport | None
    verifier_regen_count: int  # Tracks Answer regeneration attempts on verifier failure
    final_response: str  # Rendered user-facing markdown after alias substitution
    pending_clarification: str | None  # Non-None when paused awaiting user disambiguation
    clarify_count: int  # Consecutive clarify turns; resets ONLY when pending_clarification is None
    escalated_from_fast_path: bool  # True if lookup/fast path escalated to research/report
    intake_degraded: bool  # True if LLM intake failed and deterministic fallback ran
    node_timings: dict[str, int]  # Per-node execution latency in milliseconds
    usage_telemetry: dict[str, Any]  # Per-node LLM token & cache usage telemetry
    tool_calls: list[dict[str, Any]]  # Executed repository/retrieval tool telemetry
    error_code: str | None  # Non-None when a graceful degradation fallback occurred
    deadline_hit: bool  # True if an intake or answer timeout deadline tripped
    rerank_ms: int  # Cross-encoder reranker latency in milliseconds
    rerank_top_score: float | None  # Highest cross-encoder score across retrieved passages
    grader_outcome: str | None  # 'skipped_sql'|'pass_threshold'|'fail_threshold'|'llm_pass'|'llm_retry'|'self_route_lc'
    grader_retries: int  # Number of retrieval filter-relaxation / Self-Route escalations
    saved_report: SavedReportPayload | None  # Completed Phase 4 QGLP Report DAG artifact
