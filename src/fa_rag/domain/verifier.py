"""
Multi-Layer Truth Verifier & Sentence Renderer (Phase 1).

Design invariants (v2.6):
- **Alias resolution:** Every `{{f:n}}`, `{{c:n}}`, `{{d:n}}` must exist in `ComputeOutput.alias_map`.
- **Directional sign check (`{{d:n}}`):** Flags sentences whose directional verbs
  (*rose/grew/expanded/higher* vs *fell/declined/contracted/lower*) contradict `DeltaSpec.direction`.
- **Context-bound `QuotedFigure` span verification:** Normalizes whitespace, Indian
  commas (`1,23,456`), `(123)` negatives, and unit abbreviations (`Cr.` <-> `Crores`)
  without rescaling numbers, verifying verbatim presence strictly in raw `chunks.text`.
- **Statutory-safe financial quantity detector:** Flags bare un-aliased financial numbers
  (`₹5,000 Cr`, `14.5%`, `18.2x`, `250 bps`) while natively permitting statutory/domain
  codes (`CARO 3(ii)(b)`, `SEBI Reg 23(9)`, `Reg 30/31`, `Ind-AS 116`, `Ind-AS 117`,
  `ADT-4`, `Form 483`, `5G`, `2W/4W`, `AA+`, `Big 4`, `FY26`, `Q2FY27`, `Chapter 9`).
- **Post-`:as_of` temporal-leak check:** On back-dated queries, catches years/FYs strictly
  after `as_of_date`.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from datetime import date

from fa_rag.domain.camel import sanitize_markdown_output
from fa_rag.domain.models import (
    ComputeFact,
    ComputeOutput,
    ConceptPassage,
    DeltaSpec,
    QuotedFigure,
    StructuredAnswer,
    VerificationReport,
)

# =====================================================================
# 1. STATUTORY-SAFE FINANCIAL QUANTITY DETECTOR
# =====================================================================

_ALIAS_RE = re.compile(r"\{\{[fcd]:\d+\}\}")

# Statutory, accounting, regulatory, domain & period identifiers natively allowed in prose.
# Crucial: the calendar-year branch uses negative lookbehind/lookahead so bare rupee/crore
# figures like `₹2045 Cr` or `1998 crore` are NEVER mistakenly scrubbed as calendar years.
_STATUTORY_ALLOW_RE = re.compile(
    r"(?:"
    r"\bCARO\s*\d*(?:\s*\(\w+\))*|"
    r"\bSEBI\s+(?:LODR\s+|SAST\s+|PIT\s+)?Reg(?:ulation)?s?\s*\d+(?:\(\d+\))?(?:\([a-z]+\))*|"
    r"\bReg(?:ulation)?s?\s*\d+(?:\(\d+\))?(?:\([a-z]+\))*|"
    r"\bInd[- ]?AS\s*\d+|"
    r"\bIFRS\s*\d+|"
    r"\bSchedule\s+(?:II|III|VI|XII)|"
    r"\bDivision\s+(?:I|II|III)\b|"
    r"\bADT[- ]?\d+|"
    r"\bForm\s+\d+[A-Z-]*|"
    r"\bSection\s+\d+[A-Z]*(?:\(\d+\))*|"
    r"\bRule\s+\d+[A-Z]*(?:\(\d+\))*|"
    r"\bTier[- ]?[12]\b|"
    r"\bCET1\b|\bAT1\b|"
    r"\bBasel\s*(?:II|III|IV)\b|"
    r"\bSMA[- ]?[012]\b|"
    r"\bStage[- ]?[123]\b|"
    r"\bPhase\s+\d+|"
    r"\bChapter\s+\d+|"
    r"\bLecture\s+\d+(?:\s+of\s+\d+)?|"
    r"\bv\d+(?:\.\d+)+\b|"
    r"\bNifty\s*(?:50|100|200|500)\b|"
    r"\bSensex\s*(?:30|50)\b|"
    r"\bBig\s*4\b|"
    r"\bCOVID[- ]?19\b|"
    r"\b[2345]G\b|"
    r"\b[234]W\b|"
    r"\b5[- ]?Source\b|"
    r"\b(?:Q[1-4]|H[12])?FY\d{2,4}\b|"
    r"\b\d{4}-\d{2}-\d{2}\b|"
    r"(?<!₹)(?<!\$)(?<!Rs\.\s)(?<!Rs\s)(?<!INR\s)(?<!USD\s)"
    r"\b(?:19|20)\d{2}(?:[-–]\d{2,4})?\b"
    r"(?!\s*(?:Cr\.?\b|Crores?\b|Lakhs?\b|Lacs?\b|Mn\b|Bn\b|million\b|billion\b|%|percent\b|per\s+cent\b|bps\b|basis\s+points?\b|pp\b|x\b|times\b|days?\b|rupees?\b|per\s+share\b|points?\b))|"
    r"\b[A-Z]{1,3}[+-]\b"
    r")",
    re.IGNORECASE,
)

# Bare un-aliased financial quantities:
# 1. Currency + number (`₹5,000 Cr`, `$12.5`)
# 2. Number + financial/time/per-share unit (`18.5%`, `22.4x`, `42 days`, `64.85 per share`, `4250 rupees`, `120 points`)
# 3. Financial metric context + unitless number (`P/E of 28`, `solvency ratio of 1.9`, `M-Score of -2.4`, `target price of 1800`)
# 4. Standalone decimals (`-2.45`, `18.5`) or comma-formatted numbers (`1,23,456`, `45,000`)
_BARE_FIN_QTY_RE = re.compile(
    r"(?:"
    r"(?:₹|Rs\.?|INR|\$|USD|EUR|GBP)\s*[-+]?\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:Cr\.?|Crores?|Lakhs?|Lacs?|Mn|Bn|million|billion|T|K))?|"
    r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?\s*"
    r"(?:%|percent\b|per\s+cent\b|percentage\s+points?\b|bps\b|basis\s+points?\b|"
    r"pp\b|Cr\.?\b|Crores?\b|Lakhs?\b|Lacs?\b|Mn\b|Bn\b|million\b|billion\b|"
    r"x\b|times\b|days?\b|rupees?\b|per\s+share\b|points?\b)|"
    r"\b(?:P/E|P/B|P/BV|P/ABV|EV/EBITDA|D/E|ROE|ROCE|ROIC|EPS|DPS|BVPS|PAT|EBITDA|EBIT|"
    r"NII|NIM|GNPA|NNPA|PCR|CRAR|M[- ]?Score|solvency(?:\s+ratio)?|interest\s+coverage|"
    r"coverage\s+ratio|margin|target\s+price|price\s+target|fair\s+value|multiple|ratio|"
    r"score|spread|yield|discount|WACC|CAGR|Sharpe|Sortino|drawdown|volatility|beta|CCC)\b"
    r"\s*(?:of|at|is|was|were|stood\s+at|near|around|roughly|about|below|above|under|over|"
    r"exceeds?|exceeded|to|=|:|<|>|<=|>=)?\s*[-+]?\d[\d,]*(?:\.\d+)?\b|"
    r"(?<![A-Za-z0-9_.])(?:[-+]?\d[\d,]*\.\d+|\d{1,3}(?:,\d{2,3})+)(?![A-Za-z0-9_])|"
    r"(?<![A-Za-z0-9_])\d{2,7}\s+(?:stores?\b|outlets?\b|branches?\b|employees?\b|"
    r"headcount\b|clients?\b|plants?\b|orders?\b|aircrafts?\b|beds?\b|mw\b|gw\b|mtpa\b|tonnes?\b)|"
    r"\b(?:headcount|workforce|employees?|stores?|branches?|clients?|order\s+book)\s+(?:of|at|reached|stood\s+at)\s+\d{2,7}\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?\s+"
    r"(?:percent\b|per\s+cent\b|percentage\s+points?\b|basis\s+points?\b|bps\b|crores?\b|lakhs?\b|times\b)"
    r")",
    re.IGNORECASE,
)

# Spec v2.6: Live company turns must NEVER emit a single point-estimate Target Price.
_TARGET_PRICE_RE = re.compile(
    r"\b(?:target\s+price|price\s+target|fair\s+value\s+target|12[- ]?(?:month|m)\s+target)\b",
    re.IGNORECASE,
)
_TARGET_PRICE_DISCLAIMER_RE = re.compile(
    r"\b(?:no|not|without|never|avoid(?:ing)?|rather\s+than|instead\s+of|anchoring\s+on\s+a\s+single|"
    r"do\s+not\s+(?:emit|set|issue|provide|assign)|does\s+not\s+(?:emit|set|issue|provide|assign)|"
    r"refrain\s+from\s+(?:emitting|issuing|setting))\b.{0,48}"
    r"\b(?:single\s+|point[- ]estimate\s+)?(?:target\s+price|price\s+target|fair\s+value\s+target)",
    re.IGNORECASE,
)


def detect_target_price_violation(text: str, *, company_ids: list[str]) -> list[str]:
    """
    Enforce Spec v2.6 / AGENTS.md Rule 5: never emit a single point-estimate Target Price
    on live company turns (use Reverse-DCF implied expectations, SOTP sensitivity bands,
    or peer multiple ranges instead). Pure conceptual turns (`company_ids == []`) are exempt.

    Evaluates EACH occurrence locally so a disclaimer in Section 1 can never globally
    suppress a leaked Target Price in Section 9 ([NEW-03]).
    """
    if not company_ids:
        return []
    for match in _TARGET_PRICE_RE.finditer(text):
        win_start = max(0, match.start() - 64)
        win_end = min(len(text), match.end() + 24)
        local_window = text[win_start:win_end]
        if _TARGET_PRICE_DISCLAIMER_RE.search(local_window):
            continue
        return [
            (
                "Spec v2.6 violation: single point-estimate Target Price emitted on a live company turn "
                "(use Reverse-DCF implied expectations, SOTP sensitivity bands, or peer multiple ranges)."
            )
        ]
    return []


def find_bare_financial_quantities(
    sentence: str,
    *,
    allowed_quote_texts: list[str] | None = None,
) -> list[str]:
    """
    Detect un-aliased bare financial quantities in a sentence while permitting
    `{{f:n}}`/`{{c:n}}`/`{{d:n}}` aliases, verified `QuotedFigure` spans, and
    Indian statutory/domain identifiers (`CARO 3(ii)(b)`, `Reg 23(9)`, `Ind-AS 116`, `5G`, etc.).

    Scrubbing order matters:
    1. Replace `{{f:n}}`/`{{c:n}}`/`{{d:n}}` aliases first.
    2. Remove verified `QuotedFigure` spans so verbatim passage numbers are preserved.
    3. Remove statutory/domain codes (`_STATUTORY_ALLOW_RE`) before running `_BARE_FIN_QTY_RE`.

    Example:
        >>> find_bare_financial_quantities("Under Ind-AS 116, ROE was {{f:0}}.")
        []
        >>> find_bare_financial_quantities("ROE expanded to 18.5% in FY26.")
        ['18.5%']
    """
    scrubbed = _ALIAS_RE.sub(" ", sentence)
    for qt in allowed_quote_texts or []:
        if qt and qt in scrubbed:
            scrubbed = scrubbed.replace(qt, " ")
    scrubbed = _STATUTORY_ALLOW_RE.sub(" ", scrubbed)
    return [m.group(0).strip() for m in _BARE_FIN_QTY_RE.finditer(scrubbed)]


def verify_summary_zero_bare_numbers(summary_text: str) -> str:
    """
    Post-turn compaction digit guard (Spec §6.1 / §8.2): strip any bare un-aliased
    financial quantities from rolling thread `summary` text while preserving statutory
    identifiers (`Ind-AS 116`, `CARO 3(ii)(b)`, `FY26`, `Q2FY27`, `Nifty 50`) and
    metadata counters (`total_findings=4`).
    """
    if not summary_text:
        return ""

    protected_tokens: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        idx = len(protected_tokens)
        protected_tokens.append(match.group(0))
        return f"__STATTOK_{idx}__"

    staged = _ALIAS_RE.sub(_stash, summary_text)
    staged = _STATUTORY_ALLOW_RE.sub(_stash, staged)
    cleaned = _BARE_FIN_QTY_RE.sub("[redacted-figure]", staged)
    for idx, tok in enumerate(protected_tokens):
        cleaned = cleaned.replace(f"__STATTOK_{idx}__", tok)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


# =====================================================================
# 2B. CAUSAL-SENTENCE NLI ENTAILMENT GUARD (Phase 3)
# =====================================================================

_CAUSAL_CONNECTOR_RE = re.compile(
    r"\b(?:because|due\s+to|driven\s+by|owing\s+to|on\s+account\s+of|as\s+a\s+result\s+of)\b",
    re.IGNORECASE,
)
_CAUSAL_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_CAUSAL_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "these",
        "those",
        "with",
        "from",
        "into",
        "over",
        "under",
        "during",
        "across",
        "while",
        "where",
        "which",
        "their",
        "there",
        "have",
        "been",
        "were",
        "being",
        "also",
        "more",
        "most",
        "less",
        "than",
        "very",
        "such",
        "both",
        "each",
        "other",
        "same",
        "quarter",
        "period",
        "year",
        "years",
        "fiscal",
        "company",
        "firm",
        "group",
        "reported",
        "standalone",
        "consolidated",
        "higher",
        "lower",
        "strong",
        "weak",
        "elevated",
        "moderate",
        "stable",
        "growth",
        "decline",
        "increase",
        "decrease",
        "improved",
        "improvement",
        "performance",
        "level",
        "levels",
        "basis",
        "audited",
        "verified",
        "reached",
        "stood",
        "remained",
        "totaled",
        "exceeded",
        "averaged",
    }
)
_METRIC_EXPANSION_HINTS: dict[str, str] = {
    "roe": "return equity",
    "roce": "return capital employed",
    "roic": "return invested capital",
    "pat": "profit after tax net profit",
    "pbt": "profit before tax",
    "nim": "net interest margin",
    "nii": "net interest income",
    "gnpa": "gross non performing assets",
    "nnpa": "net non performing assets",
    "cfo": "operating cash flow",
    "fcf": "free cash flow",
    "ebitda": "operating profit margin",
}


def _build_causal_evidence_index(
    passages: list[ConceptPassage],
    compute: ComputeOutput,
) -> list[tuple[set[str], set[str], str]]:
    """Precompute `(word_set, stem5_set, lower_text)` per evidence unit once per verification pass."""
    evidence_units: list[str] = []
    for p in passages:
        unit_txt = " ".join(
            [
                p.expanded_text or "",
                p.text or "",
                p.title or "",
                p.section or "",
                p.canonical_tag or "",
            ]
        ).strip()
        if unit_txt:
            evidence_units.append(unit_txt)
    sql_unit_parts: list[str] = []
    for f in compute.facts:
        sql_unit_parts.append(f.metric.replace("_", " "))
        metric_parts = f.metric.lower().split("_")
        for abbr, exp_txt in _METRIC_EXPANSION_HINTS.items():
            if abbr in metric_parts:
                sql_unit_parts.append(exp_txt)
        if f.status_tag:
            sql_unit_parts.append(f.status_tag.replace("_", " "))
    for d in compute.deltas:
        sql_unit_parts.append(d.label.replace("_", " "))
    sql_unit_parts.extend(compute.blocked_notices)
    sql_unit_parts.extend(compute.methodology_warnings)
    if sql_unit_parts:
        evidence_units.append(" ".join(sql_unit_parts))

    indexed: list[tuple[set[str], set[str], str]] = []
    for unit_txt in evidence_units:
        unit_low = unit_txt.lower()
        unit_words = {w for w in _CAUSAL_WORD_RE.findall(unit_low)}
        unit_stems = {w[:5] for w in unit_words if len(w) >= 5}
        indexed.append((unit_words, unit_stems, unit_low))
    return indexed


_CAUSAL_NEG_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|zero|without|absence\s+of|hardly|neither|nor|none)\b",
    re.IGNORECASE,
)


def _is_negated_in_text(token: str, text_low: str) -> bool:
    """Return True if every occurrence of `token` in `text_low` is locally negated within 24 chars."""
    found = False
    for m in re.finditer(rf"\b{re.escape(token)}", text_low):
        found = True
        prefix = text_low[max(0, m.start() - 24) : m.start()]
        if not _CAUSAL_NEG_PREFIX_RE.search(prefix):
            return False
    return found


def check_causal_entailment(
    sentence: str,
    *,
    passages: list[ConceptPassage],
    compute: ComputeOutput,
    company_ids: list[str] | None = None,
    nli_checker: Callable[[str, list[ConceptPassage]], bool] | None = None,
    _evidence_index: list[tuple[set[str], set[str], str]] | None = None,
) -> list[str]:
    """
    Verify that causal rationales (`because`, `due to`, `driven by`, `owing to`,
    `on account of`, `as a result of`) are grounded in either:
      1. Verified quantitative fact/delta aliases (`{{f:n}}`, `{{c:n}}`, `{{d:n}}`) in the cause clause,
      2. Pluggable `nli_checker(cause_clause, passages)` when provided, or
      3. Localized polarity-checked lexical/stem entailment against retrieved passages,
         computed metric/status tokens, blocked notices, and methodology warnings ([MED-02], [NEW-03]).
    """
    m = _CAUSAL_CONNECTOR_RE.search(sentence)
    if not m:
        return []

    cause_clause = sentence[m.end() :].strip()
    if not cause_clause:
        return []

    cause_without_aliases = _ALIAS_RE.sub(" ", cause_clause).strip()

    if nli_checker is not None:
        return (
            []
            if nli_checker(cause_clause, passages)
            else [
                "Ungrounded causal claim (Causal NLI): cause clause rejected by NLI entailment checker."
            ]
        )

    ignore_cids = {c.lower() for c in (company_ids or [])}
    cause_tokens = {
        w.lower()
        for w in _CAUSAL_WORD_RE.findall(cause_without_aliases)
        if w.lower() not in _CAUSAL_STOPWORDS and w.lower() not in ignore_cids
    }
    # Check >= 2 substantive cause tokens (so 2-word fabricated causes like "due to pricing power"
    # cannot slip past the causal guard, [NEW-03]).
    if len(cause_tokens) < 2:
        return []

    evidence_index = (
        _evidence_index
        if _evidence_index is not None
        else _build_causal_evidence_index(passages, compute)
    )
    if not evidence_index:
        return [
            "Ungrounded causal claim (Causal NLI): causal rationale emitted with zero supporting passages or facts."
        ]

    cause_low = cause_without_aliases.lower()
    min_hits = 2 if len(cause_tokens) >= 4 else 1
    has_support = False
    for unit_words, unit_stems, unit_low in evidence_index:
        matched_tokens = [
            tok
            for tok in cause_tokens
            if tok in unit_words or (len(tok) >= 5 and tok[:5] in unit_stems)
        ]
        if len(matched_tokens) >= min_hits:
            # Polarity check ([MED-02]): reject support if a positive causal claim matches a
            # negated source passage (e.g. "driven by pricing pressure" vs "no pricing pressure").
            polarity_conflict = any(
                (not _is_negated_in_text(tok, cause_low)) and _is_negated_in_text(tok, unit_low)
                for tok in matched_tokens
            )
            if not polarity_conflict:
                has_support = True
                break
    if not has_support:
        return [
            "Ungrounded causal claim (Causal NLI): cause clause lacks polarity-consistent localized support in any retrieved passage or verified SQL fact."
        ]
    return []


# =====================================================================
# 3. DIRECTIONAL SIGN & QUOTED-FIGURE SPAN VERIFICATION
# =====================================================================

_UP_VERBS_RE = re.compile(
    r"\b(rose|risen|rising|grew|grown|growing|growth\s+of|grow|increased|increasing|higher|"
    r"expanded|expanding|up\s+by|up(?=\s+\{\{d:)|"
    r"(?:edged|ticked|inched|moved|nudged)\s+up|spiked|spiking|swelled|swelling|"
    r"jumped|surged|surging|soared|climbed|climbing|widened|widening|lengthened|lengthening|"
    r"outpaced|gained|gaining|lifted|lifting|rebounded|rebounding|accelerated|accelerating|"
    r"advanced|advancing)\b",
    re.IGNORECASE,
)
_DOWN_VERBS_RE = re.compile(
    r"\b(fell|fallen|fall|falling|declined|declining|dropped|dropping|decreased|decreasing|"
    r"lower|contracted|contracting|shrunk|shrank|shrinking|down\s+by|down(?=\s+\{\{d:)|"
    r"(?:edged|ticked|inched|moved|nudged)\s+down|dipped|dipping|eased|easing|"
    r"slipped|slipping|plunged|tanked|narrowed|narrowing|shortened|shortening|"
    r"compressed|compressing|moderated|moderating|trailed)\b",
    re.IGNORECASE,
)
# Quality-valence verbs: for higher-is-better metrics (ROE, PAT, margin), "improved" -> UP and
# "deteriorated" -> DOWN; for lower-is-better metrics (CCC days, GNPA, D/E, other income % PBT),
# an increase in the number IS a deterioration and a decrease IS an improvement.
_QUALITY_UP_VERBS_RE = re.compile(
    r"\b(improved|improving|strengthened|strengthening)\b",
    re.IGNORECASE,
)
_QUALITY_DOWN_VERBS_RE = re.compile(
    r"\b(deteriorated|deteriorating|weakened|weakening|softened|softening)\b",
    re.IGNORECASE,
)
_LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "ccc_days",
        "gnpa_pct",
        "nnpa_pct",
        "d_e_ex_leases",
        "total_debt_incl_leases",
        "financial_debt_ex_leases",
        "lease_share_of_debt_pct",
        "cost_to_income_pct",
        "other_income_pct_pbt",
        "pledged_pct",
        "pledged_pct_3y_delta",
        "days_to_liquidate_100cr",
        "amihud_illiquidity_1e6",
        "annualized_volatility_pct",
        "est_roundtrip_delivery_friction_bps",
        "share_count_cagr_5y_pct",
        "finance_costs",
        "capex_share_of_cfo_5y_pct",
        "financial_rpt_pct_networth",
        "mnc_royalty_pct_pbt",
    }
)
_DELTA_LABEL_METRIC_RE = re.compile(r"\b([a-z][a-z0-9_]+):")
_INTER_ALIAS_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?|\s+(?:and|with|versus|vs\.?)\s+|\s+[—–]\s+)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;|,\s*(?:while|whereas|but|although|though|even\s+as|however|before|after|then)\b|\b(?:despite|while|whereas|although|even\s+as)\b)",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:not|never|no|hardly|didn't|did\s+not|has\s+not|have\s+not)\b", re.IGNORECASE)


def _is_lower_is_better_delta(spec: DeltaSpec) -> bool:
    """Return True when `spec.label` refers to a lower-is-better metric (e.g. `ccc_days`, `gnpa_pct`)."""
    m = _DELTA_LABEL_METRIC_RE.search(spec.label or "")
    return bool(m and m.group(1).lower() in _LOWER_IS_BETTER_METRICS)


def _slice_clause_for_delta_aliases(clause: str) -> list[tuple[str, str]]:
    """
    Pair each `{{d:n}}` alias in `clause` with its local text window so sibling deltas in a
    multi-delta clause do not bleed directional verbs or YoY/QoQ labels across each other.

    Single-alias clauses return `[(alias, clause)]` unchanged.
    """
    matches = [m for m in _ALIAS_RE.finditer(clause) if m.group(0).startswith("{{d:")]
    if not matches:
        return []
    if len(matches) == 1:
        return [(matches[0].group(0), clause)]

    boundaries: list[int] = [0]
    for prev_m, next_m in itertools.pairwise(matches):
        gap = clause[prev_m.end() : next_m.start()]
        sep = _INTER_ALIAS_SPLIT_RE.search(gap)
        if sep is not None:
            boundaries.append(prev_m.end() + sep.start())
        else:
            boundaries.append(prev_m.end())
    boundaries.append(len(clause))

    return [
        (m.group(0), clause[boundaries[idx] : boundaries[idx + 1]].strip())
        for idx, m in enumerate(matches)
    ]


def _clause_polarity(clause: str, *, invert_quality_verbs: bool = False) -> tuple[bool, bool]:
    """
    Return `(has_up, has_down)` for a single clause, accounting for local negations.

    Inspects a 24-char prefix before each directional verb so negated phrases like
    `"did not grow"` flip to downward polarity instead of falsely triggering `has_up`.
    When `invert_quality_verbs=True` (lower-is-better metrics such as `ccc_days` or
    `gnpa_pct`), quality-valence verbs (`deteriorated`/`improved`) map to numeric
    up/down accordingly while pure numeric verbs (`rose`/`fell`) remain literal.

    Example:
        >>> _clause_polarity("Revenue grew strongly")
        (True, False)
        >>> _clause_polarity("Margins did not expand")
        (False, True)
    """
    has_up = False
    has_down = False
    for m in _UP_VERBS_RE.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        if _NEGATION_RE.search(prefix):
            has_down = True
        else:
            has_up = True
    for m in _DOWN_VERBS_RE.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        if _NEGATION_RE.search(prefix):
            has_up = True
        else:
            has_down = True
    for m in _QUALITY_UP_VERBS_RE.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        is_up = not bool(_NEGATION_RE.search(prefix))
        if invert_quality_verbs:
            is_up = not is_up
        if is_up:
            has_up = True
        else:
            has_down = True
    for m in _QUALITY_DOWN_VERBS_RE.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        is_down = not bool(_NEGATION_RE.search(prefix))
        if invert_quality_verbs:
            is_down = not is_down
        if is_down:
            has_down = True
        else:
            has_up = True
    return has_up, has_down


_YOY_RE = re.compile(r"\b(?:yoy|y-o-y|year[- ]over[- ]year|year[- ]on[- ]year)\b", re.IGNORECASE)
_QOQ_RE = re.compile(r"\b(?:qoq|q-o-q|quarter[- ]over[- ]quarter|sequential(?:ly)?)\b", re.IGNORECASE)

# High-precision local metric conflict patterns for detecting gross alias swaps
# (e.g., citing a `revenue_from_ops` alias right after "net profit (PAT) was").
_METRIC_LABEL_CUES: dict[str, re.Pattern[str]] = {
    "revenue": re.compile(r"\b(?:revenue(?:\s+from\s+operations)?|sales|top[- ]?line)\b", re.IGNORECASE),
    "pat": re.compile(r"\b(?:net\s+profit|attributable\s+pat|\bpat\b|bottom[- ]?line)\b", re.IGNORECASE),
    "ebitda": re.compile(r"\bebitda\b(?!\s+margin)", re.IGNORECASE),
    "ebit": re.compile(r"\boperating\s+ebit\b(?!\s*(?:margin|basis|roce))", re.IGNORECASE),
    "roce": re.compile(r"\broce\b", re.IGNORECASE),
    "gnpa": re.compile(r"\b(?:gnpa|gross\s+npa)\b", re.IGNORECASE),
    "nnpa": re.compile(r"\b(?:nnpa|net\s+npa)\b", re.IGNORECASE),
    "pe": re.compile(r"\b(?:p/e|pe\s+ratio|price[- ]to[- ]earnings)\b", re.IGNORECASE),
    "pb": re.compile(r"\b(?:p/b|p/bv|pb\s+ratio|price[- ]to[- ]book)\b", re.IGNORECASE),
}
_METRIC_TO_FAMILY: dict[str, str] = {
    "revenue_from_ops": "revenue",
    "attributable_pat": "pat",
    "adjusted_attributable_pat": "pat",
    "pat": "pat",
    "reported_ebitda": "ebitda",
    "operating_ebit": "ebit",
    "roce_ebit": "roce",
    "gnpa_pct": "gnpa",
    "nnpa_pct": "nnpa",
    "pe_ttm": "pe",
    "adjusted_pe_ttm": "pe",
    "pb_ratio": "pb",
}


def check_delta_basis_in_sentence(sentence: str, deltas_by_alias: dict[str, DeltaSpec]) -> list[str]:
    """
    Ensure YoY vs. QoQ wording in the local window around each `{{d:n}}` alias matches
    `DeltaSpec.comparison_basis` (prevents calling a sequential QoQ delta 'YoY').

    Skips windows where neither or both YoY/QoQ cues appear (`has_yoy == has_qoq`) to avoid
    ambiguous false positives in comparative sentences.

    Example:
        >>> # If {{d:0}} has comparison_basis="sequential_qoq":
        >>> # check_delta_basis_in_sentence("PAT grew {{d:0}} YoY.", {"{{d:0}}": spec})
        >>> # -> ["Comparison basis mismatch for {{d:0}}: ..."]
    """
    errors: list[str] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    for clause in clauses:
        for alias, local_slice in _slice_clause_for_delta_aliases(clause):
            has_yoy = bool(_YOY_RE.search(local_slice))
            has_qoq = bool(_QOQ_RE.search(local_slice))
            if has_yoy == has_qoq:  # Neither or both mentioned in same local slice
                continue
            spec = deltas_by_alias.get(alias)
            if spec is None or spec.comparison_basis is None:
                continue
            if spec.comparison_basis in ("sequential_qoq", "sequential_qoq_fallback", "sequential_hoh") and has_yoy:
                errors.append(
                    f"Comparison basis mismatch for {alias}: delta is {spec.comparison_basis} "
                    "but clause labels it year-on-year (YoY)."
                )
            elif spec.comparison_basis in ("same_quarter_yoy", "annual_yoy", "half_yearly_yoy", "ttm_yoy") and has_qoq:
                errors.append(
                    f"Comparison basis mismatch for {alias}: delta is {spec.comparison_basis} "
                    "but clause labels it quarter-on-quarter / sequential (QoQ)."
                )
    return errors


def check_alias_metric_alignment(sentence: str, facts_by_alias: dict[str, ComputeFact]) -> list[str]:
    """
    Detect gross alias-to-metric swaps in the immediate 40-char prefix before each
    `{{f:n}}` / `{{c:n}}` alias (e.g., labeling a `revenue_from_ops` alias as 'net profit').

    Only flags when exactly one metric family matches in the trimmed prefix
    (`len(matched_fams) == 1`), preventing false positives when two metrics are discussed
    together before an alias.

    Example:
        >>> # If {{f:0}} is bound to metric="revenue_from_ops":
        >>> # check_alias_metric_alignment("Net profit was {{f:0}}.", {"{{f:0}}": fact})
        >>> # -> ["Alias metric swap for {{f:0}}: bound to `revenue_from_ops` (revenue) ..."]
    """
    errors: list[str] = []
    for m in _ALIAS_RE.finditer(sentence):
        alias = m.group(0)
        if alias.startswith("{{d:"):
            continue
        fact = facts_by_alias.get(alias)
        if fact is None:
            continue
        actual_fam = _METRIC_TO_FAMILY.get(fact.metric)
        if actual_fam is None:
            continue
        # Look only at the local text since the previous alias or sentence boundary (max 40 chars)
        window_start = max(0, m.start() - 40)
        prefix = sentence[window_start : m.start()]
        # Trim at last alias or clause punctuation so earlier metrics don't bleed in
        last_sep = max(prefix.rfind("}}"), prefix.rfind(","), prefix.rfind(";"), prefix.rfind(" and "))
        if last_sep != -1:
            prefix = prefix[last_sep:]
        matched_fams = {
            fam for fam, pat in _METRIC_LABEL_CUES.items() if pat.search(prefix)
        }
        if len(matched_fams) == 1:
            claimed_fam = next(iter(matched_fams))
            if claimed_fam != actual_fam:
                errors.append(
                    f"Alias metric swap for {alias}: bound to `{fact.metric}` ({actual_fam}) "
                    f"but local text labels it `{claimed_fam}`."
                )
    return errors


def _scoped_quote_texts_for_sentence(
    sentence: str,
    verified_quotes: list[QuotedFigure],
    *,
    company_ids: list[str],
) -> list[str]:
    """
    Return `QuotedFigure.value_text` strings allowed in `sentence`.

    On company turns (`company_ids` non-empty), scope each quote strictly to sentences that
    reference the quote's entity, metric, or source chapter/locator so a verified Varsity
    figure cannot globally whitelist an unrelated bare number in another sentence.
    """
    if not verified_quotes:
        return []
    if not company_ids:
        return [q.value_text for q in verified_quotes]
    low = sentence.lower()
    allowed: list[str] = []
    for q in verified_quotes:
        cues = [
            tok.lower()
            for tok in (q.about_entity, q.about_metric, q.page_or_chapter)
            if tok and len(tok.strip()) >= 3
        ]
        if any(cue in low for cue in cues) or any(
            w in low for cue in cues for w in re.findall(r"[a-z0-9]{4,}", cue)
        ):
            allowed.append(q.value_text)
    return allowed


def check_delta_direction_in_sentence(sentence: str, deltas_by_alias: dict[str, DeltaSpec]) -> list[str]:
    """
    Verify directional verbs in the local window around each `{{d:n}}` alias do not
    contradict `DeltaSpec.direction`. Splitting on contrast clauses and inter-alias
    boundaries prevents subordinate phrases or sibling deltas from masking or bleeding
    a sign flip.

    Example:
        >>> # If {{d:0}} has direction="down" (-120 bps):
        >>> # check_delta_direction_in_sentence("EBITDA margin expanded by {{d:0}}.", {"{{d:0}}": d})
        >>> # -> ["Directional sign mismatch for {{d:0}}: delta is DOWN (-120 bps) ..."]
    """
    errors: list[str] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    for clause in clauses:
        for alias, local_slice in _slice_clause_for_delta_aliases(clause):
            spec = deltas_by_alias.get(alias)
            if spec is None:
                continue
            has_up, has_down = _clause_polarity(
                local_slice,
                invert_quality_verbs=_is_lower_is_better_delta(spec),
            )
            if has_up and has_down:
                continue
            if spec.direction == "up" and has_down and not has_up:
                errors.append(
                    f"Directional sign mismatch for {alias}: delta is UP ({spec.formatted}) "
                    "but clause uses downward verb."
                )
            elif spec.direction == "down" and has_up and not has_down:
                errors.append(
                    f"Directional sign mismatch for {alias}: delta is DOWN ({spec.formatted}) "
                    "but clause uses upward verb."
                )
    return errors


_SPAN_PAREN_RE = re.compile(r"\((\d[\d,]*(?:\.\d+)?)\)")
_SPAN_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_SPAN_CUR_RE = re.compile(r"\b(?:rs\.?|inr)\s*")
_SPAN_CR_RE = re.compile(r"\b(?:crores?|cr\.?)\b")
_SPAN_LAKH_RE = re.compile(r"\b(?:lakhs?|lacs?)\b")
_SPAN_WS_RE = re.compile(r"\s+")


def _normalize_span_text(text: str) -> str:
    """
    Normalize whitespace, Indian commas (`1,23,456` -> `123456`), parenthesized negatives
    (`(123)` -> `-123`), and unit abbreviations (`Cr.` -> `cr`, `Rs.`/`INR` -> `₹`)
    WITHOUT ever rescaling numbers.

    Why: Ensures verbatim substring matching succeeds across minor formatting differences
    between a PDF/HTML chunk and the LLM's `QuotedFigure.value_text` without altering magnitude.

    Example:
        >>> _normalize_span_text("Rs. (1,23,456) Cr.")
        '₹-123456 cr'
    """
    s = text.lower()
    s = _SPAN_PAREN_RE.sub(r"-\1", s)
    s = _SPAN_COMMA_RE.sub("", s)
    s = _SPAN_CUR_RE.sub("₹", s)
    s = _SPAN_CR_RE.sub("cr", s)
    s = _SPAN_LAKH_RE.sub("lakh", s)
    return _SPAN_WS_RE.sub(" ", s).strip()


def verify_quoted_figures(
    quotes: list[QuotedFigure],
    passages_by_chunk_id: dict[str, ConceptPassage],
    *,
    as_of: date | None = None,
) -> tuple[list[QuotedFigure], list[str]]:
    """
    Verify each `QuotedFigure.value_text` against raw `chunks.text` (never `chunks.context`),
    enforcing full tuple provenance (`doc_id`, `published_on <= as_of`, `about_entity` on
    filing/news chunks, and mandatory `is_historical_teaching_example=True` when quoting
    from Zerodha Varsity or custom lecture `concepts` chunks, [HIGH-2]).
    """
    verified: list[QuotedFigure] = []
    failures: list[str] = []
    norm_cache: dict[str, tuple[str, str]] = {}
    for q in quotes:
        passage = passages_by_chunk_id.get(q.chunk_id)
        if passage is None:
            failures.append(f"QuotedFigure {q.value_text!r} references unknown chunk_id={q.chunk_id}")
            continue
        if q.doc_id and passage.doc_id and q.doc_id != passage.doc_id:
            failures.append(
                f"QuotedFigure {q.value_text!r} doc_id mismatch ({q.doc_id} != {passage.doc_id})."
            )
            continue
        if as_of is not None and passage.published_on is not None and passage.published_on > as_of:
            failures.append(
                f"QuotedFigure {q.value_text!r} cites post-as_of passage ({passage.published_on.isoformat()} > {as_of.isoformat()})."
            )
            continue
        if (
            passage.collection in ("filings", "news")
            and passage.company_id
            and q.about_entity
            and passage.company_id.lower() not in q.about_entity.lower()
            and q.about_entity.lower() not in (passage.title or "").lower()
            and q.about_entity.lower() not in passage.company_id.lower()
        ):
            failures.append(
                f"QuotedFigure {q.value_text!r} entity mismatch ({q.about_entity!r} vs passage company {passage.company_id!r})."
            )
            continue
        norm_val = _normalize_span_text(q.value_text)
        cached_norm = norm_cache.get(q.chunk_id)
        if cached_norm is None:
            cached_norm = (
                _normalize_span_text(passage.text),
                _normalize_span_text(passage.expanded_text),
            )
            norm_cache[q.chunk_id] = cached_norm
        norm_raw, norm_exp = cached_norm
        if norm_val and (norm_val in norm_raw or norm_val in norm_exp):
            # Force-badge textbook/lecture quotes as historical teaching examples so they can
            # never masquerade as live Nifty 50 KPIs ([HIGH-2]).
            if passage.collection == "concepts" and not q.is_historical_teaching_example:
                q = q.model_copy(update={"is_historical_teaching_example": True})
            verified.append(q)
        else:
            failures.append(
                f"QuotedFigure {q.value_text!r} not found verbatim in chunk {q.chunk_id} raw text."
            )
    return verified, failures


_MONTH_NAME_TO_NUM: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(_MONTH_NAME_TO_NUM.keys()) + r")\.?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_TEMP_YEAR_RE = re.compile(
    r"(?<!₹)(?<!\$)\b(20\d{2})\b(?!\s*(?:Cr\.?|Crores?|Lakhs?|Mn|Bn|%|bps|x\b|times\b))",
    re.IGNORECASE,
)
_TEMP_FY_RE = re.compile(r"\b(?:Q([1-4])|H([12]))?FY(\d{2}|\d{4})\b", re.IGNORECASE)


def _indian_period_end_date(
    *, fy_full: int, q_num: int | None = None, h_num: int | None = None
) -> date:
    """
    Return the exact closing calendar date of an Indian Apr-Mar fiscal period:
      - Q1FYxx -> Jun 30 of (FY - 1)
      - Q2FYxx / H1FYxx -> Sep 30 of (FY - 1)
      - Q3FYxx -> Dec 31 of (FY - 1)
      - Q4FYxx / H2FYxx / FYxx -> Mar 31 of FY
    """
    if q_num == 1:
        return date(fy_full - 1, 6, 30)
    if q_num == 2 or h_num == 1:
        return date(fy_full - 1, 9, 30)
    if q_num == 3:
        return date(fy_full - 1, 12, 31)
    return date(fy_full, 3, 31)


def detect_temporal_leak(sentences: list[str], as_of: date) -> list[str]:
    """
    Flag post-`:as_of` calendar years, future month+year mentions, and any Indian
    FY / Q / H period whose exact `period_end` date is strictly after `as_of`
    (active whenever `as_of < date.today()`).

    Short-circuits when `as_of >= date.today()` so live queries are free to discuss
    forward estimates or multi-year guidance without false-positive temporal leaks.

    Example:
        >>> detect_temporal_leak(["In Q3FY26 margins improved."], as_of=date(2025, 8, 1))
        ['Sentence 0 references future period Q3FY26 (ends 2025-12-31) after as_of=2025-08-01']
    """
    if as_of >= date.today():
        return []
    leaks: list[str] = []

    for idx, sent in enumerate(sentences):
        # 1. Future calendar years (ignoring financial quantities like `₹2045 Cr`)
        for m in _TEMP_YEAR_RE.finditer(sent):
            yr = int(m.group(1))
            if yr > as_of.year:
                leaks.append(f"Sentence {idx} references year {yr} after as_of={as_of.isoformat()}")

        # 2. Intra-year future Month + Year (e.g., `December 2025` when as_of is `2025-08-01`)
        for m in _MONTH_YEAR_RE.finditer(sent):
            mon = _MONTH_NAME_TO_NUM[m.group(1).lower()]
            yr = int(m.group(2))
            if (yr, mon) > (as_of.year, as_of.month):
                leaks.append(
                    f"Sentence {idx} references {m.group(0)} after as_of={as_of.isoformat()}"
                )

        # 3. Exact Indian fiscal period_end check (e.g., on 2025-04-05, Q1FY26/H1FY26/FY26
        #    all have period_end > 2025-04-05 and are caught as intra-FY look-ahead leaks).
        for m in _TEMP_FY_RE.finditer(sent):
            q_str, h_str, fy_str = m.group(1), m.group(2), m.group(3)
            fy_full = int(fy_str) if len(fy_str) == 4 else (2000 + int(fy_str))
            p_end = _indian_period_end_date(
                fy_full=fy_full,
                q_num=int(q_str) if q_str else None,
                h_num=int(h_str) if h_str else None,
            )
            if p_end > as_of:
                leaks.append(
                    f"Sentence {idx} references future period {m.group(0)} "
                    f"(ends {p_end.isoformat()}) after as_of={as_of.isoformat()}"
                )
    return leaks


# =====================================================================
# 4. END-TO-END VERIFIER & SENTENCE RENDERER
# =====================================================================


_VARSITY_CH_CIT_RE = re.compile(r"\bvarsity\b.*?\bch(?:apter)?\.?\s*(\d+)\b", re.IGNORECASE)
_LECTURE_CIT_RE = re.compile(r"\blecture\s+(\d+)\b", re.IGNORECASE)
_FILING_PDF_CIT_RE = re.compile(r"\b(?:concall|earnings\s+call|annual\s+report)\b", re.IGNORECASE)
_EXCHANGE_SQL_CIT_RE = re.compile(
    r"\b(?:nse|bse|xbrl|reg[- ]?(?:33|31|23\(9\))|schedule\s+xii|bhavcopy|postgresql)\b",
    re.IGNORECASE,
)
_EXPLICIT_DOC_ID_RE = re.compile(r"\b(?:xbrl|varsity|lecture):[A-Za-z0-9:._-]+\b")


def verify_citations(
    citations: list[str],
    *,
    compute: ComputeOutput,
    passages: list[ConceptPassage],
) -> tuple[list[str], list[str]]:
    """
    Verify `StructuredAnswer.citations` against retrieved `passages` and `compute.facts`
    so fabricated Varsity chapters, lecture numbers, or unretrieved concall/AR citations
    are caught and never rendered into `### Sources`.
    """
    if not citations:
        return [], []

    varsity_chapters = {
        p.chapter_no
        for p in passages
        if p.source_name == "zerodha_varsity" and p.chapter_no is not None
    }
    lecture_nos = {
        p.chapter_no
        for p in passages
        if p.source_name == "custom_lecture" and p.chapter_no is not None
    }
    known_doc_ids = (
        {p.doc_id for p in passages}
        | {p.chunk_id for p in passages}
        | {f.source_doc_id for f in compute.facts if f.source_doc_id}
    )
    has_filing_passages = any(
        p.collection == "filings" or p.source_name in ("exchange", "nse", "bse", "company_ir")
        for p in passages
    )
    has_sql_grounding = bool(compute.facts or compute.blocked_notices)
    passage_match_tokens: list[str] = []
    for p in passages:
        if p.title:
            title_low = p.title.lower()
            passage_match_tokens.append(title_low)
            stripped_title = p.title.replace("[Unaudited External News]", "").strip().lower()
            if stripped_title and stripped_title != title_low:
                passage_match_tokens.append(stripped_title)
        if p.locator:
            passage_match_tokens.append(p.locator.lower())
        if p.url:
            passage_match_tokens.append(p.url.lower())
        passage_match_tokens.append(p.doc_id.lower())
        passage_match_tokens.append(p.chunk_id.lower())
    fact_cids_lower = {f.company_id.lower() for f in compute.facts}

    verified: list[str] = []
    failures: list[str] = []

    for cit in citations:
        clean = cit.strip()
        if not clean:
            continue

        # 1. Explicit doc_id token check
        doc_id_matches = _EXPLICIT_DOC_ID_RE.findall(clean)
        if doc_id_matches and any(d not in known_doc_ids for d in doc_id_matches):
            failures.append(f"Citation {clean!r} references unknown doc_id not in turn evidence.")
            continue

        # 2. Varsity chapter number check
        m_var = _VARSITY_CH_CIT_RE.search(clean)
        if m_var:
            ch_no = int(m_var.group(1))
            if ch_no not in varsity_chapters:
                failures.append(
                    f"Citation {clean!r} references Varsity Ch. {ch_no}, which was not retrieved."
                )
                continue
            verified.append(clean)
            continue

        # 3. Lecture number check
        m_lec = _LECTURE_CIT_RE.search(clean)
        if m_lec:
            lec_no = int(m_lec.group(1))
            if lec_no not in lecture_nos:
                failures.append(
                    f"Citation {clean!r} references Lecture {lec_no}, which was not retrieved."
                )
                continue
            verified.append(clean)
            continue

        # 4. Annual report / earnings concall PDF check (prevents fabricating unindexed PDFs)
        if _FILING_PDF_CIT_RE.search(clean) and not has_filing_passages:
            failures.append(
                f"Citation {clean!r} references an annual report/concall PDF not retrieved in this turn."
            )
            continue

        # 5. Exchange / XBRL / SQL grounding check
        if _EXCHANGE_SQL_CIT_RE.search(clean):
            if has_sql_grounding:
                verified.append(clean)
            else:
                failures.append(
                    f"Citation {clean!r} cites exchange/XBRL SQL data, but no SQL facts were loaded."
                )
            continue

        # 6. Fallback: allow if citation matches any retrieved passage title/locator/url/doc_id/chunk_id or active company
        low = clean.lower()
        matches_passage = any(tok in low for tok in passage_match_tokens)
        matches_fact = any(cid_low in low for cid_low in fact_cids_lower)
        if matches_passage or matches_fact:
            verified.append(clean)
        else:
            failures.append(
                f"Citation {clean!r} could not be grounded to any retrieved passage or SQL fact."
            )

    return verified, failures


def verify_and_render_answer(
    *,
    draft: StructuredAnswer,
    compute: ComputeOutput,
    passages: list[ConceptPassage],
    as_of: date,
    company_ids: list[str],
    allow_bare_concept_numbers: bool = False,
    nli_checker: Callable[[str, list[ConceptPassage]], bool] | None = None,
) -> tuple[VerificationReport, str]:
    """
    Run all Phase 1 Truth Verifier layers and render the final Markdown answer.

    - Substitutes verified `{{f:n}}`, `{{c:n}}`, `{{d:n}}` aliases with exact formatted values.
    - Strips any sentence failing alias provenance, directional sign, or bare-financial-number
      checks (replacing with verified code-rendered tables if needed).
    - Appends audited code-rendered tables and methodology/blocked notices.
    """
    deltas_by_alias = {d.alias: d for d in compute.deltas}
    facts_by_alias = {f.alias: f for f in compute.facts}
    passages_by_id = {p.chunk_id: p for p in passages}
    causal_evidence_index = (
        _build_causal_evidence_index(passages, compute) if nli_checker is None else None
    )

    verified_quotes, quote_failures = verify_quoted_figures(
        draft.quoted_figures, passages_by_id, as_of=as_of
    )
    verified_citations, citation_failures = verify_citations(
        draft.citations, compute=compute, passages=passages
    )

    failed_indices: set[int] = set()
    reasons: list[str] = list(quote_failures) + list(citation_failures)
    causal_nli_flags = 0

    temporal_leaks = detect_temporal_leak(draft.sentences, as_of)
    if temporal_leaks:
        reasons.extend(temporal_leaks)
        for leak in temporal_leaks:
            m = re.match(r"Sentence\s+(\d+)", leak)
            if m:
                failed_indices.add(int(m.group(1)))

    def _verify_text_unit(unit_label: str, text: str) -> tuple[bool, list[str], str]:
        nonlocal causal_nli_flags
        unit_errs: list[str] = []
        # Check 1: Every alias must exist in ComputeOutput.alias_map
        for alias in _ALIAS_RE.findall(text):
            if alias not in compute.alias_map:
                unit_errs.append(f"{unit_label} uses unknown alias {alias}")

        # Check 2: Signed delta directional verb alignment
        for e in check_delta_direction_in_sentence(text, deltas_by_alias):
            unit_errs.append(f"{unit_label}: {e}")

        # Check 3: Signed delta YoY vs. QoQ comparison basis alignment
        for e in check_delta_basis_in_sentence(text, deltas_by_alias):
            unit_errs.append(f"{unit_label}: {e}")

        # Check 4: Alias-to-metric local semantic alignment (catches Revenue vs. PAT swaps)
        for e in check_alias_metric_alignment(text, facts_by_alias):
            unit_errs.append(f"{unit_label}: {e}")

        # Check 5: Statutory-safe bare financial quantity detector (sentence-scoped quotes)
        if not allow_bare_concept_numbers:
            scoped_quotes = _scoped_quote_texts_for_sentence(
                text, verified_quotes, company_ids=company_ids
            )
            bare = find_bare_financial_quantities(text, allowed_quote_texts=scoped_quotes)
            if bare:
                unit_errs.append(
                    f"{unit_label} contains un-aliased financial quantity: {', '.join(bare)}"
                )

        # Check 6: Spec v2.6 single point-estimate Target Price prohibition on live company turns
        for e in detect_target_price_violation(text, company_ids=company_ids):
            unit_errs.append(f"{unit_label}: {e}")

        # Check 7: Phase 3 Causal-Sentence NLI Entailment guard
        causal_errs = check_causal_entailment(
            text,
            passages=passages,
            compute=compute,
            company_ids=company_ids,
            nli_checker=nli_checker,
            _evidence_index=causal_evidence_index,
        )
        if causal_errs:
            causal_nli_flags += len(causal_errs)
            for ce in causal_errs:
                unit_errs.append(f"{unit_label}: {ce}")

        if unit_errs:
            return False, unit_errs, ""
        rendered_text = _ALIAS_RE.sub(lambda m: compute.alias_map[m.group(0)], text)
        return True, [], rendered_text

    rendered_sentences: list[str] = []
    for idx, sent in enumerate(draft.sentences):
        if idx in failed_indices:
            continue
        ok, unit_errs, rendered_unit = _verify_text_unit(f"Sentence {idx}", sent)
        if not ok:
            failed_indices.add(idx)
            reasons.extend(unit_errs)
        else:
            rendered_sentences.append(rendered_unit)

    rendered_bear_points: list[str] = []
    bear_failed = False
    bear_stripped_count = 0
    bear_temporal_leaks: list[str] = []
    for b_idx, b_sent in enumerate(draft.risks_and_bear_case or []):
        b_leaks = detect_temporal_leak([b_sent], as_of)
        if b_leaks:
            bear_failed = True
            bear_stripped_count += 1
            bear_temporal_leaks.extend(b_leaks)
            reasons.extend(f"BearCase {b_idx}: {lk}" for lk in b_leaks)
            continue
        ok, unit_errs, rendered_unit = _verify_text_unit(f"BearCase {b_idx}", b_sent)
        if not ok:
            bear_failed = True
            bear_stripped_count += 1
            reasons.extend(unit_errs)
        else:
            rendered_bear_points.append(rendered_unit)

    rendered_thesis_breaker: str | None = None
    if draft.thesis_breaker:
        tb_leaks = detect_temporal_leak([draft.thesis_breaker], as_of)
        if tb_leaks:
            bear_failed = True
            bear_stripped_count += 1
            bear_temporal_leaks.extend(tb_leaks)
            reasons.extend(f"ThesisBreaker: {lk}" for lk in tb_leaks)
        else:
            ok, unit_errs, rendered_unit = _verify_text_unit("ThesisBreaker", draft.thesis_breaker)
            if not ok:
                bear_failed = True
                bear_stripped_count += 1
                reasons.extend(unit_errs)
            else:
                rendered_thesis_breaker = rendered_unit

    report = VerificationReport(
        passed=(
            len(failed_indices) == 0
            and not bear_failed
            and len(quote_failures) == 0
            and len(citation_failures) == 0
            and len(temporal_leaks) == 0
            and len(bear_temporal_leaks) == 0
        ),
        failed_sentence_indices=sorted(failed_indices),
        reasons=reasons,
        stripped_count=len(failed_indices) + bear_stripped_count,
        unverified_quotes=quote_failures,
        temporal_leak_detected=bool(temporal_leaks or bear_temporal_leaks),
        causal_nli_flags=causal_nli_flags,
    )

    # Assemble clean Markdown response
    parts: list[str] = []
    if rendered_sentences:
        parts.append("\n\n".join(rendered_sentences))
    elif compute.markdown_tables:
        parts.append(
            "Verified summary directly from audited PostgreSQL records (as of "
            f"{as_of.isoformat()}):"
        )

    if rendered_bear_points or rendered_thesis_breaker:
        bear_lines = ["### Risks, Bear Case & Thesis Breaker"]
        for bp in rendered_bear_points:
            bear_lines.append(f"- {bp}")
        if rendered_thesis_breaker:
            bear_lines.append(f"- **Thesis Breaker:** {rendered_thesis_breaker}")
        parts.append("\n".join(bear_lines))

    if compute.blocked_notices:
        parts.append(
            "### Methodology & Archetype Notices\n"
            + "\n".join(f"- {n}" for n in compute.blocked_notices)
        )

    if compute.methodology_warnings:
        parts.append(
            "### Accounting & Data Seams\n"
            + "\n".join(f"- {w}" for w in compute.methodology_warnings)
        )

    if compute.markdown_tables:
        parts.append("### Audited Data Summary\n" + "\n\n".join(compute.markdown_tables))

    # Synthetic illustrative example ONLY allowed when company_ids == [] (pure Learn lane)
    # so company-turn responses never mix fabricated numbers with audited PostgreSQL facts.
    if draft.illustrative_example and not company_ids:
        parts.append(f"### Illustrative Example (Synthetic)\n{draft.illustrative_example}")

    # Verified Quoted Figures with historical-teaching-example or unaudited-news badge
    if verified_quotes:
        q_lines = ["### Cited Figures"]
        for q in verified_quotes:
            if q.is_historical_teaching_example or q.source_type in ("varsity", "lecture"):
                badge = " `[Lecture/Varsity Example — Historical]`"
            elif q.doc_id.startswith("news:") or q.source_type == "news":
                badge = " `[Unaudited External News]`"
            else:
                badge = f" `[{q.text_origin}]`"
            q_lines.append(
                f"- **{q.value_text}** ({q.about_entity} — {q.about_metric}, {q.about_period}) "
                f"— *{q.page_or_chapter}*{badge}"
            )
        parts.append("\n".join(q_lines))

    if verified_citations:
        parts.append("### Sources\n" + "\n".join(f"- {c}" for c in verified_citations))

    allowed_urls = {p.url for p in passages if p.url}
    raw_markdown = "\n\n".join(p for p in parts if p)
    return report, sanitize_markdown_output(raw_markdown, allowed_urls=allowed_urls)
