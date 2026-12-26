"""
Nifty 50 master catalog & macro-anchor seed loader for Phase 0.

Design invariants (v2.6):
- Validates all 4 Indian reporting taxonomies and basis defaults BEFORE touching the DB:
  - `company_type == 'bank'`    -> `taxonomy_type == 'bank_igaap'`, `default_basis == 'standalone'`
  - `company_type == 'nbfc'`    -> `taxonomy_type == 'nbfc_indas'`, `default_basis == 'consolidated'`
  - `company_type == 'insurer'` -> `taxonomy_type == 'insurer_irdai_indas117'`
- Populates `companies`, `company_aliases`, `index_membership` (SCD-2), `entity_holdings`,
  symmetric `peers`, `macro_anchors`, and structural/regime-break `events` inside a single
  idempotent PostgreSQL transaction.
"""

from __future__ import annotations

import functools
import logging
from datetime import date
from pathlib import Path
from typing import Literal

import psycopg
import yaml
from pydantic import BaseModel, Field, model_validator

from fa_rag.config import settings

DEFAULT_SEED_PATH = Path("config/nifty50_seed.yaml")
DEFAULT_SEAMS_PATH = Path("config/methodology_seams.yaml")


class CompanySeed(BaseModel):
    """Master entity record mapped to PostgreSQL `companies` + `company_aliases`."""

    company_id: str
    name: str
    nse_symbol: str
    bse_code: str | None = None
    isin: str
    sector: str
    industry: str
    company_type: Literal["non_financial", "bank", "nbfc", "insurer"]
    taxonomy_type: Literal["c_and_i_indas", "nbfc_indas", "bank_igaap", "insurer_irdai_indas117"]
    analysis_archetype: Literal[
        "core_compounder",
        "lease_heavy",
        "conglomerate_sotp",
        "cyclical_commodity",
        "psu_utility",
        "bank",
        "nbfc",
        "insurer",
    ]
    default_basis: Literal["consolidated", "standalone"]
    fiscal_year_end_month: int = 3
    has_listed_subsidiaries: bool = False
    has_nbfc_subsidiary: bool = False
    status: Literal["active_nifty50", "former_nifty50", "peer_only"] = "active_nifty50"
    aliases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_v26_taxonomy_invariants(self) -> CompanySeed:
        """
        Guard against mismatched taxonomy or basis defaults at seed time.

        Example:
            >>> CompanySeed(
            ...     company_id="HDFCBANK",
            ...     name="HDFC Bank Ltd",
            ...     nse_symbol="HDFCBANK",
            ...     isin="INE040A01034",
            ...     sector="Financial Services",
            ...     industry="Private Sector Bank",
            ...     company_type="bank",
            ...     taxonomy_type="bank_igaap",
            ...     analysis_archetype="bank",
            ...     default_basis="standalone",
            ... ).taxonomy_type
            'bank_igaap'
        """
        if self.company_type == "bank":
            if self.taxonomy_type != "bank_igaap":
                raise ValueError(f"{self.company_id}: bank must use taxonomy_type='bank_igaap'")
            if self.default_basis != "standalone":
                raise ValueError(f"{self.company_id}: bank must default to standalone basis")
        elif self.company_type == "nbfc":
            if self.taxonomy_type != "nbfc_indas":
                raise ValueError(f"{self.company_id}: nbfc must use taxonomy_type='nbfc_indas'")
            if self.default_basis != "consolidated" and self.company_id != "SBICARD":
                raise ValueError(f"{self.company_id}: nbfc must default to consolidated basis")
        elif self.company_type == "insurer":
            # Insurers transition across IRDAI Schedule II vs Ind-AS 117 at the filing level.
            if self.taxonomy_type != "insurer_irdai_indas117":
                raise ValueError(
                    f"{self.company_id}: insurer must use taxonomy_type='insurer_irdai_indas117'"
                )
        elif self.taxonomy_type != "c_and_i_indas":
            raise ValueError(
                f"{self.company_id}: non_financial must use taxonomy_type='c_and_i_indas'"
            )
        return self


class HoldingSeed(BaseModel):
    """Subsidiary stake record for Holdco SOTP and Bank Core P/ABV valuation."""

    parent_company_id: str
    subsidiary_name: str
    subsidiary_company_id: str | None = None
    listed_nse_symbol: str | None = None
    stake_pct: float
    is_consolidated: bool = True
    is_financial_lender: bool = False
    default_holdco_disc_pct: float = 20.0
    book_carrying_value_inr_crore: float | None = None
    book_nci_inr_crore: float | None = None
    effective_from: date
    effective_to: date | None = None


class PeerGroupSeed(BaseModel):
    """Peer group expanded into symmetric `(company_id, peer_id)` pairs."""

    reason: str
    members: list[str]


class DirectedPeerSeed(BaseModel):
    """Directed peer mapping for conglomerates needing cross-segment SOTP benchmarks."""

    company_id: str
    reason: str
    peers: list[str]


class MacroAnchorSeed(BaseModel):
    """Indian macro anchor point (10Y G-Sec, spread, ERP, FX, Crude, Repo) for valuation & transmission."""

    anchor_date: date
    gsec_10y_pct: float
    sovereign_spread_pct: float
    india_erp_pct: float
    usd_inr: float | None = None
    brent_usd: float | None = None
    rbi_repo_pct: float | None = None
    source: str


class EventSeed(BaseModel):
    """Structural break or accounting regime break event."""

    company_id: str
    event_date: date
    category: Literal[
        "announcement",
        "rating",
        "pledge_sast",
        "pledge_invocation",
        "forensic_audit",
        "structural_break",
        "accounting_regime_break",
        "corporate_action",
        "insider_trading_pit",
        "auditor_change",
        "regulatory_order",
    ]
    title: str
    url: str | None = None
    summary: str | None = None


class IdentifierCrosswalkSeed(BaseModel):
    """Historical or active time-bounded identifier record (`entity_identifier_crosswalk`)."""

    company_id: str
    id_type: Literal["isin", "nse_symbol", "bse_code", "cin", "lei"]
    id_value: str
    effective_from: date
    effective_to: date | None = None
    notes: str | None = None


class MethodologySeamSeed(BaseModel):
    """Statutory, benchmark, tax, or statistical methodology break (`methodology_seams`)."""

    seam_id: str
    domain: Literal[
        "index_valuation",
        "shareholding",
        "buyback_tax",
        "dividend_tax",
        "capital_gains_tax",
        "accounting_standard",
        "macro_statistics",
    ]
    effective_date: date
    end_date: date | None = None
    title: str
    impact_summary: str
    guardrail_rule: str


class IndexMembershipSeed(BaseModel):
    """Time-bounded SCD-2 index constituency record (`index_membership`)."""

    company_id: str
    effective_from: date
    effective_to: date | None = None


class SeedCatalog(BaseModel):
    """Full validated Nifty 50 seed bundle."""

    version: str
    index_name: str = "NIFTY50"
    effective_from: date
    companies: list[CompanySeed]
    entity_holdings: list[HoldingSeed] = Field(default_factory=list)
    index_membership_history: list[IndexMembershipSeed] = Field(default_factory=list)
    peer_groups: list[PeerGroupSeed] = Field(default_factory=list)
    directed_peers: list[DirectedPeerSeed] = Field(default_factory=list)
    macro_anchors: list[MacroAnchorSeed] = Field(default_factory=list)
    identifier_history: list[IdentifierCrosswalkSeed] = Field(default_factory=list)
    events: list[EventSeed] = Field(default_factory=list)


@functools.lru_cache(maxsize=4)
def _load_seed_catalog_cached(resolved_path: Path) -> SeedCatalog:
    raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    return SeedCatalog.model_validate(raw)


def load_seed_catalog(seed_path: Path | None = None) -> SeedCatalog:
    """
    Read and validate `config/nifty50_seed.yaml` into a typed `SeedCatalog` (cached by path).

    Example:
        >>> # catalog = load_seed_catalog()
        >>> # len(catalog.companies) >= 50
    """
    path = (seed_path or DEFAULT_SEED_PATH).resolve()
    return _load_seed_catalog_cached(path)


def load_methodology_seams(seams_path: Path | None = None) -> list[MethodologySeamSeed]:
    """
    Read and validate `config/methodology_seams.yaml`.

    Example:
        >>> # seams = load_methodology_seams()
    """
    path = seams_path or DEFAULT_SEAMS_PATH
    # Return empty list when absent so minimal test seeds can run without seams YAML.
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [MethodologySeamSeed.model_validate(item) for item in raw.get("seams", [])]


async def persist_seed_catalog(
    catalog: SeedCatalog,
    dsn: str | None = None,
    seams_path: Path | None = None,
) -> dict[str, int]:
    """
    Idempotently upsert the Nifty 50 master catalog, time-bounded identifier crosswalk,
    and Indian methodology seams into PostgreSQL inside a single ACID transaction.

    Example:
        >>> # counts = await persist_seed_catalog(load_seed_catalog())
    """
    conn_str = dsn or settings.require_database_url()
    seams = load_methodology_seams(seams_path)
    counts = {
        "companies": 0,
        "aliases": 0,
        "index_membership": 0,
        "crosswalk": 0,
        "entity_holdings": 0,
        "peers": 0,
        "macro_anchors": 0,
        "events": 0,
        "methodology_seams": 0,
    }

    async with (
        await psycopg.AsyncConnection.connect(conn_str) as conn,
        conn.cursor() as cur,
    ):
        # 1. Companies, Aliases & Index Membership
        hist_override_ids = {h.company_id for h in catalog.index_membership_history}
        for co in catalog.companies:
            await cur.execute(
                """
                INSERT INTO companies (
                    company_id, name, nse_symbol, bse_code, isin, sector, industry,
                    company_type, taxonomy_type, analysis_archetype, default_basis,
                    fiscal_year_end_month, has_listed_subsidiaries, has_nbfc_subsidiary, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    nse_symbol = EXCLUDED.nse_symbol,
                    bse_code = EXCLUDED.bse_code,
                    isin = EXCLUDED.isin,
                    sector = EXCLUDED.sector,
                    industry = EXCLUDED.industry,
                    company_type = EXCLUDED.company_type,
                    taxonomy_type = EXCLUDED.taxonomy_type,
                    analysis_archetype = EXCLUDED.analysis_archetype,
                    default_basis = EXCLUDED.default_basis,
                    fiscal_year_end_month = EXCLUDED.fiscal_year_end_month,
                    has_listed_subsidiaries = EXCLUDED.has_listed_subsidiaries,
                    has_nbfc_subsidiary = EXCLUDED.has_nbfc_subsidiary,
                    status = EXCLUDED.status
                """,
                (
                    co.company_id,
                    co.name,
                    co.nse_symbol,
                    co.bse_code,
                    co.isin,
                    co.sector,
                    co.industry,
                    co.company_type,
                    co.taxonomy_type,
                    co.analysis_archetype,
                    co.default_basis,
                    co.fiscal_year_end_month,
                    co.has_listed_subsidiaries,
                    co.has_nbfc_subsidiary,
                    co.status,
                ),
            )
            counts["companies"] += 1

            # Always include NSE symbol, official name, and curated short aliases (case-normalized)
            alias_set = {co.nse_symbol, co.name, *co.aliases}
            alias_rows = [(a.strip(), co.company_id) for a in sorted(alias_set) if a.strip()]
            if alias_rows:
                await cur.executemany(
                    """
                    INSERT INTO company_aliases (alias, company_id)
                    VALUES (%s, %s)
                    ON CONFLICT (alias, company_id) DO NOTHING
                    """,
                    alias_rows,
                )
                counts["aliases"] += len(alias_rows)

            # Seed SCD-2 index membership: use explicit `index_membership_history` entry date
            # when recorded (e.g., TRENT/BEL/ETERNAL/JIOFIN) and baseline `2020-04-01` for
            # long-standing Nifty 50 constituents so pre-2025 PIT screens stay survivorship-safe.
            if co.status == "active_nifty50" and co.company_id not in hist_override_ids:
                baseline_from = min(catalog.effective_from, date(2020, 4, 1))
                await cur.execute(
                    """
                    INSERT INTO index_membership (index_name, company_id, effective_from, effective_to)
                    VALUES (%s, %s, %s, NULL)
                    ON CONFLICT (index_name, company_id, effective_from) DO NOTHING
                    """,
                    (catalog.index_name, co.company_id, baseline_from),
                )
                counts["index_membership"] += 1

            # Active identifier crosswalk rows (ISIN, NSE symbol, BSE code)
            active_ids: list[tuple[str, str]] = [
                ("isin", co.isin),
                ("nse_symbol", co.nse_symbol),
            ]
            if co.bse_code:
                active_ids.append(("bse_code", co.bse_code))
            for id_type, id_val in active_ids:
                await cur.execute(
                    """
                    INSERT INTO entity_identifier_crosswalk (
                        company_id, id_type, id_value, effective_from, effective_to, notes
                    )
                    VALUES (%s, %s, %s, %s, NULL, 'Active master catalog identifier')
                    ON CONFLICT (company_id, id_type, id_value, effective_from) DO NOTHING
                    """,
                    (co.company_id, id_type, id_val, catalog.effective_from),
                )
                counts["crosswalk"] += 1

        # 1a. Historical SCD-2 index membership intervals (additions & exclusions)
        for im in catalog.index_membership_history:
            await cur.execute(
                """
                INSERT INTO index_membership (index_name, company_id, effective_from, effective_to)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (index_name, company_id, effective_from) DO UPDATE SET
                    effective_to = EXCLUDED.effective_to
                """,
                (catalog.index_name, im.company_id, im.effective_from, im.effective_to),
            )
            counts["index_membership"] += 1

        # 1b. Historical identifier crosswalk rows (rebrands / demergers / split ISIN changes)
        for hist in catalog.identifier_history:
            await cur.execute(
                """
                INSERT INTO entity_identifier_crosswalk (
                    company_id, id_type, id_value, effective_from, effective_to, notes
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_id, id_type, id_value, effective_from) DO UPDATE SET
                    effective_to = EXCLUDED.effective_to,
                    notes = EXCLUDED.notes
                """,
                (
                    hist.company_id,
                    hist.id_type,
                    hist.id_value,
                    hist.effective_from,
                    hist.effective_to,
                    hist.notes,
                ),
            )
            counts["crosswalk"] += 1

        # 2. Listed-Subsidiary Holdings (for Holdco SOTP & Bank Core P/ABV)
        for h in catalog.entity_holdings:
            await cur.execute(
                """
                INSERT INTO entity_holdings (
                    parent_company_id, subsidiary_name, subsidiary_company_id,
                    listed_nse_symbol, stake_pct, is_consolidated, is_financial_lender,
                    default_holdco_disc_pct, book_carrying_value_inr_crore,
                    book_nci_inr_crore, effective_from, effective_to
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (parent_company_id, subsidiary_name, effective_from) DO UPDATE SET
                    subsidiary_company_id = EXCLUDED.subsidiary_company_id,
                    listed_nse_symbol = EXCLUDED.listed_nse_symbol,
                    stake_pct = EXCLUDED.stake_pct,
                    is_consolidated = EXCLUDED.is_consolidated,
                    is_financial_lender = EXCLUDED.is_financial_lender,
                    default_holdco_disc_pct = EXCLUDED.default_holdco_disc_pct,
                    book_carrying_value_inr_crore = COALESCE(
                        EXCLUDED.book_carrying_value_inr_crore,
                        entity_holdings.book_carrying_value_inr_crore
                    ),
                    book_nci_inr_crore = COALESCE(
                        EXCLUDED.book_nci_inr_crore,
                        entity_holdings.book_nci_inr_crore
                    ),
                    effective_to = EXCLUDED.effective_to
                """,
                (
                    h.parent_company_id,
                    h.subsidiary_name,
                    h.subsidiary_company_id,
                    h.listed_nse_symbol,
                    h.stake_pct,
                    h.is_consolidated,
                    h.is_financial_lender,
                    h.default_holdco_disc_pct,
                    h.book_carrying_value_inr_crore,
                    h.book_nci_inr_crore,
                    h.effective_from,
                    h.effective_to,
                ),
            )
            counts["entity_holdings"] += 1

        # 3. Symmetric Sector Peers
        for grp in catalog.peer_groups:
            for c_id in grp.members:
                for p_id in grp.members:
                    # Exclude self-pairs so peer queries never compare a company to itself.
                    if c_id == p_id:
                        continue
                    await cur.execute(
                        """
                        INSERT INTO peers (company_id, peer_id, reason)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (company_id, peer_id) DO UPDATE SET reason = EXCLUDED.reason
                        """,
                        (c_id, p_id, grp.reason),
                    )
                    counts["peers"] += 1

        # 3B. Directed Conglomerate SOTP Benchmark Peers (asymmetric: parent -> division peers)
        for dp in catalog.directed_peers:
            for p_id in dp.peers:
                if dp.company_id == p_id:
                    continue
                await cur.execute(
                    """
                    INSERT INTO peers (company_id, peer_id, reason)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (company_id, peer_id) DO UPDATE SET reason = EXCLUDED.reason
                    """,
                    (dp.company_id, p_id, dp.reason),
                )
                counts["peers"] += 1

        # 4. Macro Anchors
        for m in catalog.macro_anchors:
            await cur.execute(
                """
                INSERT INTO macro_anchors (
                    anchor_date, gsec_10y_pct, sovereign_spread_pct, india_erp_pct,
                    usd_inr, brent_usd, rbi_repo_pct, source
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (anchor_date) DO UPDATE SET
                    gsec_10y_pct = EXCLUDED.gsec_10y_pct,
                    sovereign_spread_pct = EXCLUDED.sovereign_spread_pct,
                    india_erp_pct = EXCLUDED.india_erp_pct,
                    usd_inr = COALESCE(EXCLUDED.usd_inr, macro_anchors.usd_inr),
                    brent_usd = COALESCE(EXCLUDED.brent_usd, macro_anchors.brent_usd),
                    rbi_repo_pct = COALESCE(EXCLUDED.rbi_repo_pct, macro_anchors.rbi_repo_pct),
                    source = EXCLUDED.source
                """,
                (
                    m.anchor_date,
                    m.gsec_10y_pct,
                    m.sovereign_spread_pct,
                    m.india_erp_pct,
                    m.usd_inr,
                    m.brent_usd,
                    m.rbi_repo_pct,
                    m.source,
                ),
            )
            counts["macro_anchors"] += 1

        # 5. Structural & Accounting Regime Breaks (idempotent by company_id + event_date + title)
        # Uses SELECT-before-INSERT because `events` uses a surrogate PK without a unique index.
        for ev in catalog.events:
            await cur.execute(
                """
                SELECT 1 FROM events
                WHERE company_id = %s AND event_date = %s AND title = %s
                """,
                (ev.company_id, ev.event_date, ev.title),
            )
            if await cur.fetchone() is None:
                await cur.execute(
                    """
                    INSERT INTO events (company_id, event_date, category, title, url, summary)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (ev.company_id, ev.event_date, ev.category, ev.title, ev.url, ev.summary),
                )
                counts["events"] += 1

        # 6. Historical Methodology, Regulatory & Tax Seams
        for seam in seams:
            await cur.execute(
                """
                INSERT INTO methodology_seams (
                    seam_id, domain, effective_date, end_date, title, impact_summary, guardrail_rule
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (seam_id) DO UPDATE SET
                    domain = EXCLUDED.domain,
                    effective_date = EXCLUDED.effective_date,
                    end_date = EXCLUDED.end_date,
                    title = EXCLUDED.title,
                    impact_summary = EXCLUDED.impact_summary,
                    guardrail_rule = EXCLUDED.guardrail_rule
                """,
                (
                    seam.seam_id,
                    seam.domain,
                    seam.effective_date,
                    seam.end_date,
                    seam.title,
                    seam.impact_summary,
                    seam.guardrail_rule,
                ),
            )
            counts["methodology_seams"] += 1

        await conn.commit()

    # Best-effort load of curated SPOS demerger & TERP rights overrides into `corporate_actions`
    try:
        from fa_rag.ingestion.market_data import load_corporate_action_overrides
        from fa_rag.ingestion.xbrl_loader import persist_corporate_actions

        overrides = load_corporate_action_overrides()
        if overrides:
            counts["corporate_action_overrides"] = await persist_corporate_actions(
                overrides, dsn=conn_str
            )
    except Exception as exc:  # noqa: BLE001 - never break minimal seed tests
        logging.getLogger(__name__).debug("corporate_action_overrides load skipped: %s", exc)

    return counts
