"""
Runtime Domain Skills Loader, Archetype Guardrails & Verifier-Safe Status Tag Engine (v2.6.3).

Design invariants:
- Lives in `fa_rag.domain.skills` (NEVER `fa_rag/config/...`, which would shadow `fa_rag/config.py`).
- Loads `config/archetype_skills.yaml`, `config/metric_registry.yaml`,
  `config/skills/qglp_synthesis_skill.md`, and `config/skills/planner_research_skill.md`
  with `@lru_cache` so there is zero per-turn disk I/O.
- Acts as the single source of truth for archetype blocked metrics and deterministic
  qualitative `status_tag` enums (so `Answer` never emits bare benchmark digits that
  `_BARE_FIN_QTY_RE` in `verifier.py` would strip).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from fa_rag.domain.models import CompanyInfo

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_DIR = _REPO_ROOT / "config"
_SKILLS_DIR = _CONFIG_DIR / "skills"

# Professionally managed / institutionally owned Nifty 50 tickers where 0% promoter
# holding is structural (not promoter exit / skin-in-the-game decay).
PROFESSIONALLY_MANAGED_COMPANIES: frozenset[str] = frozenset(
    {"LT", "ITC", "HDFCBANK", "ICICIBANK", "AXISBANK", "LTIM"}
)


def _strip_frontmatter(md_text: str) -> str:
    """
    Strip optional YAML frontmatter (`--- ... ---`) before injecting a skill into a prompt.

    Skill markdown files carry YAML metadata for tooling/discovery; stripping it keeps
    the LLM prompt clean and avoids wasting tokens on registry headers.

    Example:
        >>> _strip_frontmatter("---\\nname: qglp\\n---\\n# Body")
        '# Body'
    """
    txt = md_text.strip()
    if txt.startswith("---"):
        # Split into at most 3 parts: ["", frontmatter, body]
        parts = txt.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return txt


@lru_cache(maxsize=1)
def load_archetype_skills() -> dict[str, dict[str, Any]]:
    """
    Load `config/archetype_skills.yaml` once per process.

    Cached with `maxsize=1` to eliminate per-turn disk I/O; returns `{}` if the file is
    missing so unit tests without config fixtures degrade gracefully.
    """
    path = _CONFIG_DIR / "archetype_skills.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    archetypes = raw.get("archetypes")
    return dict(archetypes) if isinstance(archetypes, dict) else {}


@lru_cache(maxsize=1)
def load_metric_registry() -> dict[str, Any]:
    """
    Load `config/metric_registry.yaml` once per process.

    Cached with `maxsize=1` for zero per-turn disk reads; returns `{}` when absent.
    """
    path = _CONFIG_DIR / "metric_registry.yaml"
    if not path.exists():
        return {}
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


@lru_cache(maxsize=1)
def load_qglp_synthesis_skill() -> str:
    """
    Load the tool-less QGLP synthesis skill (`config/skills/qglp_synthesis_skill.md`).

    Strips YAML frontmatter so only actionable synthesis instructions enter the prompt.
    """
    path = _SKILLS_DIR / "qglp_synthesis_skill.md"
    if not path.exists():
        return ""
    return _strip_frontmatter(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_planner_research_skill() -> str:
    """
    Load the CaMeL Planner orchestration playbook (`config/skills/planner_research_skill.md`).

    Strips YAML frontmatter before prompt injection; cached once per process.
    """
    path = _SKILLS_DIR / "planner_research_skill.md"
    if not path.exists():
        return ""
    return _strip_frontmatter(path.read_text(encoding="utf-8"))


def get_blocked_metrics_for_company(company: CompanyInfo | None, basis: str) -> set[str]:
    """
    Return the authoritative set of blocked metric slugs for `company` under `basis`,
    loaded directly from `config/archetype_skills.yaml`.

    Resolution order:
    1. Look up `company.analysis_archetype`, falling back to `company.company_type`.
    2. Normalize shorthand `"ebitda"` -> `"reported_ebitda"` so downstream filters match
       canonical metric slugs.
    3. If `company.has_nbfc_subsidiary` is True and `basis == "consolidated"`, hard-block
       consolidated EV/EBITDA variants because mixing captive NBFC debt/spreads with
       industrial operating cash flows distorts EV/EBITDA (must route to SOTP).

    Example:
        >>> # For a conglomerate with an NBFC subsidiary on consolidated basis:
        >>> # "ev_to_ebitda_reported" and "ev_to_ebitda_pre_ind_as_116" are included.
    """
    if company is None:
        return set()
    skills = load_archetype_skills()
    cfg = skills.get(company.analysis_archetype) or skills.get(company.company_type) or {}
    blocked = {str(m) for m in (cfg.get("blocked_metrics") or [])}

    # Normalize shorthand `ebitda` -> `reported_ebitda` if ever present in YAML
    if "ebitda" in blocked:
        blocked.add("reported_ebitda")

    # Consolidated EV/EBITDA is invalid when an NBFC subsidiary's funding debt sits on-book
    if company.has_nbfc_subsidiary and basis == "consolidated":
        nbfc_sub_blocked = cfg.get("blocked_metrics_if_nbfc_sub") or [
            "ev_to_ebitda_reported",
            "ev_to_ebitda_pre_ind_as_116",
        ]
        blocked.update(str(m) for m in nbfc_sub_blocked)

    return blocked


def format_archetype_skill_slice(companies: list[CompanyInfo]) -> str:
    """
    Render compact, matched `archetype_skills.yaml` guidance blocks ONLY for the active
    companies on this turn (placed in the mutable prompt tail to keep the static prefix frozen).

    Deduplicates by `analysis_archetype` so peer comparisons of two companies in the same
    archetype (e.g., two `bank` tickers) emit the guidance block only once.

    Example:
        >>> # format_archetype_skill_slice([]) -> ""
        >>> # format_archetype_skill_slice([hdfcbank]) -> "- **Archetype `bank`** ..."
    """
    if not companies:
        return ""
    skills = load_archetype_skills()
    blocks: list[str] = []
    seen_arch: set[str] = set()

    for co in companies:
        arch = co.analysis_archetype
        if arch in seen_arch:
            continue
        seen_arch.add(arch)
        cfg = skills.get(arch)
        if not cfg:
            continue
        lines = [f"- **Archetype `{arch}`** (taxonomy=`{co.taxonomy_type}`, default_basis=`{co.default_basis}`):"]
        if cfg.get("valuation_lenses"):
            lines.append("  - Valuation lenses: " + ", ".join(str(x) for x in cfg["valuation_lenses"]))
        if cfg.get("industry_kpi_hints"):
            lines.append("  - Key operational KPIs: " + ", ".join(str(x) for x in cfg["industry_kpi_hints"]))
        if cfg.get("moat_focus"):
            lines.append("  - Moat focus: " + ", ".join(str(x) for x in cfg["moat_focus"]))
        if cfg.get("special_guardrails"):
            for g in cfg["special_guardrails"]:
                lines.append(f"  - Guardrail: {g}")
        blocks.append("\n".join(lines))

    return "\n".join(blocks)


def evaluate_fact_status_tag(
    metric: str,
    value: float | None,
    *,
    company: CompanyInfo | None = None,
    context_metrics: dict[str, float] | None = None,
) -> str | None:
    """
    Deterministically map a verified numeric fact to a verifier-safe qualitative `status_tag`
    (zero LLM math, zero bare benchmark digits required in prose).

    Why: Company-turn prose forbids bare numeric thresholds (like `> 15%` or `< 1.0x`)
    because `_BARE_FIN_QTY_RE` in `verifier.py` strips un-aliased financial quantities.
    Pre-computing `status_tag` in Python lets the Answer node express threshold judgements
    qualitatively (e.g. `passes_durability_bar`, `fortress_low_leverage`).

    Example:
        >>> evaluate_fact_status_tag("roce_ebit", 22.5)
        'strong_capital_efficiency'
        >>> evaluate_fact_status_tag("effective_tax_rate_pct", 25.1)
        'aligned_with_statutory_115baa'
        >>> evaluate_fact_status_tag("unknown_metric", 10.0) is None
        True
    """
    if value is None:
        return None
    ctx = context_metrics or {}
    ctype = company.company_type if company else "non_financial"
    cid = company.company_id if company else ""

    if metric == "roce_ebit":
        if value >= 20.0:
            return "strong_capital_efficiency"
        if value >= 15.0:
            return "passes_durability_bar"
        if value >= 10.0:
            return "moderate_capital_efficiency"
        return "below_capital_efficiency_bar"

    if metric in ("roe", "roic_incl_goodwill", "roic_ex_goodwill"):
        if value >= 20.0:
            return "strong_return_on_capital"
        if value >= 15.0:
            return "passes_durability_bar"
        if value >= 10.0:
            return "moderate_return_on_capital"
        return "below_durability_bar"

    if metric == "d_e_ex_leases" and ctype == "non_financial":
        if value < 0.5:
            return "fortress_low_leverage"
        if value < 1.0:
            return "manageable_leverage"
        return "elevated_leverage_watch"

    if metric == "interest_coverage" and ctype == "non_financial":
        # Under Ind-AS 116, lease-heavy operators carry notional lease interest in finance costs
        if company and company.analysis_archetype == "lease_heavy" and value < 4.0:
            return "lease_heavy_verify_cash_interest_coverage"
        if value >= 4.0:
            return "comfortable_interest_buffer"
        if value >= 3.0:
            return "thin_interest_buffer"
        return "below_lender_coverage_floor"

    if metric == "cfo_to_ebitda" and ctype == "non_financial":
        return "strong_cash_conversion" if value >= 70.0 else "weak_cash_conversion_watch"

    if metric == "cfo_to_pat_5y" and ctype == "non_financial":
        # Require 5Y CFO/EBITDA >= 70% when available so non-operating gains don't mask weak ops
        cfo_eb = ctx.get("cfo_to_ebitda_5y")
        if value >= 100.0 and (cfo_eb is None or cfo_eb >= 70.0):
            return "high_cash_conversion_quality"
        if value >= 80.0 and (cfo_eb is None or cfo_eb >= 70.0):
            return "acceptable_cash_conversion"
        return "weak_cash_conversion_red_flag"

    if metric == "fcf" and ctype == "non_financial":
        if value > 0:
            return "self_funded_positive_fcf"
        # Distinguish expansionary capex cycles (capex >= 1.5x depreciation) from cash bleed
        capex_dep = ctx.get("capex_to_depreciation")
        if capex_dep is not None:
            if capex_dep >= 1.5:
                return "growth_capex_investment_phase"
            return "maintenance_fcf_bleed_red_flag"
        return "negative_fcf_verify_capex_mix"

    if metric == "effective_tax_rate_pct":
        # Indian corporate tax under Section 115BAA is ~25.17% (22% + surcharge + cess)
        if 22.0 <= value <= 28.0:
            return "aligned_with_statutory_115baa"
        if value < 22.0:
            return "low_tax_rate_verify_exemptions"
        return "elevated_tax_rate_watch"

    if metric == "crar_pct":
        if ctype == "bank":
            # RBI Basel III minimum CRAR with CCB is 11.5% for Indian scheduled banks
            if value >= 16.0:
                return "strong_growth_capital_buffer"
            if value >= 11.5:
                return "adequate_above_rbi_floor"
            return "near_or_below_rbi_crar_floor"
        if ctype == "nbfc":
            # RBI regulatory CRAR floor for NBFCs is 15.0%
            if value >= 18.0:
                return "strong_nbfc_capital_buffer"
            if value >= 15.0:
                return "adequate_above_rbi_nbfc_floor"
            return "below_rbi_nbfc_crar_floor"

    if metric == "nnpa_pct" and ctype in ("bank", "nbfc"):
        if value <= 0.5:
            return "pristine_net_npa"
        if value <= 1.0:
            return "contained_net_npa"
        return "elevated_asset_quality_stress"

    if metric == "cd_ratio_pct" and ctype == "bank":
        if value <= 80.0:
            return "balanced_credit_deposit_ratio"
        if value <= 85.0:
            return "moderate_cd_ratio_watch"
        return "stretched_cd_ratio_funding_watch"

    if metric == "solvency_ratio" and ctype == "insurer":
        # IRDAI mandated minimum solvency ratio for Indian insurers is 1.50x
        if value >= 1.8:
            return "strong_irdai_solvency_buffer"
        if value >= 1.5:
            return "adequate_above_irdai_floor"
        return "near_or_below_irdai_solvency_floor"

    if metric == "pledged_pct":
        if value == 0.0:
            return "zero_promoter_pledge"
        if value <= 10.0:
            return "low_promoter_pledge"
        if value <= 25.0:
            return "moderate_promoter_pledge_watch"
        return "high_promoter_pledge_red_flag"

    if metric == "promoter_pct":
        # Exempt institutionally owned blue-chips (e.g., HDFCBANK, ITC, LT) from low-stake flag
        if value == 0.0 and cid in PROFESSIONALLY_MANAGED_COMPANIES:
            return "professionally_managed_zero_promoter"
        if value >= 50.0:
            return "majority_promoter_ownership"
        if value >= 25.0:
            return "meaningful_promoter_stake"
        return "low_promoter_stake_check_governance"

    if metric == "financial_rpt_pct_networth":
        if value == 0.0:
            return "zero_promoter_financial_rpt"
        if value <= 5.0:
            return "contained_financial_rpt_exposure"
        return "elevated_financial_rpt_tunneling_watch"

    if metric == "mnc_royalty_pct_pbt":
        if value <= 5.0:
            return "contained_mnc_royalty_outflow"
        if value <= 10.0:
            return "moderate_mnc_royalty_watch"
        return "elevated_mnc_royalty_drain_watch"

    if metric == "cet1_ratio_pct" and ctype == "bank":
        if value >= 14.0:
            return "strong_cet1_capital_buffer"
        if value >= 8.0:
            return "adequate_above_rbi_cet1_floor"
        return "near_or_below_rbi_cet1_floor"

    if metric == "tier1_crar_pct" and ctype == "bank":
        if value >= 14.5:
            return "strong_tier1_capital_buffer"
        if value >= 9.5:
            return "adequate_above_rbi_tier1_floor"
        return "near_or_below_rbi_tier1_floor"

    if metric == "beneish_m_score" and ctype == "non_financial":
        return "elevated_earnings_manipulation_watch" if value > -1.78 else "within_normal_accrual_band"

    if metric == "other_income_pct_pbt" and ctype == "non_financial":
        if value <= 15.0:
            return "core_operating_earnings_quality"
        if value <= 30.0:
            return "moderate_non_operating_income"
        return "high_other_income_reliance_watch"

    if metric == "ccc_days" and ctype == "non_financial":
        if value < 0.0:
            return "negative_working_capital_self_funded"
        if value <= 60.0:
            return "efficient_working_capital_cycle"
        if value <= 120.0:
            return "moderate_working_capital_cycle"
        return "stretched_working_capital_watch"

    if metric == "roic_vs_wacc_spread_pct" and ctype == "non_financial":
        if value >= 5.0:
            return "strong_value_creation_above_wacc"
        if value > 0.0:
            return "positive_value_creation_spread"
        return "value_destroying_below_wacc"

    if metric == "adtv_20d_inr_crore":
        if value >= 100.0:
            return "high_institutional_liquidity"
        if value >= 20.0:
            return "moderate_institutional_liquidity"
        return "low_liquidity_impact_cost_watch"

    if metric == "sharpe_ratio":
        if value >= 1.0:
            return "strong_risk_adjusted_return"
        if value >= 0.3:
            return "positive_risk_adjusted_return"
        return "weak_risk_adjusted_return"

    if metric == "free_float_pct":
        if value < 25.0:
            return "low_free_float_overhang_watch"
        if value >= 50.0:
            return "deep_public_free_float"
        return "adequate_free_float"

    if metric in ("rnoa", "roiic_3y", "roiic_5y"):
        if value >= 20.0:
            return "strong_incremental_capital_return"
        if value >= 15.0:
            return "passes_durability_bar"
        if value >= 10.0:
            return "moderate_return_on_capital"
        return "below_durability_bar"

    if metric == "reverse_dcf_implied_fcf_cagr_pct":
        if value > 18.0:
            return "aggressive_above_nifty500_top_decile_base_rate"
        if value > 12.0:
            return "demanding_above_nifty500_median_base_rate"
        if value >= 6.0:
            return "reasonable_within_nifty500_base_rate"
        return "conservative_below_nifty500_median_base_rate"

    if metric == "sotp_listed_subs_pct_of_mcap":
        return (
            "material_sotp_listed_subsidiaries"
            if value >= 15.0
            else "minor_listed_subsidiary_contribution"
        )

    if metric == "ev_to_mid_cycle_ebitda":
        if value <= 8.0:
            return "trough_or_mid_cycle_multiple"
        if value <= 12.0:
            return "fair_mid_cycle_multiple"
        return "elevated_mid_cycle_multiple_watch"

    if metric == "dividend_yield_vs_gsec_spread_pct":
        if value >= 0.0:
            return "yield_exceeds_sovereign_10y_gsec"
        if value >= -2.0:
            return "moderate_yield_below_10y_gsec"
        return "low_yield_vs_10y_gsec"

    if metric == "roe_vs_coe_spread_pct":
        if value >= 5.0:
            return "strong_excess_return_above_coe"
        if value > 0.0:
            return "positive_excess_return_above_coe"
        return "below_cost_of_equity_watch"

    if metric == "pledged_pct_3y_delta":
        if value > 5.0:
            return "rising_promoter_pledge_red_flag"
        if value < -5.0:
            return "deleveraging_promoter_pledge_improvement"
        return "stable_promoter_pledge_trend"

    if metric == "share_count_cagr_5y_pct":
        if value < -0.2:
            return "accretive_buyback_share_shrinkage"
        if value <= 0.5:
            return "zero_or_minimal_equity_dilution"
        if value <= 2.5:
            return "moderate_equity_dilution_watch"
        return "dilutive_share_issuance_red_flag"

    if metric == "cash_yield_pct" and ctype == "non_financial":
        if value < 3.0:
            return "low_cash_yield_forensic_watch"
        if value <= 9.5:
            return "normal_treasury_cash_yield"
        return "high_other_income_yield_check_one_offs"

    return None


def format_percentile_band(pct_rank: float | None) -> str | None:
    """Map a 0..100 Nifty 50 cross-sectional percentile rank to a verifier-safe qualitative band."""
    if pct_rank is None:
        return None
    if pct_rank >= 75.0:
        return "top_quartile_nifty50"
    if pct_rank >= 50.0:
        return "upper_mid_nifty50"
    if pct_rank >= 25.0:
        return "lower_mid_nifty50"
    return "bottom_quartile_nifty50"
