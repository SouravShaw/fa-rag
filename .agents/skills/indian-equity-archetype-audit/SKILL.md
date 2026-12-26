---
name: indian-equity-archetype-audit
description: >-
  Audit fa-rag responses, Compute Stage formulas, and valuation outputs across all 8 Indian
  equity archetypes (core_compounder, lease_heavy, conglomerate_sotp, cyclical_commodity,
  psu_utility, bank, nbfc, insurer), checking Ind-AS 116 pairing, Holdco SOTP blocks,
  Same-Quarter YoY deltas, and methodology seams.
---

# Indian Equity Archetype Audit Playbook (`fa_rag` v2.6)

Use this skill when reviewing or improving company analysis responses, valuation math in `src/fa_rag/domain/compute.py`, or archetype guidance in `config/archetype_skills.yaml` and `config/skills/qglp_synthesis_skill.md`.

## Archetype & Accounting Audit Checks
1. **Basis & Blocked-Metric Enforcement:**
   - `bank`: `standalone` default; EBITDA, EV/EBITDA, industrial D/E, CFO/PAT, CCC, and Beneish M-Score must be blocked.
   - `insurer`: `standalone` default; check `irdai_schedule_ii` vs. `irdai_ind_as_117` seam on FY26–27 comparisons.
   - `nbfc`: `consolidated` default; EBITDA, EV/EBITDA, industrial D/E, and CASA must be blocked.
   - `conglomerate_sotp` with `has_nbfc_subsidiary = True` (`LT`, `M&M`, `GRASIM`, `BAJAJFINSV`): consolidated EV/EBITDA must be hard-blocked with an SOTP recovery hint.
2. **TTM & Transitional-FY Integrity:**
   - Verify TTM P/E and TTM EV/EBITDA only sum 4 **contiguous** 3-month quarters (`_are_four_consecutive_quarters`).
   - Verify 15-month transitional FY fallbacks annualize via `* 12 / period_months` with a methodology warning.
3. **Full EV & Ind-AS 116 Pairing:**
   - Confirm EV includes `+ preference_capital - other_bank_balances - associates_investments`.
   - When `lease_liabilities / total_debt_incl_leases > 20%` or `analysis_archetype == 'lease_heavy'`, confirm paired `ev_to_ebitda_reported` and `ev_to_ebitda_pre_ind_as_116` are evaluated and lease-interest impact on interest coverage is noted.
4. **Seasonality & Verifier Hygiene:**
   - Confirm quarterly deltas prefer `same_quarter_yoy` (`Q2FY27` vs `Q2FY26`) and flag `seasonal_qoq_only` when falling back to sequential QoQ.
   - Confirm zero bare financial benchmarks appear in prose (`verifier_stripped_sentences == 0`) and `status_tag` enums drive qualitative threshold commentary.
   - Confirm post-April 2020 slab-rate dividend tax seam overrides pre-2020 lecture claims.
