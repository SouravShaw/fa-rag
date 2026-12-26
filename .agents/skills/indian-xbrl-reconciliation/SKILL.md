---
name: indian-xbrl-reconciliation
description: >-
  Audit and debug NSE/BSE SEBI XBRL filings across all 4 Indian accounting taxonomies
  (Ind-AS C&I, Ind-AS NBFC, Bank I-GAAP, IRDAI Schedule II / Ind-AS 117), inspect
  quarantined filings, and verify filing-level 0..1 vs 0..100 percentage scaling.
---

# Indian XBRL Reconciliation Runbook (`fa_rag` v2.6)

Use this skill whenever ingesting NSE XBRL filings, investigating `data/quarantine/*.json` failures, or auditing parsed numbers in PostgreSQL `financials`, `shareholding`, and `rpt_transactions`.

## Checklist
1. **Inspect Quarantines First:**
   - Check `data/quarantine/*.json` for failed checks (`indas_pl_to_pbt`, `indas_bs_balance`, `bank_nii_to_ppop`, `bank_pbt_to_pat`, `insurer_pbt_to_pat`).
   - Confirm whether the failure is a missing XBRL tag alias in `src/fa_rag/ingestion/xbrl_parser.py` (`TAXONOMY_TAG_MAPS`) or an Associate/JV pre- vs. post-tax placement difference.
2. **Verify Filing-Level Percentage Scaling:**
   - Never judge `0..1` vs `0..100` scale on a single scalar tag (sub-1% NNPA like `0.41%` or promoter pledge `0.85%` will explode 100x under naive `<= 1` checks).
   - Confirm `_infer_pct_scale_mode()` detects `percent_0_100` whenever any tag in the filing exceeds `1.0` (e.g., `CRAR = 19.80`, `Promoter% = 50.44`).
3. **Verify Point-in-Time Sidecars & Period Classification:**
   - Confirm `.meta.json` sidecar `available_from` uses the NSE `broadcast_Date` (not download date).
   - Confirm 3M Q4 contexts (`80..98` days) load as `period_type='quarterly'`, `derived_source='reported'`, and transitional FYs (e.g., 15M `NESTLEIND` FY24) preserve exact `period_months`.
4. **Verify FY26–27 Insurer Accounting Standard Tagging:**
   - Confirm `detect_accounting_standard()` tags `irdai_schedule_ii` vs. `irdai_ind_as_117` accurately per filing so peer comparisons emit the comparability seam warning.
5. **Run Verification Tests:**
   - Execute `uv run pytest tests/test_phase0_xbrl.py`.
