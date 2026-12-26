# `fa_rag` v2.6 — Repository Rules & Architectural Invariants

Always enforce these non-negotiable invariants when modifying code, configs, migrations, or skills in this repository:

1. **Zero LLM Arithmetic & Alias-Only Company Prose:**
   - All financial figures, ratios, multiples, and deltas come strictly from PostgreSQL and `src/fa_rag/domain/compute.py`.
   - Company-turn prose (`allow_bare_concept_numbers=False`) must NEVER contain bare financial numbers or numeric benchmark thresholds (`> 15%`, `< 3x`, `70% PCR`). Express threshold evaluations qualitatively via `ComputeFact.status_tag` from `src/fa_rag/domain/skills.py`.
2. **4-Taxonomy & Basis Invariants:**
   - `bank` (`bank_igaap`) -> `default_basis = 'standalone'`; block EBITDA, EV/EBITDA, industrial D/E, CFO/EBITDA, CFO/PAT, CCC, Beneish M-Score.
   - `insurer` (`insurer_irdai_indas117`) -> `default_basis = 'standalone'`; always check filing-level `accounting_standard` (`irdai_schedule_ii` vs `irdai_ind_as_117`) across FY26–27.
   - `nbfc` (`nbfc_indas`) -> `default_basis = 'consolidated'`.
   - `conglomerate_sotp` with `has_nbfc_subsidiary = True` -> hard-block consolidated EV/EBITDA; route to SOTP.
   - Respect per-company standalone exceptions (e.g., `NESTLEIND`).
3. **Module Layout Guardrail:**
   - `src/fa_rag/config.py` is a module file. NEVER create a `src/fa_rag/config/` package directory (it would shadow `fa_rag.config`). Put runtime skill loaders and evaluators in `src/fa_rag/domain/skills.py` and YAML/Markdown assets in top-level `config/`.
4. **Point-in-Time & Corporate-Action Hygiene:**
   - Every SQL read enforces `available_from <= :as_of` / `published_on <= :as_of` / `trade_date <= :as_of`.
   - Demerger `price_adj_multiplier` applies strictly to `prices` ONLY (never EPS/DPS/BVPS/shares).
   - Percentage scale (`0..1` vs `0..100`) in XBRL must be inferred at the **filing level**, never per scalar value `<= 1.0`.
5. **Spec v2.6 Valuation & Regulatory Framing:**
   - Never emit a single point-estimate Target Price on live company queries (use Reverse-DCF implied expectations, SOTP sensitivity bands, or peer multiple ranges).
   - No runtime SEBI investment-advice refusal guardrails in this single-user POC.
   - Surface `methodology_seams.yaml` breaks (including April 1, 2020 DDT abolition / slab-rate dividend taxation when pre-2020 lectures are retrieved).
6. **Verification Gate:**
   - Run `uv run pytest` and `uv run ruff check src tests` after every code change.
