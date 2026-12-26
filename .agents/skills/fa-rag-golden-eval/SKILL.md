---
name: fa-rag-golden-eval
description: >-
  Run the fa_rag zero-cost CI chaos suite, validate evals/golden_set.yaml invariants,
  inspect query_traces telemetry (verifier_strip_rate, verifier_regen_count, S0 abstention),
  and add new regression test cases after fixing bugs.
---

# `fa_rag` Golden Eval & Chaos Regression Runbook

Use this skill after any change to `compute.py`, `verifier.py`, `workflow.py`, `skills.py`, `xbrl_parser.py`, or `config/`.

## Workflow
1. **Run Full Unit & Chaos Suite:**
   - Execute `uv run pytest -v` and confirm 100% pass with zero regressions.
   - Execute `uv run ruff check src tests` to verify lint and typing hygiene.
2. **Check Golden Set Schema Alignment:**
   - Inspect `evals/golden_set.yaml` and confirm every `expected_lane` belongs to the v2.6 6-lane enum (`clarify | degraded_sql | learn | lookup | research | report`).
3. **Audit Verifier Strictness:**
   - Confirm bare financial quantities (`₹5,000 Cr`, `15%`, `3x`) remain caught on company turns (`allow_bare_concept_numbers=False`).
   - Confirm directional sign flips (`{{d:n}}`), YoY-vs-QoQ basis mislabeling, Revenue-vs-PAT alias swaps, and post-`:as_of` temporal leaks are all caught and trigger repair/stripping.
4. **Add Regression Coverage:**
   - Whenever a real-world bug is discovered (e.g., sub-1% XBRL percentage scaling or non-contiguous TTM sums), add a deterministic offline test in `tests/test_phase0_xbrl.py` or `tests/test_phase1.py` before closing the task.
