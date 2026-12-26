# Fundamental Analysis AI Assistant — Build Specification v2.6

**Prepared for:** Sourav Shaw
**Version:** 2.6.5 (Cross-Verified Institutional Build Spec + Phase 2 Filings RAG & Phase 3 Agentic Research/MCP — Google Gemini Edition)
**Date:** 12 December 2026
**Scope:** Nifty 50 POC (+ Nifty 200/500 & Listed-Subsidiary Peer Financials)

---

## Executive Summary

A budgeted, tool-calling fundamental analysis assistant built on **PostgreSQL 16 (`pgvector` 0.8+)**, **async LangGraph 1.2+ (`langgraph-checkpoint-postgres`)**, **LangChain (`langchain` + `langchain-google-genai`)**, a shared framework-agnostic **Python domain/repository service layer**, and **Google Gemini** (`gemini-embedding-2` + Gemini chat models) as the unified model provider.

**Core Architectural Pillars:**
- **Numbers come strictly from SQL and deterministic Python code**; the LLM never computes arithmetic or emits bare financial figures.
- **Tiered XBRL ingestion across all 4 Indian reporting taxonomies** (`Ind-AS C&I`, `Ind-AS NBFC`, `Banking GAAP / BR Act Form A/B`, `IRDAI / Ind-AS 117 Insurer`), combining flat SEBI `in-capmkt` XBRL utilities (**Reg-33 Consolidated + Standalone**, **Reg-23(9) Half-Yearly RPTs**, **Reg-31 Shareholding**) + **SAST Reg-31** encumbrance events across all 50 Nifty tickers (+ Nifty 200 peers) with **Docling (MIT) + Concall Dialogue Parser** on 10 POC PDF tickers, gated cleanly by a **Metric Coverage Matrix**.
- **Point-in-time & corporate-action hygiene:** canonical `value_inr_crore` storage, explicit 3-month Q4 ingestion (never blind `FY − 9M`), `share_basis_date`-aware Ind-AS 33 split/bonus adjustments, inverse share-count adjustments (`1 / factor`), price-only NSE demerger `price_adj_multiplier` (never applied to EPS/DPS/BVPS), Rights TERP & merger handling, and `index_membership` survivorship protection.
- **Direct `coupled_intake` + 6-lane precedence router** featuring a **zero-LLM degraded SQL fallback**, KV-cache-safe frozen Planner loops, **CaMeL** quarantined typed extraction, **Self-Route** full-section long-context escalation, and **Gemini Explicit Context Caching (`client.caches.create`)** for the deterministic QGLP + sector-dispatched Report DAG.
- **Truth-oriented verification (not provenance-only):** deterministic Compute Stage emits short aliases (`{{f:n}}`, `{{c:n}}`, and **signed delta aliases `{{d:n}}`**), enforces an **S0 abstention gate** across both quantitative and qualitative outputs, passes a 1-pass tool-less `Answer` node (`ThinkingConfig` reasoning prior to `response_schema`) directly into a multi-layer Verifier (DB provenance + directional verb/sign check + context-bound `QuotedFigure` against native `chunks.text_origin` + statutory-safe financial-quantity detector + targeted causal-sentence NLI + post-`:as_of` temporal-leak check) with **sentence-streaming rendering**.
- **Evals-first delivery (Phase 0):** 150–200 hand-verified golden Q&A and page-labelled retrieval cases built *before* tuning thresholds or expanding complexity.

### Changelog: v2.5 → v2.6 (Cross-Verification Fixes)

| Area | v2.5 Flaw Fixed in v2.6 |
|---|---|
| **Indian XBRL Taxonomies & `FinRE`** | Replaced single Ind-AS assumption with **4 taxonomy-specific mappers & tolerance-banded validators** (`c_and_i_indas`, `nbfc_indas`, `bank_igaap`, `insurer_irdai_indas117`) accounting for RBI's indefinite bank Ind-AS deferral and IRDAI's April 1, 2026 Ind-AS 117 transition. |
| **Tiered XBRL Scope** | Added free, structured **SEBI Reg-23(9) RPT XBRL** and **Reg-31 SHP XBRL** + **Consolidated & Standalone Reg-33 (~1,300 XMLs)** in Tier 1; deferred full Reg-34 dimensional hypercubes in favor of a Phase-2 20-tag scalar pass; added **Metric Coverage Matrix** + qualitative S0 gate. |
| **Corporate Actions & Q4 Math** | Restricted demerger `price_adj_multiplier` strictly to `prices` (removed from EPS/DPS/BVPS); added inverse share-count adjustment (`1 / factor`) & `shares_outstanding` series; added `share_basis_date` (stops Ind-AS 33 double-adjustment); added `rights`/`merger` actions & Postgres `EXP(SUM(LN(...)))`; switched to reported 3M Q4 primary with strict `FY − 9M` guard. |
| **Valuation & Accounting Hygiene** | Hard-blocked consolidated EV/EBITDA when a consolidated sub is a Bank/NBFC; hard-routed listed-sub holdcos (`Grasim`, `M&M`, `L&T`, `Bajaj Finserv`) to SOTP (default 20% holdco discount) or market-value Minority Interest; defaulted **Banks** (`company_type='bank'`) to **Standalone** KPIs + Core P/ABV + Sub SOTP (keeping NBFCs consolidated); stripped `Other Income` from `NOPAT` for ex-cash `RNOA/ROIC`, added ROIC incl./ex-Goodwill & negative-NOA `ROIIC` guard; added `adjusted_attributable_pat` (ex-exceptionals) and `index_membership`. |
| **PostgreSQL & Vector Schema** | Canonicalized `financials.value_inr_crore`; added `available_from` + PK to `shareholding`; fixed `to_tsvector` `NULL`-concatenation wipeout on table chunks via `concat_ws`; split `chunk_embeddings` from immutable `chunks` (preserving `FindingSpec` quote links on re-embedding); added `chunk_seq`, denormalized `published_on`, `text_origin`, `segments`, `entity_holdings`, `rpt_transactions`, and `LATERAL` multi-company retrieval. |
| **LangGraph 1.2 & Gemini** | Replaced `reasoning_effort` with Gemini `ThinkingConfig`; replaced cold parallel prefix caching with **Gemini Explicit Context Caching (`client.caches.create`)**; collapsed 11 routes into **6 lanes**; inverted degraded mode to **zero-LLM SQL tables**; removed `NodeTimeoutError` from `RetryPolicy`; fixed `clarify_count` reset loop; froze `AnalysisState` prefix inside Planner loop; added async post-turn verified `summary` node. |
| **Truth Verifier & Security** | Removed `calc_requests` from `Answer` (stops retry starvation); removed SEBI investment-advice input/output guardrails and universal disclaimers for personal POC usage (saving a parallel LLM call per turn); replaced brittle bare-digit whitelist (which stripped `CARO 3(xi)`, `SEBI Reg 31`, `5G`, `Form 483`) with targeted financial-quantity detection; added signed deltas `{{d:n}}`, context-bound `QuotedFigure`, causal-sentence NLI, temporal-leak check, and sentence-streaming renderer. |
| **Retrieval & Parsing** | Demoted TOC matching from hard `WHERE` filter to RRF boost (matching RIT-RAG); added `list_sections` + `read_section` (**Self-Route** long-context escalation) and **CaMeL** quarantined typed extractor; added dedicated **Concall Dialogue Parser** ahead of Docling; resolved neighbor-window vs parent-expansion token-budget contradiction. |
| **Process & Legal** | Moved Golden-Set creation to **Phase 0**; split realistic SLOs (Fast Q&A ≤ 5 s, Research ≤ 15 s); added React Markdown CSP/URL sanitization; documented SEBI RA Reg 24(7) & 3-month price-lag legal boundary for any future public launch. |

---

## Governing Rules

1. **Deterministic Numeric Authority:** Normalized financial numbers come exclusively from PostgreSQL and the Python Compute Stage. The Answer LLM emits short turn-scoped aliases (`{{f:n}}` SQL facts, `{{c:n}}` computed values, `{{d:n}}` signed deltas/comparisons) mapped 1:1 to canonical keys—never bare financial quantities. Qualitative filing, Varsity, or custom-lecture figures (`QuotedFigure`) must include target context (`about: entity/metric/period`), span-match raw `chunks.text` (never `chunks.context`, verified against `pdf_text`/`docling_table`/`plain_text`/`html` where available, never rescaled across units), and are never fed into calculators or charts. Real-company figures cited inside Varsity or custom lectures are strictly tagged `is_historical_teaching_example=True` (`[Lecture/Varsity Example — Historical]`) and never confused with live audited SQL. Synthetic toy math is allowed solely inside an explicitly labelled `illustrative_example` block when `company_ids == []`.
2. **Grounded Text & Dual S0 Abstention:** Narrative evidence comes from hybrid RAG or `read_section` with verifiable `doc_id`, `published_on <= :as_of` look-ahead safety, and chapter/single-page citations. Empty or unpopulated coverage (`grounding_state == "S0"`) triggers deterministic abstention across **both quantitative and qualitative sections** (e.g., Business & Moat / Red Flags on non-PDF companies never fall back to LLM parametric memory).
3. **Structured Relationships:** Peers, concept links, subsidiary holdings, segment economics, and point-in-time index membership come from SQL tables (`peers`, `concept_edges`, `entity_holdings`, `segments`, `index_membership`).
4. **Calibrated CaMeL Isolation & UI Sanitization:** External news (`untrusted/hostile`) and filings/Varsity (`semi-trusted`) are stored in `state["turn_evidence"]` and injected solely into the strictly tool-less `Answer` node inside `<untrusted_source id="...">` tags (visually segregating `[Unaudited External News]` from `[Exchange Filings]`). The `Planner` sees only metadata `ResultEnvelopes` plus a tool-less **Quarantined Extractor** returning constrained typed enums/IDs. The React UI enforces strict Markdown sanitization (no external images, links restricted to retrieved URLs).
5. **Immutable Replayable Memory:** Short-term memory stores structured context (`as_of_date`, entities, periods, basis) and replayable canonical `FindingSpec` references linked to immutable `chunk_id`s—never cached numeric values. Rolling conversation summaries are generated asynchronously post-turn and verified to contain zero bare financial quantities.
6. **Balanced Analytical Framing & Accounting Guardrails:** Balanced Bull-vs-Bear framing and Reverse-DCF expectations apply to full reports alongside strict accounting/archetype blocks (e.g., bank EBITDA, holdco consolidated EV/EBITDA, FY27 insurer Ind-AS 117 vs Schedule II seam warnings). No SEBI investment-advice blocking guardrails or refusal templates are enforced in the single-user personal POC.

---

## 1. Goal, Scope & Requirements

Build an AI assistant that teaches fundamental analysis using the Zerodha Varsity Fundamental Analysis module and applies institutional-grade Indian financial analysis to the Nifty 50 (with Nifty 200 peer context), delivering grounded, cited multi-turn Q&A and structured "Analyze Company X" reports.

### 1.1 POC vs. Post-POC Scope

| Capability | In Scope (POC — v2.6) | Out of Scope / Phase 2+ |
|---|---|---|
| **Learning corpus (`concepts`)** | Zerodha Varsity FA module (`zerodha.com/varsity/module/fundamental-analysis/`, all chapters) + custom local **Lecture Texts / Transcripts / PDFs** (`data/lectures/`) | Other Varsity modules |
| **Financials & Governance XBRL (Tier 1)** | All 50 Nifty tickers (+ Nifty 200 peer P&L/BS/ratios): 5Y annual + 8Q **Consolidated & Standalone** NSE/BSE Reg-33 XBRL (~1,300 Nifty-50 XMLs), **Reg-23(9) Half-Yearly RPT XBRL**, **Reg-31 Shareholding XBRL**, SAST Reg-31 encumbrance events | Tier-2 20-tag scalar extractor on **NSE Reg-34 Annual Report XBRL** (`gross_ppe`, `cwip_total`, `contingent_liab`, `auditor_fees`); full Nifty 500 |
| **Annual Reports & Concalls (PDF)** | Docling (MIT) + Concall Dialogue Parser for **~10 POC Nifty 50 tickers** (covering all 4 accounting regimes), strictly gated by `metric_coverage_matrix` | Expanding PDF coverage to all 50 tickers |
| **Prices & Corporate Actions** | Free NSE Bhavcopy MCP + CSV fallback + CM Market-Live MCP (provider-abstracted) with auditable split, bonus, demerger (`price_adj_multiplier`), rights (TERP), and merger adjustments | Real-time tick streaming, F&O / derivatives |
| **Deployment & Compliance** | Single-user personal/educational local deployment | Public multi-user launch (requires Varsity license + SEBI RA registration under Reg 24(7) or mandatory SEBI >3-month historical price lag) |

### 1.2 Functional Requirements
1. Explain any Varsity concept with chapter citations, textbook benchmarks (`QuotedFigure`), and optional synthetic `illustrative_example` callouts.
2. Return any financial line item, operational/forensic ratio, or dynamically computed valuation multiple (annual, quarterly, or same-basis TTM; cached close or live quote) for any Nifty 50 company with exact source, basis, coverage status, and `:as_of` date.
3. Surface qualitative filing/concall figures (guidance, deal TCV in USD/CC, ARPU, order book, store counts, bank CASA/NIM) as context-bound, native-unit `QuotedFigure`s with single-page citations and `text_origin` badges.
4. Screen companies across Nifty 50 / Nifty 200 peer sets by whitelisted metrics and compare peers using aligned aggregate multiples.
5. Maintain multi-turn analysis with pinned `as_of_date`, canonical `FindingSpec` hydration, and non-destructive `data_version` refresh prompts.
6. Generate a structured **"Analyze Company X"** report via a deterministic, explicitly cached Gemini DAG anchored in **Varsity FA + Motilal Oswal QGLP** (*Quality, Growth, Longevity, Price*), dispatching across **4 accounting taxonomies** and **8 valuation archetypes** (`core_compounder`, `lease_heavy`, `conglomerate_sotp`, `cyclical_commodity`, `psu_utility`, `bank`, `nbfc`, `insurer`) with Holdco SOTP and Bank Standalone + Core P/ABV defaults, Operating vs. Financing reformulation, Morningstar 5-source moat audit, Reverse-DCF with Indian base-rate checks, Ambit-style relative forensic percentiles, coverage-gated CARO/Schedule III/Concall Q&A analysis, structural-break charts, and a balanced Bull-vs-Bear Executive Summary.

### 1.3 Non-Functional Requirements (Split-Lane SLOs)

| Requirement | Target |
|---|---|
| **Numeric & Factual Integrity** | Zero unverified financial numbers (`{{f:n}}`/`{{c:n}}`/`{{d:n}}` + DB provenance cross-check); 100% directional sign accuracy via `{{d:n}}`; ≥ 95% context-bound `QuotedFigure` accuracy; targeted inline NLI on causal sentences; `verifier_strip_rate < 2%`. |
| **Latency (p95, Split by Lane)** | **Fast Q&A (`Learn` / `Lookup`):** ≤ 5.0 s (parallel intake, direct SQL/Varsity cache, sentence-streaming renderer). **Agentic `Research` (`Planner`):** ≤ 15.0 s with first progress event < 1.0 s. **Full Report DAG:** ≤ 45–60 s with Gemini Explicit Context Caching and live section streaming. |
| **Traceability** | Every figure, delta, and claim linked to canonical key, `source_doc_id`, `text_origin`, TOC section, single-page/chapter citation, or tool call. |
| **Reproducibility** | Deterministic SQL/Compute figures for identical `(query, as_of_date, data_version)` snapshots; pinned Gemini model versions with `temperature=0` on control paths (acknowledging inherent LLM prose non-determinism). |
| **Cost & Observability** | Explicit Context Caching on Report DAG (~90% input savings); `query_traces` logs route, model IDs, `prompt_version`, `node_timings`, `rerank_ms`, `cache_read_tokens`, `cache_write_tokens`, `per_node_cost_usd`, `grader_outcome`, `verifier_regen_count`, `verifier_stripped_sentences`, `deadline_hit`. |
| **Safety & Security** | Zero-LLM degraded SQL fallback; CaMeL dual-LLM isolation; React Markdown CSP/URL sanitization; `stdio` local MCP default (or `127.0.0.1` FastMCP ≥ 1.23 + Origin HTTP 403 + bearer auth + read-only Postgres role). |

---

## 2. Architecture Overview

### 2.1 Five-Layer Shared-Service Stack

1. **Sources:** Varsity FA chapters; NSE/BSE XBRL (**Reg-33 Consolidated + Standalone**, **Reg-23(9) RPTs**, **Reg-31 SHP**, plus Phase-2 scalar **Reg-34 Annual Reports**); SEBI Reg-30 forensic audits & SAST Reg-31 encumbrance disclosures; Annual Report & Concall PDFs (~10 POC tickers); NSE Bhavcopy & CM Market-Live MCP (with Bhavcopy CSV & last-SQL-close fallbacks); Live News Search API (trusted domains).
2. **Ingestion (ETL):** Varsity HTML cleaner + chunker; **4-taxonomy XBRL staging & tolerance-banded reconciliation** (`raw_xbrl_facts` → `financials` in canonical ₹ Cr + `segments` + `rpt_transactions` + `shareholding` + `ratios` with Ambit-style universe percentiles); **Concall Dialogue Pre-Parser + Docling (MIT, TableFormer + HybridChunker)** populating `document_sections`, immutable `chunks` (`chunk_seq`, `text_origin`, `concat_ws` weighted `search_tsv`, denormalized `published_on`), and separate `chunk_embeddings` via unified L2-normalized **Gemini Embedding 2** (1536 dims text + multimodal 1-page visuals); daily prices, corporate actions, and events.
3. **Storage (PostgreSQL 16 + `pgvector` 0.8+):** Single ACID database holding all relational tables, dynamic point-in-time SQL views, `metric_coverage_matrix`, immutable `chunks` + `chunk_embeddings`, `AsyncPostgresSaver` checkpoints, `query_traces`, `user_profile`, and `saved_reports`.
4. **Agent (FastAPI + async LangGraph 1.2 + `google-genai`):** Shared framework-agnostic Python domain/repository service layer serving FastAPI, LangGraph tools, and MCP identically.
5. **UI & Ops:** React + TypeScript chat with sentence-streaming rendering, CSP/URL-sanitized Markdown, code-rendered tables, structural-break charts, structured clarify buttons, visual badges (`Audited SQL` vs `Quoted Filing` vs `VLM-Transcribed` vs `Illustrative Example` vs `Unaudited News`), audit inspector, Phase-0 Golden Set CI, fake-LLM chaos suite, and offline FinGround + FinResearchBench evals.

### 2.2 End-to-End 6-Lane Agent Topology

```mermaid
flowchart TD
    U["User Turn"] --> CI["Coupled Intake<br/>(async Gemini Flash, thinking_budget=0, timeout with NO timeout retry, regex fallback)"]
    CI --> RM["resolve_and_merge<br/>(pin as_of_date, alias/crosswalk/index_membership lookup, bank=standalone default, Metric Coverage Matrix)"]
    RM --> RT{"Precedence Router (6 Lanes)"}
    RT -->|"1. Out-of-Scope / Clarify"| L1["Clarify Lane: Out-of-Scope Notice & Idempotent Clarify Interrupt<br/>(clarify_count preserved across resume)"]
    RT -->|"2. Intake Degraded"| L6["Zero-LLM Verified SQL Table / Clarify Buttons"]
    RT -->|"3. Concept"| L2["Learn Lane: Varsity Hybrid RAG (Hash-Cached)"]
    RT -->|"4. Metric / Compare / Screen"| L3["Lookup Lane: 4-Taxonomy SQL + Point-in-Time Shares"]
    RT -->|"5. Open / Multi-Hop"| L4["Research Lane: Budgeted Planner + Frozen Prefix"]
    RT -->|"6. Analyze Company X"| L5["Report DAG: Gemini Explicit Cache (caches.create) + Coverage-Gated Sections"]
    L4 --> TL["Tools: SQL Metrics, LATERAL Multi-Co Filings RAG,<br/>list_sections / read_section (Self-Route LC),<br/>extract_structured_facts (CaMeL Q-LLM), Quarantined News, Calc"]
    L2 --> CS["Deterministic Compute Stage<br/>(Canonical Cr scale, SPOS price-only vs split share-basis math,<br/>Reported 3M Q4, Paired Ind-AS 116 EV, Holdco SOTP, Signed Deltas {{d:n}})"]
    L3 --> CS
    TL --> CS
    L5 --> CS
    CS --> S0{"S0 Abstention Gate<br/>(Quant + Qual Coverage)"}
    S0 -->|"Empty / Missing Coverage"| AB["Deterministic Abstention Template (0 LLM)"]
    S0 -->|"Grounded"| AN["Tool-less Answer Node (1 Pass + 1 Verifier Repair Pass)<br/>(Gemini ThinkingConfig -> response_schema: {{f:n}}, {{c:n}}, {{d:n}}, Context-Bound QuotedFigure)"]
    AN --> VR["Independent Verifier & Sentence-Streaming Renderer<br/>(DB Provenance + Delta Sign + Quote Context + Statutory-Safe Digit Check + Causal NLI + Temporal Leak)"]
    VR --> SU["state_update + query_traces + Async Post-Turn Verified Summary"]
    L6 --> VR
```

### 2.3 Design Principles
- **Right store for each data type:** SQL owns audited numbers, holdings, segments, RPTs, and index membership; dynamic views/Compute Stage apply corporate actions and daily prices; hybrid RAG + full-section reading owns narrative text.
- **One database & one shared Python domain service layer:** Zero duplicated SQL, `:as_of` filters, corporate-action math, or RAG logic across FastAPI, LangGraph, and MCP.
- **4-taxonomy fidelity with raw lineage:** Stage raw XML facts before mapping; run taxonomy-specific tolerance-banded reconciliation (`FinMR`-style checks); canonicalize scale to ₹ Crores at ETL.
- **LLM explains; code computes, routes, verifies truth, and renders:** General frontier Gemini instruct models (no domain-fine-tuned FinLLMs); S0 abstention for missing quant or qual data; signed delta verification + targeted causal NLI.
- **Measure before adding complexity (Evals-First):** Build the Phase-0 Golden Set first; benchmark plain hybrid + rerank before enabling Contextual Retrieval, multi-query RRF, or HyDE.

---

## 3. Key Design Decisions & Rationale

| Area | Decision (v2.6) | Rationale | Rejected / Deferred |
|---|---|---|---|
| **Primary LLM & Caching** | **Google Gemini via `langchain-google-genai` (`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`)** using `reasoning_effort` / `thinking_budget`, native `with_structured_output(..., method="json_schema")`, and `cached_content` for Report DAG | Uniform LangChain/LangGraph interface across nodes, tracing, and fake-LLM CI tests; `reasoning_effort` / `thinking_budget` controls reasoning depth before constrained JSON output; `cached_content` gives deterministic ~90% input discount across all 11 parallel Report DAG sections. | Direct vendor SDK coupling inside nodes; uncached parallel fan-out; multi-provider gateway in POC. |
| **Data Store & Embeddings** | PostgreSQL 16 + `pgvector` 0.8+ with **immutable `chunks`** + separate **`chunk_embeddings`** table; unified L2-normalized **`gemini-embedding-2`** (1536 dims via MRL, official prompt prefixes `title: {t} \| text: {c}` vs `task: search result \| query: {q}` for text-only, raw unprefixed multimodal image+text) | Preserves `chunk_id` integrity for historical `FindingSpec` quotes during re-embedding; uses `gemini-embedding-2`'s actual GA prompt-prefix convention (unlike legacy `gemini-embedding-001`'s `task_type` param); `hnsw.iterative_scan = relaxed_order` (`max_scan_tuples = 20000`) scales cleanly past ~100k chunks. | Storing embeddings inline in `chunks` (breaks quote FKs on re-embed); passing legacy `task_type` param to `gemini-embedding-2`; HNSW before ~100k chunks. |
| **XBRL Architecture** | **4 taxonomy mappers** (`c_and_i_indas`, `nbfc_indas`, `bank_igaap`, `insurer_irdai_indas117`) + **Tier-1 Flat SEBI XBRL** (`Reg-33` Consol+Standalone, `Reg-23(9)` RPT, `Reg-31` SHP) + Phase-2 20-tag scalar `Reg-34` AR pass | Accounts for RBI's indefinite Ind-AS deferral on commercial banks (>30% Nifty weight) and IRDAI's April 1, 2026 Ind-AS 117 rollout; unlocks structured RPT/pledge forensics across all 50 tickers in ~1 week without MCA hypercube parser rabbit holes. | Single Ind-AS assumption; hard-quarantining banks/Q1/Q3 on `Revenue - Expenses = PBT`; full Reg-34 dimensional hypercube parser in POC. |
| **PDF Parsing & Retrieval** | **Concall Dialogue Pre-Parser + Docling (MIT, TableFormer + HybridChunker)**; `concat_ws` single weighted `STORED` `search_tsv`; **TOC soft RRF boost** (not hard `WHERE` filter); `LATERAL` multi-company search; named GPU/API reranker (`bge-reranker-v2-m3` / Voyage / Cohere); `[child-1, child, child+1]` narrative window (full parent for tables only); **Self-Route** `list_sections`/`read_section` fallback | Fixes PostgreSQL `NULL`-concatenation FTS wipeout on table chunks; extracts concall speaker roles/Q&A boundaries Docling cannot infer; matches RIT-RAG (retrieval proposes, agent navigates) & DeepMind Self-Route (escalate borderline chunk hits to full-section long context); stays within 3K–4K filings token budget. | PyMuPDF (AGPL-3.0); hard TOC `WHERE` filtering; expanding 8 full parents (~12K tokens); GraphRAG (underperforms on FinanceBench). |
| **Corporate Actions & Per-Share Math** | Aggregate multiples (`Market Cap / Attributable PAT`, `EV / EBITDA`) primary; `price_adj_multiplier` **strictly on `prices`**; `share_basis_date` on per-share rows; inverse **`1 / split_bonus_factor`** on `shares_outstanding`; `rights` (TERP) & `merger` actions; reported 3M Q4 priority over `FY − 9M` | Eliminates Ind-AS 33 double-adjustment, demerger EPS/BVPS fabrication, 2×–5× intra-quarter Market Cap skew after splits, and M&A/discontinued-ops phantom Q4 spikes. | Applying demerger `price_adj_multiplier` to EPS/DPS/BVPS; `weighted_avg_diluted_shares` for Market Cap; blind `FY − 9M`. |
| **Valuation & Basis Defaults** | **Banks:** `standalone` KPIs + Core Bank P/ABV + Sub SOTP. **NBFCs:** `consolidated`. **Listed-Sub Holdcos (`Grasim`, `M&M`, `L&T`, `Bajaj Finserv`):** hard-routed SOTP (20% default holdco discount) & **hard-blocked consolidated EV/EBITDA** when a consolidated sub is a Bank/NBFC; paired Ind-AS 116 EV/EBITDA; `NOPAT` ex-`Other Income` for ex-cash ROIC; ROIC incl./ex-Goodwill; negative-NOA `ROIIC` guard | Matches Indian institutional equity research standards (Motilal Oswal, Kotak, Ambit, JPM India); prevents lending-debt pollution in industrial EV, book-value Minority Interest understatement, and treasury-yield ROIC inflation. | Universal consolidated default; book Minority Interest in holdco EV; raw `PAT + Interest` NOPAT over ex-cash NOA. |
| **Security & Truth Verification** | Direct `coupled_intake` (no timeout retry); **zero-LLM degraded SQL fallback**; **CaMeL** quarantined typed extractor (`extract_structured_facts`); signed deltas `{{d:n}}` + context-bound `QuotedFigure` (`text_origin` check) + statutory-safe quantity detector + causal-sentence NLI + temporal-leak check + sentence-streaming renderer | Matches DeepMind's CaMeL isolation; avoids SEBI advice-classifier latency/refusal friction in a personal POC; catches direction/causal/period errors that provenance-only verifiers miss; avoids stripping `CARO 3(xi)` / `SEBI Reg 31` / `5G` / `Form 483`. | Input/output SEBI advice guardrails in personal POC; routing degraded outages to Planner; `calc_requests` inside Answer; blind small-LLM placeholder rewrites. |
| **Evals & Local MCP** | **Phase-0 Golden Set** (150–200 verified Q&A + 30 page-labelled queries/ticker) before code; CI fake-LLM chaos suite; offline FinGround (6 + causal) & FinResearchBench Logic-Tree evals; **`stdio` MCP default** (or `127.0.0.1` FastMCP ≥ 1.23 + Origin 403 + bearer auth) | Calibrates all retriever/grader thresholds empirically (Anthropic / Morgan Stanley eval-driven loop); blocks DNS rebinding (CVE-2025-66416). | Evals-last (Step 6); uncalibrated thresholds; unprotected localhost HTTP MCP. |

### Changelog: v2.6 → v2.6.3 (Phase 1.5 Skills, Math & Verifier Hardening)

| Area | Improvement Implemented in v2.6.3 |
|---|---|
| **Filing-Level XBRL `%` Scaling** | Replaced per-scalar `<= 1.0` scaling in `xbrl_parser.py` with filing-level `_infer_pct_scale_mode()` across Reg-33 and Reg-31 SHP, preventing sub-1% metrics (`0.41%` NNPA, `0.85%` pledge) from exploding 100× on `0..100` filings. |
| **Contiguous TTM, 15M FY & Full EV** | Added `_are_four_consecutive_quarters()` TTM guard and `* 12 / period_months` annualization for 15M transitional FYs (`pe_ttm`, EV/EBITDA); completed EV (`+ preference_capital - other_bank_balances - associates_investments`); added paired `ev_to_ebitda_pre_ind_as_116`. |
| **Partitioned 5Q+5Y Fetch & Same-Q YoY** | Partitioned `DomainRepository.get_financials()` via `ROW_NUMBER() OVER (PARTITION BY period_type)` (`limit=5`) so `Q2FY27` reaches `Q2FY26`; upgraded `compute.py` deltas (`{{d:n}}`) to prefer `same_quarter_yoy`, emit secondary `sequential_qoq` (or `sequential_qoq_fallback` warning), and include computed ratios/margins/FCF. |
| **Dual-Layer Skills & `status_tag` Engine** | Added `src/fa_rag/domain/skills.py` (never `src/fa_rag/config/`) loading `archetype_skills.yaml`, `metric_registry.yaml`, `qglp_synthesis_skill.md`, and `planner_research_skill.md`; added deterministic `ComputeFact.status_tag` enums, `PROFESSIONALLY_MANAGED_COMPANIES` (`0%` promoter), and `india_dividend_tax_slab_2020` seam (`003_skills_and_forensics.sql`). |
| **Truth Verifier & Bear-First Schema** | Added `risks_and_bear_case` + `thesis_breaker` before `sentences` in `StructuredAnswer`; hardened `verifier.py` with `check_delta_basis_in_sentence` (YoY vs. QoQ), `check_alias_metric_alignment` (Revenue-vs-PAT alias swap guard), and sentence-scoped `QuotedFigure` whitelisting. |

### Changelog: v2.6.3 → v2.6.4 (Technical & Institutional Finance Audit Remediation)

| Area | Improvement Implemented in v2.6.4 |
|---|---|
| **4-Taxonomy XBRL & Integrated Filings (`xbrl_parser.py`)** | Added C&I `capex_ppe` + `capex_intangibles` → `capex`, `lease_payments`, dimensional Schedule III Ind-AS 116 Lease Liabilities/ROU assets (including real NSE typos), human-readable segment descriptions, modified/qualified audit `AuditEventRecord`s, NBFC Division III (`InterestEarned`, `Borrowings`, `FinanicalAssets` → derived `nii` & `total_borrowings`), Bank `CET1Ratio` + `AdditionalTier1Ratio` → `tier1_crar_pct`, Insurer Shareholders' `ProfitLossBeforeTax`/`ProvisionsForTaxes`, embedded SEBI Integrated Filing Reg-23(9) RPTs (`RelatedPartyTransactionAxis`) with prioritized Reg-33 detection, consolidated NCI-scaled `adjusted_attributable_pat`, explicit `0.0000` `promoter_pct`/`pledged_pct` on 100%-public Reg-31 SHP filings, and fail-closed `reconcile_reg33_bundle`. |
| **Migration `004_audit_remediation.sql` & Ingestion Hygiene** | Added `schema_migrations` checksum tracking under PostgreSQL advisory lock (`74612026`); `idx_chunk_emb_hnsw` (`HNSW` cosine index) & `chunks.is_active` soft-retirement; `corporate_actions.shares_dilation_factor` + updated `pit_adjusted_shares(p_as_of)` across splits/bonuses/rights; curated `config/corporate_actions_overrides.yaml` (NSE SPOS demergers & TERP rights); Bhavcopy `EQ > BE > BZ > ST` dedup + `prices.series` & `turnover_inr_crore`; `broadcast_timestamp` + `compute_effective_pit_date` (post-`15:30 IST` & weekend close-to-close shifting); `DEFAULT_PRECHUNKED_LECTURE_DATE = 2019-10-01`; `fa_rag_ro` read-only role grants; and `india_capital_gains_tax_2024` (July 23, 2024) seam. |
| **Survivorship Seed & Institutional Compute Engines** | Added 7 listed subsidiaries (`peer_only`), 3 former Nifty 50 constituents (`former_nifty50`), SCD-2 `index_membership_history`, `subsidiary_company_id` links, and ITC Hotels `structural_break`. Built Holdco SOTP (`0% / 20% / 30%`), Bank Core `P/ABV`, INR WACC / Cost of Equity / ROIC-vs-WACC spread / Reverse-DCF implied 10Y FCF CAGR, Beneish 8-Variable M-Score, `ccc_days`, `other_income_pct_pbt`, segment tables, `BE`/`BZ`/`ST` alerts, `get_price_risk_and_liquidity_metrics` (20D ADTV, 52W/max drawdown, 1Y vol, Sharpe, Sortino), `materialize_ratios()` (`universe_pct_rank`), and multi-source `screen_nifty50`. Fixed stale historical P/E/P/B/EV guards, 6M→12M Pre-Ind-AS 116 lease annualization, consolidated NCI + 2-point avg capital, and full-year `H1+H2` Schedule XII RPT checks. |
| **`report`/`research` Wiring, Verifier, Resilience & Evals** | Wired `report`/`research` full SQL expansion and institutional enrichments into `workflow.py`; added multi-turn `coupled_intake` context carryover & thread compaction (`summary` at `>= 10` messages); updated Gemini defaults to GA `gemini-2.5-flash` / `gemini-2.5-pro`; added transient 429/5xx retry + Answer LLM graceful SQL-table fallback + `usage_metadata` / `token_cost_usd` / `tool_calls` telemetry; hardened `verifier.py` (`detect_target_price_violation`, unitless financial quantities, exact Indian `period_end` intra-FY leak check, Bear-Case/Thesis-Breaker stripping); and added `src/fa_rag/evals.py` (`uv run fa-rag eval`), 16-case `evals/golden_set.yaml`, and `.github/workflows/ci.yml`. |

---

## 4. Data Layer

### 4.1 Sources (Free POC Tier 1 + Optional Tier 2)

All external endpoints sit behind a unified async provider abstraction in the shared Python domain service layer with explicit timeouts, circuit breakers, and deterministic fallbacks (`NSE Bhavcopy MCP → daily Bhavcopy CSV → last SQL close`).

| Data | Source | Access | Refresh |
|---|---|---|---|
| **Learning content (`concepts`)** | Zerodha Varsity FA (`zerodha.com/varsity/module/fundamental-analysis/`) + local **Lecture Texts / Notes / PDFs** (`data/lectures/`) | Polite HTML crawl (`robots.txt`) + local folder watcher/CLI | Weekly hash check / On file add |
| **Index constituents** | NSE Indices Nifty 50 & Nifty 200 CSVs | Download (`index_membership` SCD-2 history) | Semi-annual rebalance |
| **Financial results (Tier 1)** | NSE/BSE **Reg-33 XBRL** (Consolidated + Standalone, 5Y + 8Q; 4 taxonomies; ~1,300 Nifty-50 XMLs + Nifty 200 peers) | Scripted low-rate download | Each results season |
| **Related Party Transactions (Tier 1)** | NSE/BSE **Reg-23(9) Half-Yearly RPT XBRL** (all 50 tickers) | Scripted download (flat `in-capmkt` schema) | Half-yearly |
| **Shareholding & Pledges (Tier 1)** | NSE/BSE **Reg-31 SHP XBRL** (quarterly) + **SAST Reg-31** encumbrance events | Download | Quarterly / Daily |
| **Annual Report Scalar Totals (Tier 2)** | NSE/BSE **Reg-34 Annual Report XBRL** (20 scalar tags only, non-BFSI) | Post-POC Phase 2 scripted pass | Yearly |
| **Annual Reports & Concalls (PDF)** | Exchange filings / company IR pages (~10 POC tickers spanning all 4 regimes) | PDF download → Concall Parser + Docling (MIT) | Yearly / Quarterly |
| **Prices & Live Quotes** | NSE Bhavcopy MCP / Bhavcopy CSV fallback; NSE CM Market-Live MCP *(note: review ToS before non-personal use)* | Provider-abstracted async client | Daily after close / On demand |
| **Corporate Actions & Events** | NSE/BSE filings (`split`, `bonus`, `dividend`, `demerger` SPOS `price_adj_multiplier`, `buyback`, `rights` TERP, `merger`, SEBI Reg-30 forensic audits, ratings) | Download / MCP | Daily / On event |
| **News** | News Search API (trusted financial domains, 30–90 days) | Live tool call (`untrusted` lane) | On demand |
| **Cross-check only** | `yfinance` (Day-1 bootstrap only) & Screener.in (manual spot checks, no scraping) | Validation only | — |

### 4.2 PostgreSQL 16 Relational Schema (DDL)

```sql
-- =====================================================================
-- 1. ENTITIES, INDEX MEMBERSHIP, TAXONOMY & CONGLOMERATE STRUCTURE
-- =====================================================================
CREATE TABLE companies (
    company_id              TEXT PRIMARY KEY,          -- e.g. 'INFY', 'HDFCBANK'
    name                    TEXT NOT NULL,
    nse_symbol              TEXT UNIQUE NOT NULL,
    bse_code                TEXT,
    isin                    TEXT UNIQUE NOT NULL,
    sector                  TEXT NOT NULL,
    industry                TEXT NOT NULL,
    company_type            TEXT NOT NULL CHECK (company_type IN ('non_financial', 'bank', 'nbfc', 'insurer')),
    taxonomy_type           TEXT NOT NULL CHECK (taxonomy_type IN (
                                'c_and_i_indas', 'nbfc_indas', 'bank_igaap', 'insurer_irdai_indas117'
                            )),
    analysis_archetype      TEXT NOT NULL CHECK (analysis_archetype IN (
                                'core_compounder', 'lease_heavy', 'conglomerate_sotp',
                                'cyclical_commodity', 'psu_utility', 'bank', 'nbfc', 'insurer'
                            )),
    default_basis           TEXT NOT NULL CHECK (default_basis IN ('consolidated', 'standalone')),
                                -- 'standalone' for company_type='bank'; 'consolidated' otherwise
    fiscal_year_end_month   INT NOT NULL DEFAULT 3,    -- 3 for Apr-Mar; 12 for Jan-Dec
    has_listed_subsidiaries BOOLEAN NOT NULL DEFAULT FALSE,
    has_nbfc_subsidiary     BOOLEAN NOT NULL DEFAULT FALSE, -- TRUE hard-blocks consolidated EV/EBITDA
    status                  TEXT NOT NULL DEFAULT 'active_nifty50' CHECK (
                                status IN ('active_nifty50', 'former_nifty50', 'peer_only')
                            )
);

CREATE TABLE index_membership (
    index_name     TEXT NOT NULL,                      -- 'NIFTY50', 'NIFTY200'
    company_id     TEXT NOT NULL REFERENCES companies(company_id),
    effective_from DATE NOT NULL,
    effective_to   DATE,                               -- NULL = currently active
    PRIMARY KEY (index_name, company_id, effective_from)
);

CREATE TABLE company_aliases (
    alias      TEXT NOT NULL,
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    PRIMARY KEY (alias, company_id)
);

-- =====================================================================
-- 2. DOCUMENTS & HIERARCHICAL TOC TREE
-- =====================================================================
CREATE TABLE documents (
    doc_id       TEXT PRIMARY KEY,
    company_id   TEXT REFERENCES companies(company_id), -- NULL for concepts corpus (Varsity + Lectures)
    source_name  TEXT NOT NULL DEFAULT 'exchange',      -- 'zerodha_varsity' | 'custom_lecture' | 'nse' | 'bse' | 'company_ir'
    doc_type     TEXT NOT NULL,                         -- 'xbrl_reg33', 'xbrl_reg23_9', 'xbrl_reg31', 'xbrl_reg34', 'annual_report', 'concall', 'varsity_chapter', 'lecture_text', 'lecture_pdf'
    title        TEXT,                                  -- Chapter title or Lecture title
    period       TEXT,                                  -- 'FY25', 'Q2FY26', etc.
    url          TEXT,
    published_on DATE NOT NULL,
    hash         TEXT NOT NULL
);
CREATE INDEX idx_documents_co_pub ON documents (company_id, published_on);

CREATE TABLE document_sections (
    section_id        TEXT PRIMARY KEY,
    doc_id            TEXT NOT NULL REFERENCES documents(doc_id),
    parent_section_id TEXT REFERENCES document_sections(section_id),
    title             TEXT NOT NULL,
    canonical_tag     TEXT, -- 'mda' | 'boards_report' | 'auditor_caro' | 'related_party' | 'contingent_liabilities' | 'schedule_iii_ageing' | 'msme_dues' | 'segment_note' | 'prepared_remarks' | 'analyst_qa'
    page_start        INT,
    page_end          INT,
    summary           TEXT
);
CREATE INDEX idx_doc_sections_doc_tag ON document_sections (doc_id, canonical_tag);

-- =====================================================================
-- 3. STAGED XBRL, CANONICAL FINANCIALS, SEGMENTS, HOLDINGS & RPTS
-- =====================================================================
CREATE TABLE raw_xbrl_facts (
    fact_id       BIGSERIAL PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id),
    taxonomy_type TEXT NOT NULL,
    tag_name      TEXT NOT NULL,
    context_ref   TEXT NOT NULL,
    period_start  DATE,
    period_end    DATE NOT NULL,
    value_raw     TEXT NOT NULL,
    unit_ref      TEXT,
    raw_scale     TEXT,
    decimals      TEXT
);

CREATE TABLE financials (
    company_id           TEXT NOT NULL REFERENCES companies(company_id),
    period               TEXT NOT NULL,                -- 'FY25', 'Q2FY26'
    period_type          TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly', 'half_yearly')),
    period_end           DATE NOT NULL,
    period_months        INT NOT NULL DEFAULT 12,      -- flags 15M/9M transitional FYs (e.g. Nestle FY24)
    basis                TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    statement            TEXT NOT NULL CHECK (statement IN ('pl', 'bs', 'cf', 'kpi', 'policyholder_pl', 'shareholder_pl')),
    line_item            TEXT NOT NULL,                -- Canonical slug (e.g. revenue_from_ops, attributable_pat, adjusted_attributable_pat, lease_liabilities, rou_assets, lease_payments, minority_interest, associates_investments, preference_capital, raw_basic_eps, raw_diluted_eps, raw_dps, raw_bvps, weighted_avg_diluted_shares, period_end_shares)
    value_inr_crore      NUMERIC NOT NULL,             -- Canonicalized ₹ Crore for monetary items (raw unit for per-share/shares/ratios)
    unit                 TEXT NOT NULL,                -- 'inr_crore' | 'inr_per_share' | 'shares_crore' | 'pct'
    is_discontinued_ops  BOOLEAN NOT NULL DEFAULT FALSE,
    derived_source       TEXT NOT NULL DEFAULT 'reported' CHECK (derived_source IN ('reported', 'derived_fy_minus_9m', 'extracted')),
    share_basis_date     DATE,                         -- Filing period_end of source XBRL (prevents Ind-AS 33 double split/bonus adjustment)
    source_doc_id        TEXT NOT NULL REFERENCES documents(doc_id),
    available_from       DATE NOT NULL,                -- Effective close-to-close PIT date (post-15:30 IST -> next weekday)
    broadcast_timestamp  TIMESTAMPTZ,                  -- Raw exchange broadcast timestamp (IST)
    version              INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, statement, line_item, version)
);
CREATE INDEX idx_financials_pit ON financials (company_id, basis, available_from);

CREATE TABLE segments (
    company_id             TEXT NOT NULL REFERENCES companies(company_id),
    period                 TEXT NOT NULL,
    period_type            TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly')),
    basis                  TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    segment_name           TEXT NOT NULL,
    revenue_inr_crore      NUMERIC,
    ebit_inr_crore         NUMERIC,
    assets_inr_crore       NUMERIC,
    liabilities_inr_crore  NUMERIC,
    source_doc_id          TEXT NOT NULL REFERENCES documents(doc_id),
    available_from         DATE NOT NULL,
    version                INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, segment_name, version)
);

CREATE TABLE entity_holdings (
    parent_company_id      TEXT NOT NULL REFERENCES companies(company_id),
    subsidiary_name        TEXT NOT NULL,
    subsidiary_company_id  TEXT REFERENCES companies(company_id), -- populated if in DB
    listed_nse_symbol      TEXT,                                  -- for live market-value SOTP & Minority Interest
    stake_pct              NUMERIC NOT NULL CHECK (stake_pct > 0 AND stake_pct <= 100),
    is_consolidated        BOOLEAN NOT NULL DEFAULT TRUE,
    is_financial_lender    BOOLEAN NOT NULL DEFAULT FALSE,        -- Bank/NBFC sub flag
    default_holdco_disc_pct NUMERIC NOT NULL DEFAULT 20.0,
    effective_from         DATE NOT NULL,
    effective_to           DATE,
    source_doc_id          TEXT REFERENCES documents(doc_id),
    PRIMARY KEY (parent_company_id, subsidiary_name, effective_from)
);

CREATE TABLE rpt_transactions (
    rpt_id                 BIGSERIAL PRIMARY KEY,
    company_id             TEXT NOT NULL REFERENCES companies(company_id),
    half_year_period       TEXT NOT NULL,              -- 'H1FY26', 'H2FY26' (SEBI Reg 23(9))
    counterparty_name      TEXT NOT NULL,
    relationship_type      TEXT NOT NULL,              -- 'promoter' | 'subsidiary' | 'associate_jv' | 'kmp' | 'other_group'
    tx_category            TEXT NOT NULL,              -- 'loan_given' | 'guarantee_given' | 'royalty' | 'sale_purchase' | 'investment' | 'other'
    value_inr_crore        NUMERIC NOT NULL,
    closing_balance_crore  NUMERIC,
    source_doc_id          TEXT NOT NULL REFERENCES documents(doc_id),
    available_from         DATE NOT NULL
);
CREATE INDEX idx_rpt_co_avail ON rpt_transactions (company_id, available_from);

-- =====================================================================
-- 4. RATIOS, MACRO ANCHORS, CORPORATE ACTIONS, SHARES & PRICES
-- =====================================================================
CREATE TABLE ratios (
    company_id        TEXT NOT NULL REFERENCES companies(company_id),
    period            TEXT NOT NULL,                   -- For TTM, stores anchor quarter e.g. 'Q2FY26' with period_type='TTM'
    period_type       TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly', 'half_yearly', 'TTM')),
    basis             TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    metric            TEXT NOT NULL,                   -- ROE, RNOA, ROIC_incl_gw, ROIC_ex_gw, ROIIC_3y, ROIIC_5y, beneish_m_score, cfo_to_ebitda, cfo_to_pat_5y, ccc_days, pre_116_ebitda, net_debt_ex_leases, etc.
    value             NUMERIC,                         -- NULL when N/M or insufficient data
    status            TEXT NOT NULL DEFAULT 'computed' CHECK (status IN ('computed', 'proxy', 'nm_negative_denom', 'unavailable')),
    universe_pct_rank NUMERIC,                         -- Ambit-style Nifty 200/500 relative percentile (0-100)
    formula_version   TEXT NOT NULL,
    inputs            JSONB NOT NULL,
    available_from    DATE NOT NULL,
    version           INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, metric, version)
);
CREATE INDEX idx_ratios_pit ON ratios (company_id, basis, period_type, available_from);

CREATE TABLE macro_anchors (
    anchor_date          DATE PRIMARY KEY,
    gsec_10y_pct         NUMERIC NOT NULL,
    sovereign_spread_pct NUMERIC NOT NULL,
    india_erp_pct        NUMERIC NOT NULL,
    source               TEXT NOT NULL
);

CREATE TABLE corporate_actions (
    action_id             BIGSERIAL PRIMARY KEY,
    company_id            TEXT NOT NULL REFERENCES companies(company_id),
    ex_date               DATE NOT NULL,
    action_type           TEXT NOT NULL CHECK (action_type IN (
                              'split', 'bonus', 'dividend', 'demerger', 'buyback', 'rights', 'merger'
                          )),
    ratio_num             NUMERIC,                     -- e.g. new shares / bonus ratio numerator
    ratio_den             NUMERIC,                     -- e.g. old shares / denominator
    split_bonus_factor    NUMERIC NOT NULL DEFAULT 1.0 CHECK (split_bonus_factor > 0),
                              -- <= 1.0 for splits/bonuses/rights TERP; APPLIED TO prices, EPS/DPS/BVPS & INVERSELY (1/f) TO shares
    price_adj_multiplier  NUMERIC NOT NULL DEFAULT 1.0 CHECK (price_adj_multiplier > 0),
                              -- NSE SPOS demerger price ratio; APPLIED STRICTLY TO prices ONLY (NEVER EPS/DPS/BVPS/shares)
    shares_dilation_factor NUMERIC NOT NULL DEFAULT 1.0 CHECK (shares_dilation_factor > 0),
                              -- Share-count multiplier across splits/bonuses/rights (1.0 for demergers)
    cash_dividend_inr     NUMERIC,                     -- Strictly excluded from P/E price series (total-return math only)
    source_doc_id         TEXT REFERENCES documents(doc_id)
);
CREATE INDEX idx_corp_actions_co_ex ON corporate_actions (company_id, ex_date);

CREATE TABLE shares_outstanding (
    company_id            TEXT NOT NULL REFERENCES companies(company_id),
    as_of_date            DATE NOT NULL,               -- Quarter-end SHP or corporate-action effective date
    issued_shares_crore   NUMERIC NOT NULL CHECK (issued_shares_crore > 0),
    source_doc_id         TEXT REFERENCES documents(doc_id),
    available_from        DATE NOT NULL,
    version               INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, as_of_date, version)
);

CREATE TABLE prices (
    company_id          TEXT NOT NULL REFERENCES companies(company_id),
    trade_date          DATE NOT NULL,
    series              TEXT NOT NULL DEFAULT 'EQ',    -- Deduplicated EQ > BE > BZ > ST
    open                NUMERIC,
    high                NUMERIC,
    low                 NUMERIC,
    close               NUMERIC NOT NULL,
    volume              BIGINT,
    turnover_inr_crore  NUMERIC,                       -- Used for 20D ADTV liquidity & impact checks
    PRIMARY KEY (company_id, trade_date)
);

-- =====================================================================
-- 5. SHAREHOLDING (FIXED PIT), EVENTS, GRAPH, COVERAGE & TELEMETRY
-- =====================================================================
CREATE TABLE shareholding (
    company_id     TEXT NOT NULL REFERENCES companies(company_id),
    quarter        TEXT NOT NULL,                      -- 'Q2FY26'
    promoter_pct   NUMERIC,
    pledged_pct    NUMERIC,                            -- % of promoter holding encumbered (LODR Reg 31)
    fii_pct        NUMERIC,
    dii_pct        NUMERIC,
    public_pct     NUMERIC,
    source_doc_id       TEXT REFERENCES documents(doc_id),
    available_from      DATE NOT NULL,                 -- Effective close-to-close PIT date (eliminates look-ahead leak)
    broadcast_timestamp TIMESTAMPTZ,
    version             INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, quarter, version)
);
CREATE INDEX idx_shp_pit ON shareholding (company_id, available_from);

CREATE TABLE events (
    event_id   BIGSERIAL PRIMARY KEY,
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    event_date DATE NOT NULL,
    category   TEXT NOT NULL CHECK (category IN (
                   'announcement', 'rating', 'pledge_sast', 'pledge_invocation',
                   'forensic_audit', 'structural_break', 'accounting_regime_break',
                   'corporate_action', 'insider_trading_pit', 'auditor_change', 'regulatory_order'
               )),
    title      TEXT NOT NULL,
    url        TEXT,
    summary    TEXT
);
CREATE INDEX idx_events_co_date ON events (company_id, event_date);

CREATE TABLE peers (
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    peer_id    TEXT NOT NULL REFERENCES companies(company_id),
    reason     TEXT,
    PRIMARY KEY (company_id, peer_id)
);

CREATE TABLE concept_edges (
    source        TEXT NOT NULL,
    relation      TEXT NOT NULL,
    target        TEXT NOT NULL,
    source_doc_id TEXT NOT NULL REFERENCES documents(doc_id), -- Varsity chapter or custom lecture doc_id
    chapter_no    INT,                                        -- Populated for Varsity chapters; NULL for lectures
    PRIMARY KEY (source, relation, target, source_doc_id)
);

CREATE TABLE query_traces (
    trace_id                    TEXT PRIMARY KEY,
    thread_id                   TEXT NOT NULL,
    turn_no                     INT NOT NULL,
    lane                        TEXT NOT NULL,         -- 'clarify'|'degraded_sql'|'learn'|'lookup'|'research'|'report'
    intent                      TEXT,
    data_version                TEXT,
    model_ids                   JSONB,
    prompt_version              TEXT,
    retrieved_chunk_ids         TEXT[],
    tool_calls                  JSONB,
    total_ms                    INT,
    rerank_ms                   INT,
    cache_read_tokens           INT DEFAULT 0,
    cache_write_tokens          INT DEFAULT 0,
    token_cost_usd              NUMERIC,
    per_node_cost_usd           JSONB,
    rerank_top_score            NUMERIC,
    grader_outcome              TEXT,                  -- 'skipped_sql'|'pass_threshold'|'fail_threshold'|'llm_pass'|'llm_retry'|'self_route_lc'|'fallback'
    grader_retries              INT DEFAULT 0,
    verifier_passed             BOOLEAN,
    verifier_regen_count        INT DEFAULT 0,
    verifier_stripped_sentences INT DEFAULT 0,
    causal_nli_flags            INT DEFAULT 0,
    deadline_hit                BOOLEAN DEFAULT FALSE,
    error_code                  TEXT,
    node_timings                JSONB,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE user_profile (
    user_id     TEXT PRIMARY KEY,
    preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    watchlist   TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE saved_reports (
    report_id   TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES user_profile(user_id),
    company_id  TEXT NOT NULL REFERENCES companies(company_id),
    as_of_date  DATE NOT NULL,
    data_version TEXT NOT NULL,
    report_json JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

### 4.3 Dynamic Adjustment & Coverage Views (SQL Semantics)

```sql
-- Cumulative adjustment helper: PostgreSQL has no native PRODUCT(); use EXP(SUM(LN(factor))).
-- 1. adjusted_prices(:as_of):
--    Multiply historical OHLC by EXP(SUM(LN(split_bonus_factor * price_adj_multiplier)))
--    WHERE ex_date > trade_date AND ex_date <= :as_of. (Cash dividends strictly excluded.)
--
-- 2. adjusted_per_share_financials(:as_of):
--    Multiply raw EPS / DPS / BVPS by EXP(SUM(LN(split_bonus_factor))) ONLY
--    WHERE ex_date > COALESCE(share_basis_date, period_end) AND ex_date <= :as_of.
--    (Demerger price_adj_multiplier is NEVER applied to EPS/DPS/BVPS.)
--
-- 3. adjusted_shares_outstanding(:as_of):
--    Take latest shares_outstanding row WHERE available_from <= :as_of, and multiply by
--    EXP(SUM(LN(1.0 / split_bonus_factor))) WHERE ex_date > as_of_date AND ex_date <= :as_of.
--    (Ensures post-quarter-end splits/bonuses never distort dynamic Market Cap or EV.)
--
-- 4. metric_coverage_matrix (materialized/refreshed after ETL):
--    (company_id, metric_group, period) -> 'reported' | 'derived' | 'proxy' | 'unavailable_in_poc'
--    Plus data_coverage view exposing latest_annual, latest_quarter, has_annual_report_pdf,
--    latest_concall_quarter, has_reg23_9_rpt, has_reg34_scalar, data_version, loaded_at.
```

### 4.4 Immutable Chunks & Separated Vector Storage (`pgvector` 0.8+)

```sql
-- Immutable text & metadata table: chunk_id NEVER changes on re-embedding
CREATE TABLE chunks (
    chunk_id       TEXT PRIMARY KEY,
    doc_id         TEXT NOT NULL REFERENCES documents(doc_id),
    collection     TEXT NOT NULL CHECK (collection IN ('concepts', 'filings')), -- 'concepts' unifies Varsity + Custom Lectures
    source_name    TEXT NOT NULL DEFAULT 'exchange',   -- 'zerodha_varsity' | 'custom_lecture' | 'exchange'
    chunk_type     TEXT NOT NULL CHECK (chunk_type IN ('child', 'parent', 'proposition', 'summary', 'table', 'visual')),
    parent_id      TEXT REFERENCES chunks(chunk_id),
    chunk_seq      INT NOT NULL,                       -- Monotonic order within doc_id/parent_id for [child-1, child, child+1]
    company_id     TEXT REFERENCES companies(company_id),
    published_on   DATE NOT NULL,                      -- Denormalized from documents for fast PIT scans
    fiscal_year    TEXT,
    fiscal_quarter TEXT,                               -- NULL for Annual Reports & concepts
    doc_type       TEXT NOT NULL,
    section        TEXT,                               -- Concalls: 'prepared_remarks'|'analyst_qa'; ARs/Lectures: section/topic title
    speaker        TEXT,
    speaker_role   TEXT CHECK (speaker_role IN ('management', 'analyst', 'moderator', 'instructor') OR speaker_role IS NULL),
    chapter_no     INT,
    page_start     INT,
    page_end       INT,                                -- page_start = page_end for 1-page tables/visuals
    locator        TEXT,                               -- Optional lecture citation locator e.g. '00:14:20-00:17:05' or 'lines 120-165'
    breadcrumb     TEXT,
    context        TEXT,                               -- 50-100 token situating context (narrative child chunks only; NO injected numbers)
    text_origin    TEXT NOT NULL CHECK (text_origin IN ('pdf_text', 'docling_table', 'vlm_markdown', 'html', 'plain_text')),
    text           TEXT NOT NULL,                      -- Canonical raw text; ONLY field checked by QuotedFigure span verifier
    kw_tokens      TEXT,                               -- Pre-normalized acronyms/codes (P/E, EV/EBITDA, Q2FY26, CARO)
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,      -- Soft-retired to FALSE when a doc_id is re-ingested
    -- Single weighted STORED tsvector using concat_ws (NULL-safe so table/visual chunks are NEVER wiped out!)
    search_tsv     TSVECTOR GENERATED ALWAYS AS (
                       setweight(to_tsvector('simple',  coalesce(kw_tokens, '')), 'A') ||
                       setweight(to_tsvector('english', concat_ws(' ', breadcrumb, context, text)), 'B')
                   ) STORED
);

CREATE INDEX idx_chunks_filter ON chunks (collection, company_id, published_on);
CREATE INDEX idx_chunks_parent_seq ON chunks (parent_id, chunk_seq);
CREATE INDEX idx_chunks_fts ON chunks USING GIN (search_tsv);

-- Separate versioned embedding store: dropping old model versions NEVER deletes chunk_id references!
CREATE TABLE chunk_embeddings (
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding_model   TEXT NOT NULL,                   -- Pinned snapshot e.g. 'gemini-embedding-2-...'
    embedding_version TEXT NOT NULL,                   -- Asymmetric task_type lock (RETRIEVAL_DOCUMENT + title vs RETRIEVAL_QUERY)
    modality          TEXT NOT NULL DEFAULT 'text' CHECK (modality IN ('text', 'page_image')),
    embedding         VECTOR(1536) NOT NULL,           -- L2 unit-normalized after MRL truncation (|norm - 1| < 1e-4)
    PRIMARY KEY (chunk_id, embedding_model, embedding_version, modality)
);
CREATE INDEX idx_chunk_emb_ver ON chunk_embeddings (embedding_model, embedding_version);
CREATE INDEX idx_chunk_emb_hnsw ON chunk_embeddings USING hnsw (embedding vector_cosine_ops);
-- Applied via checksum-verified `schema_migrations` under PostgreSQL advisory lock (`004_audit_remediation.sql`).
-- SET LOCAL hnsw.iterative_scan = relaxed_order; SET LOCAL hnsw.max_scan_tuples = 20000;
```

### 4.5 Data Quality, Accounting & Institutional Valuation Rules

1. **4-Taxonomy XBRL Staging & Fail-Closed Reconciliation (`FinMR` checks):**
   - Stage every raw tag in `raw_xbrl_facts`. Infer percentage scaling (`0..1` vs. `0..100`) at the **filing level** (`_infer_pct_scale_mode`) rather than per scalar `<= 1.0`, preventing sub-1% metrics (`0.41%` NNPA, `0.85%` pledge) from inflating 100×. `reconcile_reg33_bundle` is **fail-closed** (quarantines empty extracts or any P&L period with zero executed identity checks) before bumping `data_version`:
     - `c_and_i_indas` & `nbfc_indas`: verify `Revenue + Other Income - Total Expenses + Share of Associates/JVs + Exceptional Items ≈ PBT` (within `±max(2 × unit_quantum, 0.05%)`), plus `Assets ≈ Liabilities + Equity` and `OCF + ICF + FCF ≈ ΔCash` **only on half-yearly/annual filings where BS & CF exist**.
     - `bank_igaap` (HDFC Bank, ICICI Bank, SBI, Kotak, Axis, IndusInd): map Banking Regulation Act Form A/B tags (`Interest Earned - Interest Expended = NII`; `NII + Other Income - Opex = PPOP`; `PPOP - Provisions & Contingencies - Tax = Net Profit`; Advances, Deposits, GNPA/NNPA, CRAR).
     - `insurer_irdai_indas117` (HDFC Life, SBI Life): map Policyholders' Technical Account + Shareholders' P&L Account and log an `accounting_regime_break` event on **2026-04-01** for the IRDAI Ind-AS 117 transition (keeping parallel-reporting basis explicit).
2. **Reported 3M Q4 Priority & Half-Yearly BS/CF Discipline:** Always ingest the explicit 3-month Q4 context (`period_days BETWEEN 85 AND 95`) reported under SEBI Reg 33(3)(e). Fall back to `FY − 9M` (`derived_source = 'derived_fy_minus_9m'`) *only* when the 3M context is missing, `period_months == 12`, and no Q4 M&A/discontinued-ops restatement occurred. Because Reg-33 BS/CF are half-yearly, TTM ROE/ROCE average available half-year balance sheets and CCC is reported for H1/FY only (never interpolated).
3. **Operating vs. Financing Reformulation (`RNOA / ROIC / ROIIC`):**
   - Separate Net Operating Assets (`NOA`, retaining 2% of revenue as operating cash) from Net Financial Assets (`NFA`).
   - Compute `NOPAT = Operating EBIT × (1 − Effective Operating Tax Rate)` **strictly excluding `Other Income`** so treasury yields/Ind-AS 109 fair-value gains never inflate ex-cash ROIC (disclosing Schedule III `Other Income` caveat in `ratios.inputs`).
   - Report both **`ROIC_incl_gw`** (capital-allocation/M&A discipline) and **`ROIC_ex_gw`** (organic unit economics for Damodaran reinvestment feasibility).
   - Guard `ROIIC_3y/5y` against zero/negative cumulative reinvestment (`status = 'nm_negative_denom'`, rendered as *"Self-funding / Negative Working Capital"*).
4. **Ind-AS 116 Paired EV/EBITDA & Institutional Multiples:**
   - Flag `ind_as_116_material = TRUE` whenever `lease_liabilities / total_debt > 20%`. Enforce strict pairing: **`EV_incl_leases / Reported_EBITDA`** alongside **`EV_ex_leases / Pre_Ind_AS_116_Cash_EBITDA`**.
   - Compute EV including `+ preference_capital - other_bank_balances - associates_investments` (and market-value MI for listed subs). Enforce **contiguous 4-quarter TTM** (`_are_four_consecutive_quarters`) and **15-month transitional FY annualization** (`* 12 / period_months`) before dividing Market Cap by PAT or EBITDA.
   - Compute P/E on both Reported Attributable PAT and **`adjusted_attributable_pat`** (ex-Exceptional Items, tax-effected). Compute Sector Aggregate P/E as `Sum(Full Market Cap) / Sum(Aligned Attributable PAT)` emitting `N/M` if aggregate PAT ≤ 0, aligned via TTM across March/December fiscal calendars.
5. **Holdco / Bank / NBFC Basis & Valuation Defaults:**
   - **Listed-Sub Holdcos (`has_listed_subsidiaries = TRUE`, e.g., Grasim, M&M, L&T, Bajaj Finserv):** Hard-route to **SOTP** (`Standalone Core + Σ(Stake % × Listed Sub Live Market Cap × (1 − Holdco Discount))`, default `20%` discount with `0%/20%/30%` sensitivity). **Hard-block consolidated EV/EBITDA** whenever `has_nbfc_subsidiary = TRUE` (industrial + lending debt cannot be summed). For pure industrial holdcos showing consolidated EV/EBITDA alongside SOTP, substitute **live Market Value of Listed Minority Interest** for book Minority Interest, and deduct investments in unconsolidated Associates/JVs (adding Preference Capital).
   - **Banks (`company_type = 'bank'`):** Default `basis = 'standalone'` for all operational & asset-quality KPIs (NIM, CASA, Cost-to-Income, Slippage, GNPA/NNPA, PCR, CRAR). Value via **Core Bank Implied P/ABV** (`(Parent Market Cap − Post-Discount Sub Value) / (Standalone Net Worth − Net NPA)`) + Subsidiary SOTP; if sub values are unavailable, display both Consolidated P/B and unadjusted Standalone P/ABV with an explicit numerator caveat.
   - **NBFCs (`company_type = 'nbfc'`):** Default `basis = 'consolidated'` (retaining housing-finance lending arms like Bajaj Housing Finance in AUM/ROE/P/B), routing pure financial holdcos (`Bajaj Finserv`, `Jio Financial`) to `conglomerate_sotp`.
6. **Ambit-Style Relative Forensics & Statutory Governance:**
   - Score non-financial forensic checks (8-variable Beneish M-Score flagged `> -1.78` with Schedule III SGAI proxy note, CFO/EBITDA, 5Y CFO/PAT, Other Income % PBT, CCC trend, Reg-23(9) Financial RPT Tunneling & MNC Royalties, plus Tier-2/PDF CWIP/Gross Block, Contingent Liab/NW, Cash Yield, Auditor Fees) as **Nifty 200/500 relative percentiles** (excluding BFSI).
   - Track quarterly aggregate promoter encumbrance from **LODR Reg 31 SHP** (`0% | 0–10% | 10–25% | 25–50% | >50%` of promoter holding + `% of Market Cap` + 3Y delta + deteriorating-CFO cascade flag) separately from intra-quarter creation/release/invocation alerts via **SAST Reg 31(1)/(2)**. Tag `0%` promoter holding on professionally managed companies (`LT`, `ITC`, `HDFCBANK`, `ICICIBANK`, `AXISBANK`, `LTIM`) as `professionally_managed_zero_promoter`, and surface `methodology_seams.yaml` regulatory breaks (including April 1, 2020 DDT abolition via `india_dividend_tax_slab_2020` and July 23, 2024 STCG/LTCG rate hike via `india_capital_gains_tax_2024`).
7. **Look-Ahead Safety Across All Tables (Close-to-Close IST Cutoff):** Every ingestion timestamp strictly after `15:30 IST` (or on Saturday/Sunday) advances `effective_pit_date` to the next Mon–Fri weekday (`compute_effective_pit_date`). Every SQL/RAG read enforces `available_from <= :as_of` (`financials`, `ratios`, `segments`, `rpt_transactions`, `shares_outstanding`, `shareholding`), `published_on <= :as_of AND is_active = TRUE` (`documents`, `chunks`), `event_date <= :as_of` (`events`), and `effective_from <= :as_of AND (effective_to IS NULL OR effective_to >= :as_of)` (`index_membership`, `entity_holdings`).

---

## 5. Ingestion Pipelines

| Pipeline | Steps | Schedule |
|---|---|---|
| **Varsity FA (`concepts`)** | Polite crawl (`zerodha.com/varsity/module/fundamental-analysis/`) → clean HTML → H2/H3 hierarchy, tables to Markdown → parents (800–1,500 tok) & children (200–400 tok, monotonic `chunk_seq`) → breadcrumb + situating `context` (no numbers) + propositions + chapter summaries → `collection='concepts'`, `source_name='zerodha_varsity'`, `text_origin='html'` → embed into `chunk_embeddings` (Gemini Embedding 2, 1536 dims) → update `concepts_corpus_hash` | Weekly, changed chapters only |
| **Custom Lectures (`concepts`)** | Ingest local `data/lectures/*.{txt,md,pdf}`: (a) **PDFs** via Docling (MIT); (b) **Structured `.txt`/`.md`** split on `#`/`##`/slide markers; (c) **Raw transcripts/unstructured `.txt`** run a **Gemini Flash Topic-Segmentation Pass** (preserving exact raw text + optional `[HH:MM:SS]`/`line_start-line_end` `locator`) to create coherent **Parent Topics** (800–1,200 tok + synthetic `document_sections` TOC entry) → **Child Chunks** (200–350 tok on sentence boundaries, monotonic `chunk_seq`) → **Propositions** for formulas/rules-of-thumb + situating `context` (lecture title + topic summary, no injected numbers) → `collection='concepts'`, `source_name='custom_lecture'`, `text_origin='plain_text'|'pdf_text'` → embed into `chunk_embeddings` → update `concepts_corpus_hash` & `concept_edges` | On file add / hash change |
| **Tier-1 Flat XBRL (All 50 + Nifty 200 Peers)** | Download Reg-33 (Consol+Standalone), Reg-23(9) RPT, Reg-31 SHP XMLs → stage `raw_xbrl_facts` → run 4-taxonomy mappers (canonical `value_inr_crore`, `share_basis_date`, explicit 3M Q4) → tolerance-banded reconciliation audit (quarantine on failure) → load `financials`, `segments`, `rpt_transactions`, `shareholding`, `shares_outstanding` → run ratio + Ambit-percentile + same-basis TTM engine → refresh `metric_coverage_matrix` & `data_version` | Results season / Half-yearly / Quarterly |
| **Tier-2 Scalar Reg-34 AR XBRL (Post-POC)** | Extract 20 top-level scalar `in-indas` tags (`gross_ppe`, `cwip_total`, `contingent_liab_total`, `auditor_fees`, `bank_deposit_interest`) for non-BFSI companies (no dimensional hypercube parsing) → load into `financials` → refresh `metric_coverage_matrix` | Yearly (Phase 2) |
| **Filings & Concalls PDF (~10 POC Tickers)** | **Concalls:** run **Dialogue State-Machine Pre-Parser** first (extract Page-1 *"Management Participants"* roster to classify `management`/`analyst`/`moderator` and detect Q&A transition boundary). **All PDFs:** parse via **Docling (MIT, TableFormer + HybridChunker)** (keep tables whole or split repeating headers) → populate `document_sections` TOC tree → store immutable `chunks` (`chunk_seq`, `published_on`, `text_origin='pdf_text'|'docling_table'|'vlm_markdown'`, `concat_ws` `search_tsv`) → for complex 1-page charts/tables, embed `page_image` natively with **Gemini Embedding 2** alongside text → section-scoped Contextual Retrieval on narrative child chunks ONLY (no injected numbers; gated on Phase-2 Recall@10 benchmark) → embed into `chunk_embeddings` | Yearly / Quarterly |
| **Prices, Actions & Events** | NSE Bhavcopy MCP / CSV fallback → raw OHLCV into `prices`; corporate actions (`split`, `bonus`, `dividend`, `demerger` SPOS `price_adj_multiplier`, `buyback`, `rights` TERP, `merger`), SEBI Reg-30 forensic audits, SAST Reg-31 pledge events, `structural_break` & `accounting_regime_break` markers → `corporate_actions` & `events` | Daily after close |
| **Graph & Holdings** | Populate `index_membership`, `peers` (Nifty 200 sector/industry), `entity_holdings` (listed/unlisted stakes & NBFC flags), and reviewed `concept_edges` | On change / Rebalance |

---

## 6. Agent Layer (Async LangGraph 1.2 + Google Gemini)

All LangGraph 1.2 nodes and PostgreSQL queries run strictly as `async def` with `AsyncPostgresSaver` and an explicit `recursion_limit` on `ainvoke`/`astream`. Every Gemini call uses the official `google-genai` SDK with pinned snapshots, `temperature=0` on control paths, and explicit `types.ThinkingConfig`.

### 6.1 Coupled Intake & 6-Lane Precedence Router

- **Turn Start Scratchpad Reset:** Resets `turn_evidence`, `escalated_from_fast_path = False`, `intake_degraded = False`. **Crucial fix:** `clarify_count` is reset to `0` **only when `pending_clarification is None`** (preserving counts across free-text clarify replies via `Command(resume=...)`).
- **`coupled_intake` (async):** Gemini Flash (`temperature=0`, `thinking_budget=0`, `TimeoutPolicy` with NO `NodeTimeoutError` retry). `RetryPolicy(max_attempts=2, retry_on=(HTTPStatusError_429_5xx, ValidationError))` — **explicitly excludes `NodeTimeoutError`** so a timeout immediately triggers the deterministic `error_handler` (pure-Python regex over `company_aliases` + glossary setting `intake_degraded = True`) instead of stalling. Generates `standalone_query` first (causal slot ordering). Buy/valuation questions resolve naturally to `report`/`lookup`/`research` rather than getting blocked by an advice classifier.
- **`resolve_and_merge` (async Python + SQL, ~20–40 ms):** Pins `as_of_date` on thread start; resolves entities against `companies` + `company_aliases` + `entity_identifier_crosswalk` + `index_membership` (recording `out_of_scope_companies` for non-loaded tickers); applies `companies.default_basis` (`standalone` for banks, `consolidated` otherwise) unless user specified a basis; resolves fiscal periods against `data_coverage` and `metric_coverage_matrix`; checks `data_version` staleness (never auto-mutating mid-thread without user confirmation).

**6-Lane Routing Precedence (`route_after_intake`, evaluated top-to-bottom):**

| Priority | Lane | Trigger Condition | Downstream Flow |
|---|---|---|---|
| **1** | `clarify` | (a) `out_of_scope_companies` non-empty & `company_ids == []`; (b) Ambiguity / missing company / report confirmation with `clarify_count < 2` | (a) Zero-LLM scope notice; (b) Idempotent LangGraph `interrupt()` with structured UI buttons (side effects strictly *after* `interrupt()`; at `clarify_count == 2`, picks best match & states assumption). |
| **2** | `degraded_sql` | `intake_degraded == True` | **Inverted from v2.5:** Never routes to Planner on LLM outage. If regex resolved company + whitelisted metric, runs direct SQL + **zero-LLM code-rendered table**; otherwise emits structured clarify buttons. |
| **3** | `learn` | `intent == "concept"` & `company_ids == []` | Varsity hash-cache → `concept_rag` → score-gated grader → `Answer` (1-way escalation to `research` on miss). |
| **4** | `lookup` | (a) `intent == "metric"` & 1 company & whitelisted metrics; (b) `intent == "compare"` & sector template applies; (c) `intent == "screen"` & whitelisted SQL filters; (d) `intent == "summarize_thread"` & `findings` non-empty | Direct SQL / dynamic views / live quote (`needs_live_price=True`) → `Compute Stage` → `Answer` (1-way escalation to `research` on empty/sector mismatch). |
| **5** | `report` | `intent == "report"` & `len(company_ids) == 1` | Deterministic QGLP + coverage-gated Report DAG using **Gemini Explicit Context Caching (`client.caches.create`)**. |
| **6** | `research` | Open Q&A, `filings_or_news`, `multi_part`, unmapped metrics, or 1-way fast-path escalation | Deadline-budgeted Gemini Planner (frozen KV-cache prefix, reserves ~3.5 s for synthesis, 12-call cap, `recursion_limit`, `ResultEnvelopes` + **CaMeL** `extract_structured_facts` + **Self-Route** `read_section`) → `Compute Stage` → `Answer`. |

### 6.2 Core Agent Nodes & Gemini Configuration

| Node | Responsibility | Implementation & Gemini Config |
|---|---|---|
| `coupled_intake` | Follow-up resolution (`standalone_query` first, full multi-turn company/metric/period/basis/summary carryover) + structured slot extraction | `gemini-2.5-flash` (`temp=0`, `thinking_budget=0`, 1 retry on 429/5xx/ValidationError ONLY, instant regex fallback on timeout) |
| `resolve_and_merge` | Deterministic resolution, `as_of_date` pin, bank=`standalone` default, `metric_coverage_matrix` check, clarification carryover | Async Python + SQL (shared domain service) |
| `clarify` | Out-of-scope ticker notice & structured UI clarification (`max_clarify=2`); idempotent `interrupt()` | Async LangGraph `interrupt()` + `Command(resume=...)` |
| `planner` | Multi-hop orchestration with frozen prefix (`[Static System + Tools]` + frozen initial `AnalysisState` + append-only tool turns) | `gemini-2.5-pro` / `gemini-2.5-flash` (`thinking_level="low"\|"medium"`, poka-yoke tools, `ResultEnvelopes` + CaMeL extractor) |
| `retrieval_rerank` | Hybrid vector + `concat_ws` FTS + TOC soft RRF boost + `LATERAL` multi-company + GPU/API cross-encoder + `[child-1..child+1]` trim (tables full-parent) | Async SQL + Reranker API/GPU (`bge-reranker-v2-m3` / Voyage / Cohere) |
| `grader` | Score-gated (`pass` / `borderline` / `fail`); retries relax filters → **Self-Route `read_section` long-context escalation** → honest S0 fallback | Thresholds + `gemini-2.5-flash` (`temp=0`, `thinking_budget=0` on borderline only) |
| `compute_stage` | Hydrates `FindingSpec`s, enforces quant+qual **S0 gate**, computes dynamic shares/multiples, **signed deltas `{{d:n}}`** (Same-Quarter YoY primary + sequential QoQ + computed ratios), Holdco SOTP (`0%/20%/30%`) / Bank Core P/ABV / INR WACC & Reverse-DCF / Beneish M-Score / CCC / Risk & 20D ADTV / paired Ind-AS 116 EV, deterministic `status_tag`s (`skills.py`), code-rendered tables, and aliases (`{{f:n}}`, `{{c:n}}`, `{{d:n}}`) | Async Python + SQL views (driven by `src/fa_rag/domain/skills.py`, `config/metric_registry.yaml` & `config/archetype_skills.yaml`) |
| `answer` | **Strictly tool-less, 1-pass synthesis** (no `calc_requests`; 1 dedicated repair pass reserved for Verifier); loads `config/skills/qglp_synthesis_skill.md` + active `archetype_skills.yaml` slice on `research` / `report` / `compare`; graceful SQL-table fallback on persistent API outage/timeout | `gemini-2.5-pro` (`thinking_level="low"\|"medium"` prior to `response_schema`, Bear-Case-Before-Verdict schema, U-shaped `<untrusted_source>` placement, `include_raw=True` token telemetry) |
| `verifier_and_renderer` | Multi-layer truth + provenance verification (`detect_target_price_violation`, unitless financial quantities, exact Indian `period_end` temporal leak check, Bear-Case stripping) + **sentence-streaming renderer** | Async Python + DB metadata check + fast NLI model on causal sentences only |
| `state_update_trace` | Merges `FindingSpec`s, persists `basis`, compacts `messages` (`>= 10`) into `summary`, writes `query_traces` (incl. `tool_calls`, `token_cost_usd`, `per_node_cost_usd`, `cache_read_tokens`, `deadline_hit`, `error_code`) | Async Python + SQL + background task |

### 6.3 Truth-Oriented Verifier & Sentence-Streaming Pipeline

1. **DB Provenance & Alias-Swap Cross-Check:** Every `{{f:n}}`, `{{c:n}}`, and `{{d:n}}` alias resolves to `Compute Stage` output, independently verifies against PostgreSQL metadata (`company_ids`, `basis`, `available_from <= as_of_date`), and passes `check_alias_metric_alignment` (catching Revenue-vs-PAT alias swaps in local prose).
2. **Directional Sign & YoY/QoQ Basis Verification (`{{d:n}}`):** Every comparison uses a signed delta object `{from_key, to_key, abs_delta, pct_delta, direction: 'up'|'down'|'flat', comparison_basis}`. The verifier checks directional verbs (*rose, expanded, grew, improved* vs *fell, contracted, declined, deteriorated*) against `direction`, and `check_delta_basis_in_sentence` ensures `sequential_qoq` / `sequential_qoq_fallback` deltas are never mislabeled as YoY.
3. **Context-Bound, Sentence-Scoped `QuotedFigure` Verification:** Checks (a) verbatim span match against `chunks.text` (never `chunks.context`), normalizing whitespace, Indian commas (`1,23,456`), `(123)` negatives, and **unit abbreviations only** (`Cr.`↔`Crores`, **never** numeric rescaling); (b) sentence-scoped whitelisting (`_scoped_quote_texts_for_sentence`) so verified textbook/filing quotes only permit matching bare text in sentences referencing that quote's entity/metric/source; and (c) native `chunks.text_origin` badge (`Quoted Filing` vs `VLM-Transcribed`).
4. **Statutory-Safe Financial Quantity Detector, Target-Price Block & Bear-First Rendering:** Replaces v2.5's brittle global digit ban with a targeted detector flagging numbers paired with currency symbols (`₹`, `$`, `INR`, `Rs.`), units (`Cr`, `Lakh`, `Mn`, `Bn`, `%`, `bps`, `x`, `days`, `rupees`, `per share`, `points`), financial-context unitless numbers (`P/E of 28`, `solvency ratio of 1.9`, `M-Score of -2.4`), or standalone decimals/comma-numbers across `sentences`, `risks_and_bear_case`, and `thesis_breaker`, while permitting statutory/domain identifiers (`CARO 3(ii)(b)`, `ADT-4`, `SEBI Reg 30/31`, `Reg 23(9)`, `Schedule XII`, `Tier-1`, `CET1`, `5-Source`, `5G`, `2W/4W`, `Form 483`, `Phase 2/3`, `AA+`, `Big 4`, `COVID-19`). `detect_target_price_violation` enforces Spec v2.6's prohibition on single point-estimate Target Prices on live company turns. Qualitative thresholds are expressed via deterministic `status_tag` enums.
5. **Targeted Inline Causal NLI & Exact Intra-FY Temporal-Leak Guard:** Sentences containing causal connectors (*because, due to, driven by, owing to*) undergo a fast NLI entailment check against cited `turn_evidence` chunks. Historical `:as_of` turns scan `sentences`, `risks_and_bear_case`, and `thesis_breaker` against exact Indian fiscal `period_end` dates (catching intra-FY leaks like `Q1FY26`/`H1FY26`/`FY26` on `as_of=2025-04-05`) and strip leaked Bear-Case/Thesis-Breaker items from `final_response`.
6. **Sentence-Streaming & Bounded Repair:** Any failed sentence triggers the single dedicated Verifier repair pass (passing exact failing spans + table labels); if still failing, offending sentences are stripped and replaced by the verified code-rendered table (`verifier_strip_rate` logged). Verified sentences flush to the React UI immediately.

### 6.4 Deterministic "Analyze Company X" Report DAG (QGLP + Explicit Cache)

Standard reports execute as a fixed, coverage-gated LangGraph fan-out/fan-in subgraph anchored in **Varsity FA + Motilal Oswal QGLP**:

1. **Coverage-Gated Parallel Fan-Out:** Reads `companies` (`taxonomy_type`, `analysis_archetype`, `default_basis`, `has_listed_subsidiaries`, `has_nbfc_subsidiary`), `metric_coverage_matrix`, and versioned `archetype_skills/*.yaml`. Concurrently fetches adjusted prices, 5Y annual + 8Q + TTM financials/ratios (using bank=`standalone` default), Nifty-200 peers, `segments`, `entity_holdings`, `rpt_transactions` (Reg-23(9)), `shareholding` (LODR Reg-31), 90-day `events` (incl. SAST Reg-31, Reg-30 forensic audits, `structural_break`, `accounting_regime_break`), Varsity concepts, and live news. On the ~10 PDF tickers (`has_annual_report_pdf` / `latest_concall_quarter`), runs targeted TOC-boosted RAG + `read_section` for Business/Moat, CARO 2020 clauses, Schedule III ageing/MSME/contingent notes, and concall `analyst_qa` vs `prepared_remarks` pushback. On non-PDF tickers, **enforces qualitative S0 gating** (cleanly annotating unavailable note-level modules instead of guessing from pretraining memory).
2. **Deterministic Compute & Shared Canonical Fact Sheet:** Builds one canonical fact sheet (dynamic multiples, signed deltas, Operating vs. Financing reformulation [`RNOA`, `ROIC_incl_gw`, `ROIC_ex_gw`, `ROIIC_3y/5y` with negative-NOA guard, 5Y Cash-Flow Capital Allocation Waterfall], earnings quality, paired Ind-AS 116 metrics, Ambit-style Nifty-200 relative forensic percentiles, structural-break/period-month annotations, chart JSON, and **sector-dispatched valuation models** across all 8 archetypes: Core Compounder / Lease-Heavy Reverse DCF with **Indian Nifty-500 base rates** & transparent INR WACC from `macro_anchors`; Conglomerate SOTP with 20% default holdco discount; Cyclical 5Y–7Y Mid-Cycle EBITDA + P/B vs through-cycle ROE; PSU/Utility Regulated ROE + Div Yield vs 10Y G-Sec; **Bank Core Standalone P/ABV + Sub SOTP**; NBFC Consolidated Excess-Return ROE; Insurer P/B + EV/VNB template with Ind-AS 117 break note).
3. **Gemini Explicit Context Cache Creation (`client.caches.create`):** Creates one Explicit Cache object (`ttl="300s"`) containing `[Static System Instructions + Shared Canonical Fact Sheet + Common Output Rules]` (**keeping `system_instruction` inside `CreateCachedContentConfig`**). Fans out all report sections in parallel under a rate-limit semaphore referencing `cached_content=cache.name`, guaranteeing 100% cache hits across all concurrent calls with zero cold-start penalty. Deletes cache in a `finally` block. Timed-out sections fall back to their verified code-rendered SQL tables.
4. **Consistency Check, Bull-vs-Bear Executive Summary & Verification:** Deterministically cross-checks section stances against signed fact-sheet deltas, synthesizes the **QGLP + Bull-vs-Bear Executive Summary** last from completed `SectionOutput` structs, runs `verifier_and_renderer`, and saves to `saved_reports`.

### 6.5 Tool Catalogue & Local MCP Security

All tools wrap the shared async Python domain service using a read-only PostgreSQL role, parameterized SQL, and poka-yoke error hints (e.g., *"Consolidated EV/EBITDA is disabled for L&T because it consolidates L&T Finance (`has_nbfc_subsidiary=TRUE`); use `get_segments_and_holdings` for SOTP instead"*).

| Tool | Inputs | Returns |
|---|---|---|
| `concept_rag` | `query`, `source_filter` (`'all'\|'varsity'\|'lectures'`), `chapter_or_doc_filter` | Unified Varsity + Custom Lecture passages (`collection='concepts'`) with source/chapter/lecture-locator citations into `turn_evidence` + `ResultEnvelope` (cached on `concepts_corpus_hash`) |
| `filings_rag` | `query` (or `queries: list[str]`, max 3), `company_ids: list[str]`, optional `section_tags` (TOC RRF boost), `fiscal_years/quarters`, `doc_type`, `section` (`prepared_remarks`/`analyst_qa`) | Per-company `LATERAL` top-k chunks (`published_on <= :as_of`, `[child-1..child+1]` narrative / full-parent tables) into `turn_evidence` + `ResultEnvelope` |
| `list_sections` | `company_id`, `doc_type`, `fiscal_year`, `as_of` | Lightweight `document_sections` TOC tree (`section_id`, `title`, `canonical_tag`, `page_start/end`, `summary`) |
| `read_section` | `section_id`, `as_of` | Full section text/tables (**Self-Route** long-context escalation, 5k–25k tokens) into `turn_evidence` + `ResultEnvelope` |
| `extract_structured_facts` | `evidence_ids`, `schema_name` (whitelisted enum/ID Pydantic schema) | **CaMeL Quarantined Gemini Flash** output returning constrained entity IDs, segment names, periods, or boolean flags safely back to `Planner` |
| `get_financials` / `get_ratios` | `company_ids`, `items/metrics`, `periods` (incl. `TTM`), `basis`, `as_of` | Point-in-time canonical ₹ Cr values, dynamic adjusted per-share figures, Ambit percentiles, `derived_source`, `coverage_status`, `source_doc_id` |
| `get_segments_and_holdings` | `company_id`, `periods`, `as_of` | Segment revenue/EBIT/assets + `entity_holdings` stakes, live listed sub market caps, holdco discount defaults |
| `get_rpt` | `company_id`, `periods`, `tx_categories`, `as_of` | Structured SEBI Reg-23(9) RPT loans, guarantees, royalties, group sales |
| `screen` / `get_peers` | Whitelisted filters / `company_id`, `period`, `as_of` | Point-in-time Nifty 50 / Nifty 200 matches (using `index_membership`) & dynamic multiples |
| `get_prices` / `get_events` / `data_coverage` | `company_ids`, ranges, `live_flag`, `as_of` | Adjusted OHLCV (`price_adj_multiplier` applied) / live quote; `events` (`event_date <= :as_of`); `metric_coverage_matrix` |
| `search_news` | `company_name`, `topic`, `days` | Trusted-domain news into `turn_evidence` (strictly tagged `[Unaudited External News]`) |
| `calculator` / `chart_data` | Whitelisted ops (`CAGR`, `DuPont`, `reverse_dcf`, `bank_core_pabv`, `sotp`, `delta`), SQL keys | Computed values + working / UI Chart JSON with `structural_break`, `accounting_regime_break` & `period_months` markers |

**Local MCP Security:** Default to **`stdio` transport** for local IDE/desktop clients (immune to DNS rebinding). If Streamable HTTP on `127.0.0.1` is enabled, pin **FastMCP ≥ 1.23** (CVE-2025-66416 fix), enforce strict `Origin`/`Host` validation (HTTP 403/421), require bearer-token authentication, and bind to the read-only PostgreSQL role.

---

## 7. Retrieval Strategy

1. **Learning Concepts (`Learn` — Varsity FA + Custom Lectures):** Cache lookup `(normalized_query, concepts_corpus_hash, source_filter, explanation_depth)` → glossary expansion → `collection = 'concepts'` (optional `source_name` filter) version-guarded vector top 20 (`chunk_embeddings`) + weighted `search_tsv` FTS top 20 → RRF → deduplicate by `COALESCE(parent_id, chunk_id)` scoring best child in cross-encoder → neighbor window `[child-1, child, child+1]` (~450–600 tokens; full parent for tables/worked examples) → top 5 into `turn_evidence` (U-shaped placement). When Varsity and a custom lecture both match, `Answer` cites each explicitly (`Varsity Ch. X` vs `Lecture: <Title>, <locator>`) and tags any real-company numbers inside lecture examples as `[Historical Teaching Example]`.
2. **Company Filings (`Research` / `Report`):**
   - **Mandatory pre-filters:** `company_id = ANY(:cids)`, `published_on <= :as_of`, `embedding_model = :m AND embedding_version = :v` (via `CROSS JOIN LATERAL` per company for multi-company comparisons).
   - **Soft TOC RRF Boost (RIT-RAG aligned):** Matching `document_sections.canonical_tag` / `summary` boosts candidate RRF score rather than hard-excluding chunks outside a guessed section.
   - **Hybrid Search + Rerank:** Pass-1 Indian financial synonym expansion + `search_tsv` (`concat_ws`, weighted `kw_tokens` + English text) + asymmetric `gemini-embedding-2` cosine search (plus `page_image` hits for visual charts) → RRF → deduplicate by `COALESCE(parent_id, chunk_id)` scoring best child in GPU/API cross-encoder → **return `[child-1, child, child+1]` via `chunk_seq` (~450–600 tokens each, top 5–6 = ~3K tokens) for narrative hits, and full parent ONLY for table chunks** (eliminating v2.5's 12K-token bloat contradiction).
   - **Score-Gated Grading + Self-Route Escalation:** High cross-encoder scores skip LLM grading; borderline scores invoke Gemini Flash (`thinking_budget=0`). Retry ladder: (1) relax year/quarter/doc_type filters; (2) **Self-Route long-context escalation** via `list_sections` → `read_section` for targeted MD&A/CARO/Note sections (5k–25k tokens); (3) honest **S0 abstention**.
3. **Context Assembly Budget:** Code-rendered SQL/calculator tables (~1.5K tokens) → U-shaped `<untrusted_source>` filing blocks (~3K–4K tokens; up to 25K on Self-Route) → Varsity concepts (~1K tokens) → `[Unaudited External News]` (~0.5K tokens).

---

## 8. Memory Design

```python
class RawIntakeResult(BaseModel):
    standalone_query: str                      # Generated first (causal ordering)
    intent: Literal["concept", "metric", "screen", "compare", "report", "filings_or_news", "multi_part", "summarize_thread"]
    company_action: Literal["keep_active", "switch_active", "add_comparison", "none"]
    raw_company_mentions: list[str]
    raw_period_phrases: list[str]
    raw_metrics: list[str]
    basis: Literal["consolidated", "standalone", "unspecified"]
    needs_live_price: bool
    llm_ambiguity_note: str | None = None

class ResolvedTurn(BaseModel):
    standalone_query: str
    intent: str
    company_ids: list[str]
    resolved_periods: list[str]
    basis_by_company: dict[str, Literal["consolidated", "standalone"]]  # Respects bank=standalone vs C&I/NBFC=consolidated
    normalized_metrics: list[str]
    coverage_gaps: dict[str, str] = {}         # metric -> 'unavailable_in_poc' | 'proxy'
    data_stale: bool                           # Triggers non-destructive user refresh banner (never silent mid-thread overwrite)
    clarification_prompt: str | None = None
    clarify_options: list[dict] = []
    out_of_scope_companies: list[str] = []

class DeltaSpec(BaseModel):
    alias: str                                 # e.g. "{{d:1}}"
    from_key: str
    to_key: str
    abs_delta: float
    pct_delta: float | None
    direction: Literal["up", "down", "flat"]
    comparison_basis: Literal["annual_yoy", "same_quarter_yoy", "sequential_qoq", "sequential_qoq_fallback", "ttm_yoy", "peer_diff"] | None = None

class ComputeFact(BaseModel):
    alias: str
    canonical_key: str
    source: Literal["sql", "calc"]
    company_id: str
    metric: str
    period: str
    basis: Literal["consolidated", "standalone"]
    value: float | None = None
    unit: str
    formatted: str
    status_tag: str | None = None              # Verifier-safe qualitative threshold tag from domain/skills.py
    peer_percentile_band: str | None = None

class StructuredAnswer(BaseModel):
    risks_and_bear_case: list[str] = []        # Emitted BEFORE sentences (Bear-Case-Before-Verdict)
    thesis_breaker: str | None = None
    sentences: list[str]                       # Alias-only ({{f:n}}, {{c:n}}, {{d:n}})
    quoted_figures: list[QuotedFigure] = []
    citations: list[str] = []
    illustrative_example: str | None = None

class QuotedFigure(BaseModel):
    source_type: Literal["filing", "varsity", "lecture"]
    value_text: str                            # Exact native currency/unit (never rescaled)
    about_entity: str
    about_metric: str
    about_period: str
    chunk_id: str                              # Immutable FK to chunks.chunk_id
    doc_id: str
    page_or_chapter: str                       # Page, Varsity chapter, or Lecture locator (timestamp/lines)
    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"]
    is_forward_looking: bool = False
    is_historical_teaching_example: bool = False  # TRUE for real-company figures cited inside Varsity/Lectures

class FindingSpec(BaseModel):
    key: str                                   # f"{company_id}:{metric}:{period}:{basis}"
    source: Literal["sql", "calc", "quote"]
    metric_or_op: str
    inputs: list[str] = []
    chunk_id: str | None = None                # Immutable chunk_id (survives chunk_embeddings re-embeds)
    data_version: str
    turn_no: int
    claim: str | None = None

class AnalysisState(TypedDict):
    messages: Annotated[list, add_messages]    # Chunk-compacted every ~10 turns (preserves multi-turn KV cache)
    summary: str                               # Generated asynchronously post-turn; verified for zero bare financial figures
    as_of_date: date                           # Pinned on thread start
    active_company: str | None
    compare_with: list[str]
    periods: list[str]
    basis: str
    metrics: list[str]
    data_version: str
    findings: Annotated[dict[str, FindingSpec], merge_by_key]
    # Per-turn scratchpad
    user_query: str
    lane: Literal["clarify", "degraded_sql", "learn", "lookup", "research", "report"]
    raw_intake: RawIntakeResult | None
    resolved_turn: ResolvedTurn | None
    turn_evidence: dict[str, list[dict]]       # Side-channel raw chunks (never persisted into checkpoint_blobs bloat)
    compute_output: ComputeOutput | None
    draft_answer: StructuredAnswer | None
    verification: VerificationReport | None
    verifier_regen_count: int
    final_response: str
    pending_clarification: str | None
    clarify_count: int                         # Reset ONLY when pending_clarification is None!
    escalated_from_fast_path: bool
    intake_degraded: bool
    node_timings: dict[str, int]
    usage_telemetry: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    error_code: str | None
    deadline_hit: bool
```

---

## 9. Report Schema, Latency Budget, Evals & Build Order

### 9.1 "Analyze Company X" Report Schema (QGLP + Coverage-Gated Modules)

| # | Section | Content | Source & Gating |
|---|---|---|---|
| 1 | **Executive Summary** *(generated last)* | QGLP scorecard + balanced **Bull Case** (`stance=="strength"`) vs **Bear Case** (`stance=="risk"`, forensic flags, concall Q&A pushback, adverse valuation spreads) + stance consistency check | Completed `SectionOutput` structs |
| 2 | **Snapshot & Macro/EIC** | Sector, archetype, dynamic Market Cap (`adjusted_shares_outstanding`), adjusted price, 3–4 bullet Macro/EIC backdrop, low free-float (`<25%`), `as_of_date`, data coverage summary | SQL + dynamic views + prices |
| 3 | **Quality & Moat (Q + L)** | Business overview, Morningstar 5-Source Moat Audit + Moat Trend + disruption risk, Sector KPI Playbook, concall `prepared_remarks` vs `analyst_qa` pushback | TOC-boosted RAG + `read_section` (**S0-gated on PDF availability**) |
| 4 | **Financial Trends & Capital Allocation (Q + G)** | 5Y revenue/PAT/margins, `RNOA`, `ROIC_incl_gw` & `ROIC_ex_gw`, `ROIIC_3y/5y` (with negative-NOA guard), 5Y Cash-Flow Capital Allocation Waterfall, 5Y share-count CAGR, Pre-Ind-AS 116 Cash EBITDA (if material), Bank Standalone KPIs, structural-break & `accounting_regime_break` charts | SQL, `events`, `chart_data` |
| 5 | **Earnings Quality & Balance Sheet Health (Q)** | CFO/EBITDA, 5Y CFO/PAT, Other Income % PBT, CCC (H1/FY), Net Financial Debt (ex-leases) vs Total Net Debt, Interest Coverage (or Bank Standalone CRAR, GNPA/NNPA, PCR, Slippage, Credit Cost) | SQL, Compute Stage |
| 6 | **Valuation (P — Sector-Dispatched)** | Dispatched by `analysis_archetype` & `has_listed_subsidiaries`: Core/Lease-Heavy Reverse DCF + Damodaran Reinvestment Feasibility + **Indian Nifty-500 base-rate sanity check**; Conglomerate SOTP (20% default holdco discount); Cyclical 5Y–7Y Mid-Cycle EBITDA; PSU Regulated ROE + Div Yield vs 10Y G-Sec; **Bank Core Standalone P/ABV + Sub SOTP**; NBFC Consolidated Excess-Return ROE; Insurer P/B + EV/VNB. **Never a single target price.** | SQL (TTM), prices, `segments`, `entity_holdings`, `macro_anchors` |
| 7 | **Peer Comparison** | Nifty-200 aligned peer medians, Aggregate Sector P/E (with `N/M` negative-PAT rule), paired EV/EBITDA | `peers` + SQL + Compute Stage |
| 8 | **Forensics & Red Flags (Always Present)** | **Universal (all 50):** LODR Reg-31 Pledge tiers + 3Y delta + CFO cascade, SAST Reg-31 invocations, SEBI Reg-30 forensic audits, **Reg-23(9) Financial RPT Tunneling & MNC Royalties**, Ambit-style Nifty-200 relative forensic percentiles (Beneish `> -1.78` with SGAI proxy note for non-BFSI). **Coverage-gated (PDF / Tier-2):** CARO 2020 clauses, Schedule III ageing/MSME/contingent liabilities, CWIP/Gross Block, Cash Yield, Auditor Remuneration, concall pushback. | SQL, `rpt_transactions`, `shareholding`, `events`, coverage-gated RAG |
| 9 | **Recent Events & News** | Last 90 days (`event_date <= :as_of`), corporate actions, structural/regime breaks, `[Unaudited External News]` | `events`, `corporate_actions`, `search_news` |
| 10 | **Varsity & Lecture Concepts** | Linked Zerodha Varsity FA chapters & lecture frameworks | `concept_rag` |

### 9.2 Realistic Split-Lane Latency Budget

| Stage | Typical | Cap / Behavior |
|---|---|---|
| `coupled_intake` (Gemini Flash) | 0.6–1.2 s | Application timeout with **no timeout retry** → instant regex fallback → `degraded_sql` |
| `resolve_and_merge` (async Python + SQL) | 0.03 s | 0.05 s |
| `Lookup` / `Learn` retrieval + rerank (GPU/API) | 0.25–0.55 s | Max 2 retries (Varsity hash-cached) |
| `Planner` loop (`Research` lane ONLY, 2–4 steps) | 3.0–7.5 s | Reserves ~3.5 s for synthesis (`partial_mode=True` on deadline); `recursion_limit` |
| `Grader` (score-gated) + `Self-Route` escalation | 0.0–0.7 s | Skipped on SQL & clear scores; borderline LLM or `read_section` |
| `Compute Stage` (hydration + S0 + deltas + tables) | 0.06 s | 0.10 s |
| `Answer` (tool-less Gemini, 1 pass + sentence stream) | 1.5–2.8 s | 1 dedicated Verifier repair pass only (no `calc_requests`) |
| Truth Verifier + Causal NLI | 0.05–0.40 s | Deterministic checks ~0.01 s; causal NLI on flagged sentences only |
| **Total Fast Q&A (`Learn` / `Lookup`)** | **2.5–4.5 s** | **p95 ≤ 5.0 s** (first verified sentence streams early) |
| **Total Agentic `Research` (`Planner`)** | **6.5–12.0 s** | **p95 ≤ 15.0 s** (first progress event < 1.0 s) |
| **Total Full Report DAG (Explicit Cache)** | **25–45 s** | **p95 ≤ 60.0 s** (sections stream live as they complete) |

### 9.3 Evals, Chaos Testing & Legal Hygiene
- **Phase-0 Category-Stratified Golden Set:** 150–200 hand-verified Q&A cases (checked directly against NSE filings across all 4 taxonomies, split/bonus/demerger/rights/15M FY edge cases, bank standalone vs holdco SOTP, pronoun chains, prompt-injection news, and **back-dated `:as_of` look-ahead tests**) + 30 page-labelled retrieval queries per PDF ticker (`Recall@10`, `MRR@10`, `nDCG@10`).
- **Zero-Cost CI Chaos Suite:** Compiled async `StateGraph` tests with scripted fake Gemini responses + `InMemorySaver` covering: `coupled_intake` timeout (instant zero-LLM `degraded_sql`), buy/valuation query routing cleanly into grounded analysis, out-of-scope ticker notice, `clarify_count` across 2 free-text resumes, `NodeTimeoutError` non-retry, NSE MCP outage → CSV/last-close fallback, single-section Report DAG timeout → SQL table fallback, non-PDF qualitative S0 abstention, `{{d:n}}` sign-flip catch, and Markdown image-exfiltration sanitization.
- **Weekly Offline Eval Scorers:** (1) **FinGround 6+1 Atomic Claim Audit** (numerical, temporal, entity-attribute, comparative, regulatory, computational, + causal); (2) **FinResearchBench Logic-Tree Scorer** on Report DAG outputs; (3) HAL 3× multi-run Outcome Consistency (`OUTC`).
- **Automated Alerts (from `query_traces`):** Borderline LLM-grader rate > 25%, `grader_retries` > 15%, `verifier_strip_rate` > 2%, `verifier_regen_count` > 5%, or Explicit Cache hit rate < 85% on Report DAG.
- **SEBI Regulatory Boundary:** Single-user personal POC only (no runtime SEBI investment-advice blocking guardrails). Any future multi-user release requires Varsity content licensing AND either **SEBI Research Analyst registration** (with Reg 24(7) sole-liability & client AI-usage disclosures + 5-year audit retention) or strict enforcement of **SEBI's >3-month historical price lag** for unregistered educational platforms.

### 9.4 Phased Implementation Order & Exit Gates

| Phase | Deliverables | Mandatory Exit Gate |
|---|---|---|
| **Phase 0 — Evals & 4-Taxonomy Data Foundation** | Golden Set (150–200 Q&A + page-labelled retrieval queries); PostgreSQL 16 DDL (`value_inr_crore`, `chunk_embeddings` split, `share_basis_date`, `shares_outstanding`, `index_membership`, `segments`, `entity_holdings`, `rpt_transactions`, `shareholding` PIT); `metric_registry.yaml`; Tier-1 Flat XBRL ETL (Reg-33 Consol+Standalone across 4 taxonomies, Reg-23(9) RPT, Reg-31 SHP, Nifty 200 peers); `metric_coverage_matrix`. | ≥ 99% exact reconciliation on 300 randomly sampled figures against official NSE filings; zero false quarantines across Banks/NBFCs/Insurers/C&I. |
| **Phase 1 — Compute Stage, Lookup/Learn & Truth Verifier** | Shared Python domain service; `coupled_intake` (Gemini Flash, no timeout retry); 6-lane router (`clarify`, `degraded_sql`, `learn`, `lookup`, `report`, `research`) + zero-LLM `degraded_sql`; Compute Stage (`{{f:n}}`, `{{c:n}}`, signed `{{d:n}}`, S0 gate, dynamic shares/multiples); 1-pass tool-less `Answer` (`ThinkingConfig`); statutory-safe Verifier + sentence-streaming renderer; CI fake-LLM chaos suite. | 100% numeric & directional sign accuracy on golden metric/compare/screen cases; routing ≥ 95%; Fast Q&A p95 ≤ 5 s. |
| **Phase 1.5 — Runtime Skills, Same-Q YoY & Verifier Hardening** | Filing-level XBRL `%` scale fix; partitioned 5Q+5Y `get_financials`; contiguous 4Q TTM & 15M FY annualization; full EV + Pre-Ind-AS 116 pairing; Same-Q YoY + calc deltas; `src/fa_rag/domain/skills.py` + `qglp_synthesis_skill.md` + `planner_research_skill.md` + `status_tag` engine; `003_skills_and_forensics.sql` + `india_dividend_tax_slab_2020`; Bear-First `StructuredAnswer` + YoY/QoQ & alias-swap verifier checks; `AGENTS.md` + `.agents/skills/`. | 23/23 offline chaos/unit tests passing; 0 `ruff` warnings; 0 bare-benchmark verifier strips on `status_tag`-driven prose. |
| **Phase 1.6 (v2.6.4) — Audit Remediation & Governance Harness** | `004_audit_remediation.sql` (`schema_migrations`, HNSW, `is_active`, `shares_dilation_factor`, `broadcast_timestamp`, `fa_rag_ro`); expanded 4-taxonomy XBRL + embedded RPTs + fail-closed recon (689/689 cached NSE XMLs passed); curated SPOS/TERP `corporate_actions_overrides.yaml` & `EQ>BE` Bhavcopy dedup; post-`15:30 IST` PIT shifting; `india_capital_gains_tax_2024`; survivorship seed (`peer_only` + `former_nifty50` + SCD-2 `index_membership_history`); SOTP / Bank Core P/ABV / INR WACC & Reverse-DCF / Beneish M-Score / CCC / 20D ADTV & Sharpe/Sortino; `report`/`research` lane wiring + Answer outage fallback + real token/cost telemetry; `evals.py` (`fa-rag eval`), 16-case `golden_set.yaml`, and `.github/workflows/ci.yml`. | `31/31` `pytest` passing; `0` `ruff` warnings; `16/16` `fa-rag eval` passing; `689/689` cached NSE Reg-33 XMLs reconciled with `0` quarantines. |
| **Phase 2 — Docling + Concall Parser & Baseline Filings RAG (3 → 10 Tickers) [COMPLETED]** | Concall Dialogue Pre-Parser (`filings_ingestor.py`: Page-1 roster, `prepared_remarks` -> `analyst_qa`, `management`/`analyst`/`moderator` role tagging, verbatim `chunks.text` preservation) + Docling (MIT) / `pypdf` + intact multi-column/pipe table extractor (`chunk_type='table'`, `context=None`, 8 canonical TOC tags, post-`15:30 IST` PIT); `persist_filing_bundle` + `embed_missing_filing_chunks` (text + 1-page `page_image` modality); `LATERAL` hybrid `search_filings` with soft TOC RRF boost (`+0.012`), `[child-1, child, child+1]` neighbor vs full-table expansion, pluggable cross-encoder (`HeuristicFinancialCrossEncoder` + Cohere/Voyage HTTP client), and Plain-vs-Contextual A/B retrieval benchmark (`reranker.py`). | `Recall@10 >= 85%` on page-labelled Annual Report + Concall benchmark; `QuotedFigure` verbatim span accuracy 100%; 0 `NULL` FTS rows on table chunks. |
| **Phase 3 — Research Lane (CaMeL + Self-Route) & Secure Local MCP [COMPLETED]** | Frozen-prefix budgeted `research_planner` loop (`max 12` tool calls, `3.5 s` synthesis headroom, implicit prefix-cache telemetry); CaMeL `ResultEnvelope` Planner isolation + tool-less Quarantined Extractor (`extract_structured_facts`: `forensic_flags`, `guidance_signals`, `moat_audit`); 13 poka-yoke research tools (`research_tools.py`), score-gated CRAG grader, and **Self-Route** `list_sections` -> `read_section` (`<= 20k` tokens, `grader_outcome='self_route_lc'`); Qualitative `S0` abstention gate; inline Causal-Sentence NLI (`causal_nli_flags`); trusted Indian news domain allowlist (`[Unaudited External News]`) + Markdown CSP image/link sanitizer; post-turn digit-verified `summary`; `mcp_server.py` (`stdio` JSON-RPC 2.0 default + loopback `127.0.0.1` HTTP `Host` `421` / `Origin` `403` / `Bearer` `401` guards + `strict_readonly=True`). | `38/38` `pytest` passing; `0` `ruff` warnings; `20/20` `fa-rag eval` golden cases passing; prompt-injection, tracking-pixel exfiltration, and MCP DNS-rebinding/auth suite 100% pass. |
| **Phase 4 — Explicitly Cached QGLP Report DAG & Expansion [COMPLETED]** | Gemini `client.aio.caches.create` Report DAG (`report_dag.py` + `GeminiExplicitCacheManager` in `llm.py` with `system_instruction` inside cache config, `ttl="300s"`, parallel section fan-out under semaphore, per-section timeout -> verified SQL table fallback, `finally:` cache cleanup, Executive Summary synthesized last, deterministic stance consistency checks, `saved_reports` persistence); QGLP + Varsity core + coverage-gated CARO/Schedule III/concall modules (non-PDF qualitative S0 Section 3 gating); all 8 valuation archetypes (`RNOA` negative-NOA guard, `3Y/5Y ROIIC`, 5Y Cash-Flow Waterfall, split-adjusted 5Y share-count CAGR, Holdco/Bank SOTP, Bank Core Standalone P/ABV, paired Ind-AS 116 EV, Indian Nifty-500 base-rate Reverse DCF, Cyclical 5Y–7Y Mid-Cycle EBITDA & Peak Trap alert, PSU post-2020 slab-tax Dividend Yield vs. 10Y G-Sec, NBFC Excess-Return Justified P/B, Insurer April 2026 Ind-AS 117 transition note, Peer medians & Aggregate Sector P/E `N/M` rule); FinGround 6+1 Atomic Claim Audit, FinResearchBench Logic-Tree Scorer, HAL 3× `OUTC`, and `query_traces` automated alerts (`fa-rag report`, `fa-rag check-alerts`). | `46/46` `pytest` passing; `0` `ruff` warnings; `25/25` `fa-rag eval` golden cases passing (FinResearchBench logic-tree rubric + FinGround 6+1 100% pass across C&I, Bank, NBFC, Insurer, Cyclical, PSU, and Holdco reports; Report Explicit Cache hit rate `100% >= 90%`; HAL 3× `OUTC == 1.0`). |
