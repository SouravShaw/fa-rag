---
name: fa-rag-data-sync
description: >-
  Run the full sequential NSE and BSE data update pipeline for fa_rag (seed catalog,
  Bhavcopy prices, corporate actions, XBRL financials/SHP/RPT, Annual Report & Concall
  PDFs with Ollama EmbeddingGemma 2 text + page-image embeddings, and BSE fallback for
  truncated PDFs), then cross-verify database integrity via `fa-rag verify-db`.
---

# `fa_rag` NSE & BSE Data Sync + Integrity Runbook

Use this skill whenever updating market prices, corporate actions, XBRL financials, Annual Reports, or Concall Transcripts across the Nifty 50 + peer universe in PostgreSQL.

## Prerequisites
- PostgreSQL 16 + `pgvector` running (`DATABASE_URL` configured in `.env`).
- Local Ollama running with `embeddinggemma-2:440m` (when `--embed` or page-image vision embeddings are enabled).
- `PyMuPDF` installed in the environment (`uv sync --extra pdf` or `uv pip install PyMuPDF`) for `modality='page_image'` embeddings on scanned/table PDF pages.

## Sequential Update Workflow

Run each step in order and inspect exit codes and warning logs before moving to the next step:

### 1. Database Migrations & Master Catalog
```powershell
uv run fa-rag init-db
uv run fa-rag seed-companies
```

### 2. NSE Market Prices (Bhavcopy)
Adjust `--days` to cover all trading days since `MAX(trade_date)` in `prices` (default `5` for weekly syncs):
```powershell
uv run fa-rag fetch-bhavcopy --days 5 --persist
```
- If `verify-db` later flags any company missing on the latest `trade_date`, inspect the latest `data/prices/BhavCopy_NSE_CM_*.csv` by **ISIN** to check for an NSE ticker rebrand (e.g., `ZOMATO -> ETERNAL`, `TATAMOTORS -> TMPV`, `LTIM -> LTM`, `ICICIPRULI -> ICICILIFE`), update `config/nifty50_seed.yaml`, and re-run `seed-companies` + `fetch-bhavcopy`.

### 3. NSE Corporate Actions
```powershell
uv run fa-rag fetch-corporate-actions --all-nifty50 --persist
```

### 4. NSE XBRL Filings (Reg-33, Reg-31 SHP, Embedded Reg-23(9) RPT)
```powershell
uv run fa-rag fetch-nse-xbrl --all-nifty50 --persist
```
- Note: `limit_rpt` defaults to `0` because SEBI Integrated Filing Financials (`*_IF_*.xml`) already embed half-yearly Reg-23(9) RPTs.
- Confirm `quarantined=0` in the output. If any filing is quarantined, inspect `data/quarantine/` using the `indian-xbrl-reconciliation` skill.

### 5. NSE PDF Filings (Annual Reports & Concall Transcripts)
Resumable per-symbol pipeline (`fetch -> SHA-256 skip -> parse -> persist -> embed`, logged to `data/filings/fetch_filings.log`):
```powershell
uv run fa-rag fetch-nse-filings --all-db --limit-ar 2 --limit-concall 4 --persist --embed --no-prefer-docling
```
- **Transient NSE timeouts:** If any symbol reports `failed > 0` on `/api/annual-reports` or `/api/corporate-announcements`, retry just those symbols:
  ```powershell
  uv run fa-rag fetch-nse-filings -s <SYM1> -s <SYM2> --limit-ar 2 --limit-concall 4 --persist --embed --no-prefer-docling
  ```
- **Infrequent concall issuers** (e.g., `COALINDIA`): pass `--lookback-days 1000` if needed.
- **Scanned / image-only PDFs** (e.g., `POWERGRID` FY25 AR): when `EMBED_PAGE_IMAGES=true` and `PyMuPDF` is installed, `filings_ingestor.py` automatically emits 1-page `visual` chunks and embeds every scanned page via Ollama `embeddinggemma-2:440m` (`modality='page_image'`).

### 6. BSE Fallback for Truncated / Missing PDFs
Run `verify-db` (below) to detect any `bad_eof_symbols` (truncated NSE PDFs missing `%%EOF`). Quote symbols containing `&` in PowerShell (e.g., `"M&M"`, `"M&MFIN"`):
```powershell
uv run fa-rag fetch-bse-fallback -s <SYM1> -s "<SYM2>" --ar --no-concall --limit-ar 2 --persist --embed
```
- If a single NSE XBRL archive URL returns HTTP 404, backfill with `--no-ar --no-concall --xbrl --persist`.

### 7. Mandatory Database Cross-Verification Gate
```powershell
uv run fa-rag verify-db
```
- Use `uv run fa-rag verify-db --json` for machine-readable output in automated harnesses.
- **Completion Criteria:** `verify-db` MUST exit with code `0` (`[PASS]`):
  - `0` null/non-positive closes, `0` OHLC `high < low`, `0` future dates, `0` companies missing latest Bhavcopy price.
  - `0` null `available_from` dates in `financials`, `100%` company coverage in `financials` and `shareholding`.
  - `0` orphan chunks, `0` orphan embeddings, `0` active embeddable chunks missing text embeddings.
  - `0` truncated (`bad_eof`) PDFs on disk.
- *Expected non-blocking warnings:* Issuers that do not publish quarterly concall transcripts (e.g., `ITC`, `TRENT`, `NTPCGREEN`) appear under `[WARN] companies with 0 concall transcripts` and do not fail the gate.
