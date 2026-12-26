-- =====================================================================
-- Audit v2 Remediation Migration (005)
-- Fixes:
--   1. [M-2] Chronological `ORDER BY period_end DESC` in `v_data_coverage_summary`
--      (replaces lexicographical `MAX(f.period)` where 'Q4FY25' > 'Q1FY27').
--   2. [C-4] Composite lookup index on `rpt_transactions` supporting authoritative
--      single-`source_doc_id` deduplication across SEBI Integrated Filings.
--   3. [M-4] Structured `company_operational_kpis` table for Bank CASA/PCR/slippage
--      and Insurer Embedded Value / VNB / Persistency, plus extended `macro_anchors`
--      columns (`usd_inr`, `brent_usd`, `rbi_repo_pct`).
-- =====================================================================

-- 1. Replace `v_data_coverage_summary` with chronological `period_end` ordering
CREATE OR REPLACE VIEW v_data_coverage_summary AS
SELECT
    c.company_id,
    c.name,
    c.company_type,
    c.taxonomy_type,
    c.default_basis,
    (
        ARRAY_AGG(f.period ORDER BY f.period_end DESC, f.available_from DESC)
        FILTER (WHERE f.period_type = 'annual')
    )[1] AS latest_annual_period,
    (
        ARRAY_AGG(f.period ORDER BY f.period_end DESC, f.available_from DESC)
        FILTER (WHERE f.period_type = 'quarterly')
    )[1] AS latest_quarterly_period,
    COUNT(DISTINCT f.period) FILTER (WHERE f.period_type = 'annual') AS annual_periods_count,
    COUNT(DISTINCT f.period) FILTER (WHERE f.period_type = 'quarterly') AS quarterly_periods_count,
    MAX(s.quarter) AS latest_shp_quarter,
    MAX(p.trade_date) AS latest_price_date
FROM companies c
LEFT JOIN financials f
    ON f.company_id = c.company_id AND f.basis = c.default_basis
LEFT JOIN shareholding s
    ON s.company_id = c.company_id
LEFT JOIN prices p
    ON p.company_id = c.company_id
GROUP BY c.company_id, c.name, c.company_type, c.taxonomy_type, c.default_basis;

-- 2. Authoritative RPT lookup index for single-filing deduplication per `(company_id, half_year_period)`
CREATE INDEX IF NOT EXISTS idx_rpt_company_period_doc
    ON rpt_transactions (company_id, half_year_period, available_from DESC, source_doc_id);

-- 3. Structured operational KPIs for BFSI & Insurer value drivers (CASA, PCR, slippage, EV, VNB, persistency)
CREATE TABLE IF NOT EXISTS company_operational_kpis (
    kpi_id           BIGSERIAL PRIMARY KEY,
    company_id       TEXT NOT NULL REFERENCES companies(company_id) ON DELETE CASCADE,
    period           TEXT NOT NULL,
    period_type      TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly', 'half_yearly')),
    period_end       DATE NOT NULL,
    basis            TEXT NOT NULL DEFAULT 'standalone' CHECK (basis IN ('consolidated', 'standalone')),
    kpi_name         TEXT NOT NULL,
    value            NUMERIC NOT NULL,
    unit             TEXT NOT NULL CHECK (unit IN ('inr_crore', 'pct', 'ratio', 'bps', 'count')),
    source_doc_id    TEXT REFERENCES documents(doc_id) ON DELETE SET NULL,
    available_from   DATE NOT NULL,
    version          INT NOT NULL DEFAULT 1,
    UNIQUE (company_id, period, period_type, basis, kpi_name, version)
);

CREATE INDEX IF NOT EXISTS idx_company_op_kpis_pit
    ON company_operational_kpis (company_id, kpi_name, available_from DESC);

-- 4. Extended Indian macro transmission anchors (FX, Crude, RBI Policy Repo Rate)
ALTER TABLE macro_anchors
    ADD COLUMN IF NOT EXISTS usd_inr NUMERIC,
    ADD COLUMN IF NOT EXISTS brent_usd NUMERIC,
    ADD COLUMN IF NOT EXISTS rbi_repo_pct NUMERIC;

-- Grant least-privilege read access if `fa_rag_ro` role exists
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'fa_rag_ro') THEN
        GRANT SELECT ON company_operational_kpis TO fa_rag_ro;
        GRANT SELECT ON v_data_coverage_summary TO fa_rag_ro;
    END IF;
END $$;
