-- =====================================================================
-- Audit v3 Phase 2 Migration (007): Institutional Research & Microstructure
-- Implements:
--   1. [HIGH-08] PIT `guidance_ledger` (management guidance vs. delivered
--      actuals "say-do" audit) and PIT `consensus_estimates` (forward Street
--      revenue/EBITDA/PAT/EPS & 3M revision momentum for variant perception).
--   2. [HIGH-09] NSE delivery volume/percentage (`delivery_qty`, `delivery_pct`)
--      and surveillance stage (`asm_gsm_stage`) columns on `prices`.
-- =====================================================================

-- 1. NSE delivery & surveillance microstructure columns on `prices`
ALTER TABLE prices
    ADD COLUMN IF NOT EXISTS delivery_qty  BIGINT,
    ADD COLUMN IF NOT EXISTS delivery_pct  NUMERIC,
    ADD COLUMN IF NOT EXISTS asm_gsm_stage TEXT;

-- 2. PIT Management Guidance vs. Execution Ledger ("Say-Do Ratio")
CREATE TABLE IF NOT EXISTS guidance_ledger (
    guidance_id      BIGSERIAL PRIMARY KEY,
    company_id       TEXT NOT NULL REFERENCES companies(company_id) ON DELETE CASCADE,
    guidance_period  TEXT NOT NULL,
    metric           TEXT NOT NULL,
    guidance_low     NUMERIC,
    guidance_high    NUMERIC,
    guidance_point   NUMERIC,
    unit             TEXT NOT NULL CHECK (unit IN ('inr_crore', 'pct', 'ratio', 'bps', 'inr_per_share')),
    guided_on        DATE NOT NULL,
    source_doc_id    TEXT REFERENCES documents(doc_id) ON DELETE SET NULL,
    delivered_actual NUMERIC,
    outcome          TEXT NOT NULL DEFAULT 'pending' CHECK (outcome IN ('beat', 'met', 'missed', 'pending')),
    available_from   DATE NOT NULL,
    UNIQUE (company_id, guidance_period, metric, guided_on)
);
CREATE INDEX IF NOT EXISTS idx_guidance_ledger_pit
    ON guidance_ledger (company_id, available_from DESC);

-- 3. PIT Forward Street Consensus & Revision Breadth (Variant Perception)
CREATE TABLE IF NOT EXISTS consensus_estimates (
    estimate_id      BIGSERIAL PRIMARY KEY,
    company_id       TEXT NOT NULL REFERENCES companies(company_id) ON DELETE CASCADE,
    fiscal_period    TEXT NOT NULL,
    metric           TEXT NOT NULL,
    consensus_mean   NUMERIC NOT NULL,
    consensus_low    NUMERIC,
    consensus_high   NUMERIC,
    num_analysts     INT,
    revision_3m_pct  NUMERIC,
    unit             TEXT NOT NULL CHECK (unit IN ('inr_crore', 'pct', 'ratio', 'inr_per_share')),
    source_name      TEXT NOT NULL DEFAULT 'consensus_feed',
    available_from   DATE NOT NULL,
    UNIQUE (company_id, fiscal_period, metric, available_from)
);
CREATE INDEX IF NOT EXISTS idx_consensus_estimates_pit
    ON consensus_estimates (company_id, fiscal_period, available_from DESC);

-- 4. Least-privilege SELECT grant for read-only pool role (`fa_rag_ro`) if provisioned
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'fa_rag_ro') THEN
        GRANT SELECT ON guidance_ledger, consensus_estimates, v_data_coverage_summary, data_coverage TO fa_rag_ro;
    END IF;
END
$$;
