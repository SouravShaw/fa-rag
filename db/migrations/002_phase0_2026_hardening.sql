-- =====================================================================
-- Phase 0 (2026 Hardening Migration)
-- Fixes 5 real-world 2026 Indian market engineering traps:
--   1. Filing-level `accounting_standard` on `financials` so FY26-27 insurers
--      under IRDAI's 12-month Ind-AS forbearance (`irdai_schedule_ii`) are never
--      silently conflated with early Ind-AS 117 adopters (`irdai_ind_as_117`).
--   2. Time-bounded `entity_identifier_crosswalk` tracking mutable ISINs
--      (which change on face-value stock splits), NSE symbol rebrands
--      (ZOMATO -> ETERNAL, TATAMOTORS -> TMPV), BSE codes, CINs, and LEIs.
--   3. Structured `methodology_seams` table encoding historical benchmark,
--      tax, shareholding, and macro base-year breaks for Phase 1-4 guardrails.
-- =====================================================================

-- 1. Filing-level accounting standard tag on `financials`
ALTER TABLE financials
    ADD COLUMN IF NOT EXISTS accounting_standard TEXT NOT NULL DEFAULT 'ind_as';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_financials_accounting_standard'
    ) THEN
        ALTER TABLE financials
            ADD CONSTRAINT chk_financials_accounting_standard CHECK (
                accounting_standard IN (
                    'ind_as', 'bank_igaap', 'irdai_schedule_ii', 'irdai_ind_as_117'
                )
            );
    END IF;
END $$;

-- Backfill existing bank & insurer rows loaded prior to migration 002
UPDATE financials f
SET accounting_standard = CASE
    WHEN c.taxonomy_type = 'bank_igaap' THEN 'bank_igaap'
    WHEN c.taxonomy_type = 'insurer_irdai_indas117' THEN 'irdai_schedule_ii'
    ELSE 'ind_as'
END
FROM companies c
WHERE f.company_id = c.company_id
  AND f.accounting_standard = 'ind_as'
  AND c.taxonomy_type IN ('bank_igaap', 'insurer_irdai_indas117');

-- 2. Time-bounded Entity Identifier Crosswalk (handles mutable ISINs, symbol rebrands, CIN, LEI)
CREATE TABLE IF NOT EXISTS entity_identifier_crosswalk (
    company_id     TEXT NOT NULL REFERENCES companies(company_id) ON DELETE CASCADE,
    id_type        TEXT NOT NULL CHECK (id_type IN ('isin', 'nse_symbol', 'bse_code', 'cin', 'lei')),
    id_value       TEXT NOT NULL,
    effective_from DATE NOT NULL,
    effective_to   DATE,                               -- NULL = currently active identifier
    notes          TEXT,
    PRIMARY KEY (company_id, id_type, id_value, effective_from)
);
CREATE INDEX IF NOT EXISTS idx_crosswalk_lookup
    ON entity_identifier_crosswalk (id_type, id_value, effective_from, effective_to);

-- 3. Historical Methodology, Regulatory & Tax Seams (queried by Compute Stage & Answer Guardrails)
CREATE TABLE IF NOT EXISTS methodology_seams (
    seam_id        TEXT PRIMARY KEY,
    domain         TEXT NOT NULL CHECK (domain IN (
                       'index_valuation', 'shareholding', 'buyback_tax',
                       'accounting_standard', 'macro_statistics'
                   )),
    effective_date DATE NOT NULL,
    end_date       DATE,
    title          TEXT NOT NULL,
    impact_summary TEXT NOT NULL,
    guardrail_rule TEXT NOT NULL
);

-- 4. Cleanly retire obsolete pre-demerger `TATAMOTORS` placeholder row (only if it has no
--    financials loaded) so post-demerger `TMPV` (retaining ISIN INE155A01022) seeds cleanly.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM companies WHERE company_id = 'TATAMOTORS')
       AND NOT EXISTS (SELECT 1 FROM financials WHERE company_id = 'TATAMOTORS') THEN
        DELETE FROM metric_coverage_matrix WHERE company_id = 'TATAMOTORS';
        DELETE FROM peers WHERE company_id = 'TATAMOTORS' OR peer_id = 'TATAMOTORS';
        DELETE FROM index_membership WHERE company_id = 'TATAMOTORS';
        DELETE FROM company_aliases WHERE company_id = 'TATAMOTORS';
        DELETE FROM events WHERE company_id = 'TATAMOTORS';
        DELETE FROM entity_holdings WHERE parent_company_id = 'TATAMOTORS' OR subsidiary_company_id = 'TATAMOTORS';
        DELETE FROM companies WHERE company_id = 'TATAMOTORS';
    END IF;
END $$;
