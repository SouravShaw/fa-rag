-- =====================================================================
-- Audit Remediation Migration (004)
-- Fixes:
--   1. [M-4] Versioned `schema_migrations` ledger & least-privilege `fa_rag_ro` role.
--   2. [M-1] `pgvector` HNSW cosine index on `chunk_embeddings` + `chunks.is_active`
--      soft-retirement flag preventing stale duplicate chunks on corpus re-ingestion.
--   3. [C-5] `corporate_actions.shares_dilation_factor` separating exact ex-rights /
--      split / bonus share expansion from TERP price adjustment inside `pit_adjusted_shares`.
--   4. [H-5] NSE microstructure `series` (`EQ`/`BE`/`BZ`/`ST`) & `turnover_inr_crore`
--      columns on `prices` to detect Trade-for-Trade / Z-group surveillance and ADTV.
--   5. [H-6] `broadcast_timestamp TIMESTAMPTZ` on `financials` & `shareholding` for
--      post-15:30-IST close-to-close PIT safety, plus `capital_gains_tax` seam domain.
-- =====================================================================

-- 1. Schema migration version ledger
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   TEXT PRIMARY KEY,
    checksum   TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. pgvector HNSW index on `chunk_embeddings` & chunk soft-retirement lifecycle
CREATE INDEX IF NOT EXISTS idx_chunk_emb_hnsw
    ON chunk_embeddings USING hnsw (embedding vector_cosine_ops);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;

CREATE INDEX IF NOT EXISTS idx_chunks_active_collection
    ON chunks (collection, is_active, published_on);

-- 3. Exact `shares_dilation_factor` on `corporate_actions` (splits, bonuses, AND rights)
ALTER TABLE corporate_actions
    ADD COLUMN IF NOT EXISTS shares_dilation_factor NUMERIC NOT NULL DEFAULT 1.0;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_corp_actions_shares_dilation'
    ) THEN
        ALTER TABLE corporate_actions
            ADD CONSTRAINT chk_corp_actions_shares_dilation CHECK (shares_dilation_factor > 0);
    END IF;
END $$;

-- Backfill existing split/bonus rows where `shares_dilation_factor` is still default 1.0
UPDATE corporate_actions
SET shares_dilation_factor = (1.0 / split_bonus_factor)
WHERE action_type IN ('split', 'bonus')
  AND shares_dilation_factor = 1.0
  AND split_bonus_factor <> 1.0;

-- Upgrade `pit_adjusted_shares` to use exact `shares_dilation_factor` across split, bonus & rights
CREATE OR REPLACE FUNCTION pit_adjusted_shares(p_as_of DATE)
RETURNS TABLE (
    company_id              TEXT,
    as_of_date              DATE,
    raw_shares_crore        NUMERIC,
    adjusted_shares_crore   NUMERIC,
    inverse_split_factor    NUMERIC,
    available_from          DATE
) LANGUAGE sql STABLE AS $$
    WITH latest_sh AS (
        SELECT DISTINCT ON (company_id)
            company_id, as_of_date, issued_shares_crore, available_from
        FROM shares_outstanding
        WHERE available_from <= p_as_of
        ORDER BY company_id, as_of_date DESC, version DESC
    )
    SELECT
        s.company_id,
        s.as_of_date,
        s.issued_shares_crore                                AS raw_shares_crore,
        s.issued_shares_crore * COALESCE(ca.dil_factor, 1.0) AS adjusted_shares_crore,
        COALESCE(ca.dil_factor, 1.0)                         AS inverse_split_factor,
        s.available_from
    FROM latest_sh s
    LEFT JOIN LATERAL (
        SELECT EXP(SUM(LN(c.shares_dilation_factor)))::NUMERIC AS dil_factor
        FROM corporate_actions c
        WHERE c.company_id = s.company_id
          AND c.ex_date > s.as_of_date
          AND c.ex_date <= p_as_of
          AND c.action_type IN ('split', 'bonus', 'rights')
    ) ca ON TRUE;
$$;

-- 4. NSE market microstructure columns on `prices`
ALTER TABLE prices
    ADD COLUMN IF NOT EXISTS series TEXT NOT NULL DEFAULT 'EQ';

ALTER TABLE prices
    ADD COLUMN IF NOT EXISTS turnover_inr_crore NUMERIC;

-- 5. Full IST broadcast timestamps for post-15:30-IST PIT auditability
ALTER TABLE financials
    ADD COLUMN IF NOT EXISTS broadcast_timestamp TIMESTAMPTZ;

ALTER TABLE shareholding
    ADD COLUMN IF NOT EXISTS broadcast_timestamp TIMESTAMPTZ;

-- 6. Expand `methodology_seams.domain` CHECK constraint to include `capital_gains_tax`
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'methodology_seams'::regclass
          AND contype = 'c'
          AND conname = 'methodology_seams_domain_check'
    ) THEN
        ALTER TABLE methodology_seams DROP CONSTRAINT methodology_seams_domain_check;
    END IF;
    ALTER TABLE methodology_seams
        ADD CONSTRAINT methodology_seams_domain_check CHECK (
            domain IN (
                'index_valuation', 'shareholding', 'buyback_tax',
                'dividend_tax', 'capital_gains_tax', 'accounting_standard',
                'macro_statistics'
            )
        );
END $$;

-- 7. Best-effort least-privilege read-only role provisioning (`fa_rag_ro`)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'fa_rag_ro') THEN
        CREATE ROLE fa_rag_ro NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
    GRANT USAGE ON SCHEMA public TO fa_rag_ro;
    GRANT SELECT ON ALL TABLES IN SCHEMA public TO fa_rag_ro;
    GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO fa_rag_ro;
    ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO fa_rag_ro;
    ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT EXECUTE ON FUNCTIONS TO fa_rag_ro;
EXCEPTION
    WHEN insufficient_privilege THEN
        NULL;
END $$;
