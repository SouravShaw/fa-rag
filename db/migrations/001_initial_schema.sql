-- =====================================================================
-- Fundamental Analysis AI Assistant — PostgreSQL 16 + pgvector 0.8+ DDL
-- Spec Version: v2.6 (Phase 0 Initial Schema)
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- =====================================================================
-- 1. ENTITIES, INDEX MEMBERSHIP, TAXONOMY & CONGLOMERATE STRUCTURE
-- =====================================================================
CREATE TABLE IF NOT EXISTS companies (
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
    fiscal_year_end_month   INT NOT NULL DEFAULT 3 CHECK (fiscal_year_end_month BETWEEN 1 AND 12),
    has_listed_subsidiaries BOOLEAN NOT NULL DEFAULT FALSE,
    has_nbfc_subsidiary     BOOLEAN NOT NULL DEFAULT FALSE, -- TRUE hard-blocks consolidated EV/EBITDA
    status                  TEXT NOT NULL DEFAULT 'active_nifty50' CHECK (
                                status IN ('active_nifty50', 'former_nifty50', 'peer_only')
                            )
);

CREATE TABLE IF NOT EXISTS index_membership (
    index_name     TEXT NOT NULL,                      -- 'NIFTY50', 'NIFTY200'
    company_id     TEXT NOT NULL REFERENCES companies(company_id),
    effective_from DATE NOT NULL,
    effective_to   DATE,                               -- NULL = currently active
    PRIMARY KEY (index_name, company_id, effective_from)
);
CREATE INDEX IF NOT EXISTS idx_index_membership_lookup
    ON index_membership (index_name, effective_from, effective_to);

CREATE TABLE IF NOT EXISTS company_aliases (
    alias      TEXT NOT NULL,
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    PRIMARY KEY (alias, company_id)
);

-- =====================================================================
-- 2. DOCUMENTS & HIERARCHICAL TOC TREE
-- =====================================================================
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    company_id   TEXT REFERENCES companies(company_id), -- NULL for concepts corpus (Varsity + Lectures)
    source_name  TEXT NOT NULL DEFAULT 'exchange',      -- 'zerodha_varsity' | 'custom_lecture' | 'nse' | 'bse' | 'company_ir'
    doc_type     TEXT NOT NULL CHECK (doc_type IN (
                     'xbrl_reg33', 'xbrl_reg23_9', 'xbrl_reg31', 'xbrl_reg34',
                     'annual_report', 'concall', 'varsity_chapter', 'lecture_text', 'lecture_pdf'
                 )),
    title        TEXT,
    period       TEXT,                                  -- 'FY25', 'Q2FY26', etc.
    url          TEXT,
    published_on DATE NOT NULL,
    hash         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_co_pub ON documents (company_id, published_on);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents (source_name, doc_type);

CREATE TABLE IF NOT EXISTS document_sections (
    section_id        TEXT PRIMARY KEY,
    doc_id            TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    parent_section_id TEXT REFERENCES document_sections(section_id),
    title             TEXT NOT NULL,
    canonical_tag     TEXT, -- 'mda' | 'boards_report' | 'auditor_caro' | 'related_party' | 'contingent_liabilities' | 'schedule_iii_ageing' | 'msme_dues' | 'segment_note' | 'prepared_remarks' | 'analyst_qa' | 'lecture_topic'
    page_start        INT,
    page_end          INT,
    summary           TEXT
);
CREATE INDEX IF NOT EXISTS idx_doc_sections_doc_tag ON document_sections (doc_id, canonical_tag);

-- =====================================================================
-- 3. STAGED XBRL, CANONICAL FINANCIALS, SEGMENTS, HOLDINGS & RPTS
-- =====================================================================
CREATE TABLE IF NOT EXISTS raw_xbrl_facts (
    fact_id       BIGSERIAL PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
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
CREATE INDEX IF NOT EXISTS idx_raw_xbrl_doc ON raw_xbrl_facts (doc_id, tag_name);

CREATE TABLE IF NOT EXISTS financials (
    company_id          TEXT NOT NULL REFERENCES companies(company_id),
    period              TEXT NOT NULL,                 -- 'FY25', 'Q2FY26'
    period_type         TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly', 'half_yearly')),
    period_end          DATE NOT NULL,
    period_months       INT NOT NULL DEFAULT 12 CHECK (period_months > 0),
    basis               TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    statement           TEXT NOT NULL CHECK (statement IN ('pl', 'bs', 'cf', 'kpi', 'policyholder_pl', 'shareholder_pl')),
    line_item           TEXT NOT NULL,
    value_inr_crore     NUMERIC NOT NULL,              -- Canonical ₹ Crore for monetary items (native unit for per-share/shares/pct)
    unit                TEXT NOT NULL CHECK (unit IN ('inr_crore', 'inr_per_share', 'shares_crore', 'pct', 'ratio', 'days')),
    is_discontinued_ops BOOLEAN NOT NULL DEFAULT FALSE,
    derived_source      TEXT NOT NULL DEFAULT 'reported' CHECK (derived_source IN ('reported', 'derived_fy_minus_9m', 'extracted')),
    share_basis_date    DATE,                          -- Filing period_end of source XBRL (prevents Ind-AS 33 double split/bonus adjustment)
    source_doc_id       TEXT NOT NULL REFERENCES documents(doc_id),
    available_from      DATE NOT NULL,
    version             INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, statement, line_item, version)
);
CREATE INDEX IF NOT EXISTS idx_financials_pit ON financials (company_id, basis, available_from);

CREATE TABLE IF NOT EXISTS segments (
    company_id            TEXT NOT NULL REFERENCES companies(company_id),
    period                TEXT NOT NULL,
    period_type           TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly')),
    basis                 TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    segment_name          TEXT NOT NULL,
    revenue_inr_crore     NUMERIC,
    ebit_inr_crore        NUMERIC,
    assets_inr_crore      NUMERIC,
    liabilities_inr_crore NUMERIC,
    source_doc_id         TEXT NOT NULL REFERENCES documents(doc_id),
    available_from        DATE NOT NULL,
    version               INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, segment_name, version)
);

CREATE TABLE IF NOT EXISTS entity_holdings (
    parent_company_id       TEXT NOT NULL REFERENCES companies(company_id),
    subsidiary_name         TEXT NOT NULL,
    subsidiary_company_id   TEXT REFERENCES companies(company_id),
    listed_nse_symbol       TEXT,
    stake_pct               NUMERIC NOT NULL CHECK (stake_pct > 0 AND stake_pct <= 100),
    is_consolidated         BOOLEAN NOT NULL DEFAULT TRUE,
    is_financial_lender     BOOLEAN NOT NULL DEFAULT FALSE,
    default_holdco_disc_pct NUMERIC NOT NULL DEFAULT 20.0 CHECK (default_holdco_disc_pct >= 0 AND default_holdco_disc_pct <= 100),
    effective_from          DATE NOT NULL,
    effective_to            DATE,
    source_doc_id           TEXT REFERENCES documents(doc_id),
    PRIMARY KEY (parent_company_id, subsidiary_name, effective_from)
);

CREATE TABLE IF NOT EXISTS rpt_transactions (
    rpt_id                BIGSERIAL PRIMARY KEY,
    company_id            TEXT NOT NULL REFERENCES companies(company_id),
    half_year_period      TEXT NOT NULL,               -- 'H1FY26', 'H2FY26' (SEBI Reg 23(9))
    counterparty_name     TEXT NOT NULL,
    relationship_type     TEXT NOT NULL CHECK (relationship_type IN (
                              'promoter', 'subsidiary', 'associate_jv', 'kmp', 'other_group'
                          )),
    tx_category           TEXT NOT NULL CHECK (tx_category IN (
                              'loan_given', 'guarantee_given', 'royalty', 'sale_purchase', 'investment', 'other'
                          )),
    value_inr_crore       NUMERIC NOT NULL,
    closing_balance_crore NUMERIC,
    source_doc_id         TEXT NOT NULL REFERENCES documents(doc_id),
    available_from        DATE NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rpt_co_avail ON rpt_transactions (company_id, available_from);

-- =====================================================================
-- 4. RATIOS, MACRO ANCHORS, CORPORATE ACTIONS, SHARES & PRICES
-- =====================================================================
CREATE TABLE IF NOT EXISTS ratios (
    company_id        TEXT NOT NULL REFERENCES companies(company_id),
    period            TEXT NOT NULL,                   -- For TTM, anchor quarter e.g. 'Q2FY26' with period_type='TTM'
    period_type       TEXT NOT NULL CHECK (period_type IN ('annual', 'quarterly', 'half_yearly', 'TTM')),
    basis             TEXT NOT NULL CHECK (basis IN ('consolidated', 'standalone')),
    metric            TEXT NOT NULL,
    value             NUMERIC,                         -- NULL when N/M or unavailable
    status            TEXT NOT NULL DEFAULT 'computed' CHECK (status IN ('computed', 'proxy', 'nm_negative_denom', 'unavailable')),
    universe_pct_rank NUMERIC CHECK (universe_pct_rank IS NULL OR (universe_pct_rank >= 0 AND universe_pct_rank <= 100)),
    formula_version   TEXT NOT NULL,
    inputs            JSONB NOT NULL,
    available_from    DATE NOT NULL,
    version           INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, period, period_type, basis, metric, version)
);
CREATE INDEX IF NOT EXISTS idx_ratios_pit ON ratios (company_id, basis, period_type, available_from);

CREATE TABLE IF NOT EXISTS macro_anchors (
    anchor_date          DATE PRIMARY KEY,
    gsec_10y_pct         NUMERIC NOT NULL,
    sovereign_spread_pct NUMERIC NOT NULL,
    india_erp_pct        NUMERIC NOT NULL,
    source               TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corporate_actions (
    action_id            BIGSERIAL PRIMARY KEY,
    company_id           TEXT NOT NULL REFERENCES companies(company_id),
    ex_date              DATE NOT NULL,
    action_type          TEXT NOT NULL CHECK (action_type IN (
                             'split', 'bonus', 'dividend', 'demerger', 'buyback', 'rights', 'merger'
                         )),
    ratio_num            NUMERIC,
    ratio_den            NUMERIC,
    split_bonus_factor   NUMERIC NOT NULL DEFAULT 1.0 CHECK (split_bonus_factor > 0),
    price_adj_multiplier NUMERIC NOT NULL DEFAULT 1.0 CHECK (price_adj_multiplier > 0),
    cash_dividend_inr    NUMERIC,
    source_doc_id        TEXT REFERENCES documents(doc_id)
);
CREATE INDEX IF NOT EXISTS idx_corp_actions_co_ex ON corporate_actions (company_id, ex_date);

CREATE TABLE IF NOT EXISTS shares_outstanding (
    company_id          TEXT NOT NULL REFERENCES companies(company_id),
    as_of_date          DATE NOT NULL,
    issued_shares_crore NUMERIC NOT NULL CHECK (issued_shares_crore > 0),
    source_doc_id       TEXT REFERENCES documents(doc_id),
    available_from      DATE NOT NULL,
    version             INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, as_of_date, version)
);
CREATE INDEX IF NOT EXISTS idx_shares_pit ON shares_outstanding (company_id, available_from);

CREATE TABLE IF NOT EXISTS prices (
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    trade_date DATE NOT NULL,
    open       NUMERIC,
    high       NUMERIC,
    low        NUMERIC,
    close      NUMERIC NOT NULL,
    volume     BIGINT,
    PRIMARY KEY (company_id, trade_date)
);

-- =====================================================================
-- 5. SHAREHOLDING (PIT), EVENTS, GRAPH, COVERAGE & TELEMETRY
-- =====================================================================
CREATE TABLE IF NOT EXISTS shareholding (
    company_id     TEXT NOT NULL REFERENCES companies(company_id),
    quarter        TEXT NOT NULL,
    promoter_pct   NUMERIC,
    pledged_pct    NUMERIC,                            -- % of promoter holding encumbered (LODR Reg 31)
    fii_pct        NUMERIC,
    dii_pct        NUMERIC,
    public_pct     NUMERIC,
    source_doc_id  TEXT REFERENCES documents(doc_id),
    available_from DATE NOT NULL,
    version        INT NOT NULL DEFAULT 1,
    PRIMARY KEY (company_id, quarter, version)
);
CREATE INDEX IF NOT EXISTS idx_shp_pit ON shareholding (company_id, available_from);

CREATE TABLE IF NOT EXISTS events (
    event_id   BIGSERIAL PRIMARY KEY,
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    event_date DATE NOT NULL,
    category   TEXT NOT NULL CHECK (category IN (
                   'announcement', 'rating', 'pledge_sast', 'pledge_invocation',
                   'forensic_audit', 'structural_break', 'accounting_regime_break', 'corporate_action'
               )),
    title      TEXT NOT NULL,
    url        TEXT,
    summary    TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_co_date ON events (company_id, event_date);

CREATE TABLE IF NOT EXISTS peers (
    company_id TEXT NOT NULL REFERENCES companies(company_id),
    peer_id    TEXT NOT NULL REFERENCES companies(company_id),
    reason     TEXT,
    PRIMARY KEY (company_id, peer_id)
);

CREATE TABLE IF NOT EXISTS concept_edges (
    source        TEXT NOT NULL,
    relation      TEXT NOT NULL,
    target        TEXT NOT NULL,
    source_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chapter_no    INT,
    PRIMARY KEY (source, relation, target, source_doc_id)
);

CREATE TABLE IF NOT EXISTS data_versions (
    version_id           TEXT PRIMARY KEY,
    concepts_corpus_hash TEXT,
    notes                TEXT,
    loaded_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS metric_coverage_matrix (
    company_id   TEXT NOT NULL REFERENCES companies(company_id),
    metric_group TEXT NOT NULL, -- 'reg33_pl'|'reg33_bs_cf'|'reg23_9_rpt'|'reg31_shp'|'reg34_scalar'|'annual_report_pdf'|'concall_pdf'
    period       TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('reported', 'derived', 'proxy', 'unavailable_in_poc')),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (company_id, metric_group, period)
);

CREATE TABLE IF NOT EXISTS query_traces (
    trace_id                    TEXT PRIMARY KEY,
    thread_id                   TEXT NOT NULL,
    turn_no                     INT NOT NULL,
    lane                        TEXT NOT NULL,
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
    grader_outcome              TEXT,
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

CREATE TABLE IF NOT EXISTS user_profile (
    user_id     TEXT PRIMARY KEY,
    preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    watchlist   TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS saved_reports (
    report_id    TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES user_profile(user_id),
    company_id   TEXT NOT NULL REFERENCES companies(company_id),
    as_of_date   DATE NOT NULL,
    data_version TEXT NOT NULL,
    report_json  JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =====================================================================
-- 6. IMMUTABLE CHUNKS & SEPARATED VERSIONED EMBEDDINGS
-- =====================================================================
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,
    doc_id         TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    collection     TEXT NOT NULL CHECK (collection IN ('concepts', 'filings')),
    source_name    TEXT NOT NULL DEFAULT 'exchange',   -- 'zerodha_varsity' | 'custom_lecture' | 'exchange'
    chunk_type     TEXT NOT NULL CHECK (chunk_type IN ('child', 'parent', 'proposition', 'summary', 'table', 'visual')),
    parent_id      TEXT REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    chunk_seq      INT NOT NULL,                       -- Monotonic sequence for [child-1, child, child+1]
    company_id     TEXT REFERENCES companies(company_id),
    published_on   DATE NOT NULL,                      -- Denormalized from documents for fast PIT scans
    fiscal_year    TEXT,
    fiscal_quarter TEXT,                               -- NULL for Annual Reports & concepts
    doc_type       TEXT NOT NULL,
    section        TEXT,
    speaker        TEXT,
    speaker_role   TEXT CHECK (speaker_role IN ('management', 'analyst', 'moderator', 'instructor') OR speaker_role IS NULL),
    chapter_no     INT,
    page_start     INT,
    page_end       INT,
    locator        TEXT,                               -- e.g. '00:14:20-00:17:05' or 'lines 120-165'
    breadcrumb     TEXT,
    context        TEXT,                               -- 50-100 token situating context (narrative children only; NO numbers)
    text_origin    TEXT NOT NULL CHECK (text_origin IN ('pdf_text', 'docling_table', 'vlm_markdown', 'html', 'plain_text')),
    text           TEXT NOT NULL,
    kw_tokens      TEXT,
    -- IMMUTABLE NULL-safe weighted TSVECTOR (coalesce prevents NULL context from wiping out table/visual chunks!)
    search_tsv     TSVECTOR GENERATED ALWAYS AS (
                       setweight(to_tsvector('simple', coalesce(kw_tokens, '')), 'A') ||
                       setweight(
                           to_tsvector(
                               'english',
                               coalesce(breadcrumb, '') || ' ' || coalesce(context, '') || ' ' || text
                           ),
                           'B'
                       )
                   ) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_filter ON chunks (collection, company_id, published_on);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks (collection, source_name, doc_type);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_seq ON chunks (parent_id, chunk_seq);
CREATE INDEX IF NOT EXISTS idx_chunks_fts ON chunks USING GIN (search_tsv);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding_model   TEXT NOT NULL,
    embedding_version TEXT NOT NULL,
    modality          TEXT NOT NULL DEFAULT 'text' CHECK (modality IN ('text', 'page_image')),
    embedding         VECTOR(1536) NOT NULL,
    PRIMARY KEY (chunk_id, embedding_model, embedding_version, modality)
);
CREATE INDEX IF NOT EXISTS idx_chunk_emb_ver ON chunk_embeddings (embedding_model, embedding_version, modality);

-- =====================================================================
-- 7. POINT-IN-TIME DYNAMIC ADJUSTMENT FUNCTIONS & DATA COVERAGE VIEW
-- =====================================================================

-- 7.1 Adjusted Prices at :as_of (applies split_bonus_factor AND demerger price_adj_multiplier; excludes dividends)
CREATE OR REPLACE FUNCTION pit_adjusted_prices(p_as_of DATE)
RETURNS TABLE (
    company_id TEXT,
    trade_date DATE,
    adj_open   NUMERIC,
    adj_high   NUMERIC,
    adj_low    NUMERIC,
    adj_close  NUMERIC,
    raw_close  NUMERIC,
    volume     BIGINT,
    cum_factor NUMERIC
) LANGUAGE sql STABLE AS $$
    SELECT
        p.company_id,
        p.trade_date,
        p.open  * COALESCE(ca.factor, 1.0) AS adj_open,
        p.high  * COALESCE(ca.factor, 1.0) AS adj_high,
        p.low   * COALESCE(ca.factor, 1.0) AS adj_low,
        p.close * COALESCE(ca.factor, 1.0) AS adj_close,
        p.close                            AS raw_close,
        p.volume,
        COALESCE(ca.factor, 1.0)           AS cum_factor
    FROM prices p
    LEFT JOIN LATERAL (
        SELECT EXP(SUM(LN(c.split_bonus_factor * c.price_adj_multiplier)))::NUMERIC AS factor
        FROM corporate_actions c
        WHERE c.company_id = p.company_id
          AND c.ex_date > p.trade_date
          AND c.ex_date <= p_as_of
          AND c.action_type <> 'dividend'
    ) ca ON TRUE
    WHERE p.trade_date <= p_as_of;
$$;

-- 7.2 Adjusted Per-Share Financials at :as_of
-- Uses share_basis_date to prevent Ind-AS 33 double-adjustment AND strictly EXCLUDES demerger price_adj_multiplier!
CREATE OR REPLACE FUNCTION pit_adjusted_per_share(p_as_of DATE)
RETURNS TABLE (
    company_id       TEXT,
    period           TEXT,
    period_type      TEXT,
    period_end       DATE,
    basis            TEXT,
    statement        TEXT,
    line_item        TEXT,
    raw_value        NUMERIC,
    adjusted_value   NUMERIC,
    cum_split_factor NUMERIC,
    source_doc_id    TEXT,
    available_from   DATE
) LANGUAGE sql STABLE AS $$
    WITH latest_fin AS (
        SELECT DISTINCT ON (company_id, period, period_type, basis, statement, line_item)
            company_id, period, period_type, period_end, basis, statement, line_item,
            value_inr_crore, share_basis_date, source_doc_id, available_from
        FROM financials
        WHERE available_from <= p_as_of
          AND unit = 'inr_per_share'
        ORDER BY company_id, period, period_type, basis, statement, line_item, version DESC
    )
    SELECT
        f.company_id,
        f.period,
        f.period_type,
        f.period_end,
        f.basis,
        f.statement,
        f.line_item,
        f.value_inr_crore                            AS raw_value,
        f.value_inr_crore * COALESCE(ca.factor, 1.0) AS adjusted_value,
        COALESCE(ca.factor, 1.0)                     AS cum_split_factor,
        f.source_doc_id,
        f.available_from
    FROM latest_fin f
    LEFT JOIN LATERAL (
        SELECT EXP(SUM(LN(c.split_bonus_factor)))::NUMERIC AS factor
        FROM corporate_actions c
        WHERE c.company_id = f.company_id
          AND c.ex_date > COALESCE(f.share_basis_date, f.period_end)
          AND c.ex_date <= p_as_of
          AND c.action_type IN ('split', 'bonus', 'rights')
    ) ca ON TRUE;
$$;

-- 7.3 Adjusted Shares Outstanding at :as_of (applies INVERSE 1 / split_bonus_factor; 1.0 on demergers)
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
        s.issued_shares_crore * COALESCE(ca.inv_factor, 1.0) AS adjusted_shares_crore,
        COALESCE(ca.inv_factor, 1.0)                         AS inverse_split_factor,
        s.available_from
    FROM latest_sh s
    LEFT JOIN LATERAL (
        SELECT EXP(SUM(LN(1.0 / c.split_bonus_factor)))::NUMERIC AS inv_factor
        FROM corporate_actions c
        WHERE c.company_id = s.company_id
          AND c.ex_date > s.as_of_date
          AND c.ex_date <= p_as_of
          AND c.action_type IN ('split', 'bonus')
    ) ca ON TRUE;
$$;

-- 7.4 Data Coverage Summary View
CREATE OR REPLACE VIEW data_coverage AS
SELECT
    c.company_id,
    c.name,
    c.company_type,
    c.taxonomy_type,
    c.analysis_archetype,
    c.default_basis,
    (SELECT MAX(f.period) FROM financials f WHERE f.company_id = c.company_id AND f.period_type = 'annual') AS latest_annual,
    (SELECT MAX(f.period) FROM financials f WHERE f.company_id = c.company_id AND f.period_type = 'quarterly') AS latest_quarter,
    EXISTS (
        SELECT 1 FROM documents d WHERE d.company_id = c.company_id AND d.doc_type = 'annual_report'
    ) AS has_annual_report_pdf,
    (
        SELECT MAX(d.period) FROM documents d WHERE d.company_id = c.company_id AND d.doc_type = 'concall'
    ) AS latest_concall_quarter,
    EXISTS (
        SELECT 1 FROM rpt_transactions r WHERE r.company_id = c.company_id
    ) AS has_reg23_9_rpt,
    EXISTS (
        SELECT 1 FROM documents d WHERE d.company_id = c.company_id AND d.doc_type = 'xbrl_reg34'
    ) AS has_reg34_scalar,
    (SELECT dv.version_id FROM data_versions dv ORDER BY dv.loaded_at DESC LIMIT 1) AS data_version,
    (SELECT dv.loaded_at FROM data_versions dv ORDER BY dv.loaded_at DESC LIMIT 1) AS loaded_at
FROM companies c;
