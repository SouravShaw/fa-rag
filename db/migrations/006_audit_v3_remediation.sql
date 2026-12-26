-- =====================================================================
-- Audit v3 Remediation Migration (006)
-- Fixes:
--   1. [HIGH-07] Eliminate 3-way Cartesian fan-out (`companies x financials
--      x shareholding x prices`) in `v_data_coverage_summary` and legacy
--      `data_coverage` view using pre-aggregated per-table CTEs, and replace
--      lexicographical `MAX(s.quarter)` / `MAX(f.period)` / `MAX(d.period)`
--      with chronological `ORDER BY ... DESC` ordering.
--   2. [HIGH-05] Add optional `book_carrying_value_inr_crore` and
--      `book_nci_inr_crore` columns on `entity_holdings` so Bank Core P/ABV
--      and Enterprise Value NCI can preserve unlisted book NCI & deduct
--      standalone subsidiary carrying cost when seeded.
--   3. Add generated `shareholding.quarter_end` (Indian fiscal quarter-end
--      derived from the `QnFYyy` label) so the coverage views below can
--      order chronologically instead of lexicographically.
-- =====================================================================

-- 0. Generated fiscal quarter-end for shareholding PIT rows
ALTER TABLE shareholding
    ADD COLUMN IF NOT EXISTS quarter_end DATE GENERATED ALWAYS AS (
        CASE
            WHEN quarter LIKE 'Q1FY__' THEN make_date(1999 + substring(quarter FROM 5 FOR 2)::int, 6, 30)
            WHEN quarter LIKE 'Q2FY__' THEN make_date(1999 + substring(quarter FROM 5 FOR 2)::int, 9, 30)
            WHEN quarter LIKE 'Q3FY__' THEN make_date(1999 + substring(quarter FROM 5 FOR 2)::int, 12, 31)
            WHEN quarter LIKE 'Q4FY__' THEN make_date(2000 + substring(quarter FROM 5 FOR 2)::int, 3, 31)
            ELSE NULL
        END
    ) STORED;

-- 1. Pre-aggregated, chronologically ordered `v_data_coverage_summary` (zero Cartesian blowup)
CREATE OR REPLACE VIEW v_data_coverage_summary AS
WITH fin_agg AS (
    SELECT
        f.company_id,
        f.basis,
        (
            ARRAY_AGG(f.period ORDER BY f.period_end DESC, f.available_from DESC)
            FILTER (WHERE f.period_type = 'annual')
        )[1] AS latest_annual_period,
        (
            ARRAY_AGG(f.period ORDER BY f.period_end DESC, f.available_from DESC)
            FILTER (WHERE f.period_type = 'quarterly')
        )[1] AS latest_quarterly_period,
        COUNT(DISTINCT f.period) FILTER (WHERE f.period_type = 'annual') AS annual_periods_count,
        COUNT(DISTINCT f.period) FILTER (WHERE f.period_type = 'quarterly') AS quarterly_periods_count
    FROM financials f
    GROUP BY f.company_id, f.basis
),
shp_agg AS (
    SELECT
        s.company_id,
        (ARRAY_AGG(s.quarter ORDER BY s.quarter_end DESC, s.available_from DESC))[1] AS latest_shp_quarter
    FROM shareholding s
    GROUP BY s.company_id
),
px_agg AS (
    SELECT
        p.company_id,
        MAX(p.trade_date) AS latest_price_date
    FROM prices p
    GROUP BY p.company_id
)
SELECT
    c.company_id,
    c.name,
    c.company_type,
    c.taxonomy_type,
    c.default_basis,
    fa.latest_annual_period,
    fa.latest_quarterly_period,
    COALESCE(fa.annual_periods_count, 0) AS annual_periods_count,
    COALESCE(fa.quarterly_periods_count, 0) AS quarterly_periods_count,
    sa.latest_shp_quarter,
    pa.latest_price_date
FROM companies c
LEFT JOIN fin_agg fa
    ON fa.company_id = c.company_id AND fa.basis = c.default_basis
LEFT JOIN shp_agg sa
    ON sa.company_id = c.company_id
LEFT JOIN px_agg pa
    ON pa.company_id = c.company_id;

-- 2. Replace legacy `data_coverage` view with pre-aggregated chronological ordering
--    (DROP first: CREATE OR REPLACE VIEW cannot drop/rename the legacy columns)
DROP VIEW IF EXISTS data_coverage CASCADE;
CREATE VIEW data_coverage AS
WITH fin_latest AS (
    SELECT
        f.company_id,
        (ARRAY_AGG(f.period ORDER BY f.period_end DESC, f.available_from DESC))[1] AS latest_fin_period
    FROM financials f
    GROUP BY f.company_id
),
doc_latest AS (
    SELECT
        d.company_id,
        (
            ARRAY_AGG(d.period ORDER BY d.published_on DESC, d.doc_id DESC)
            FILTER (WHERE d.doc_type = 'annual_report')
        )[1] AS latest_ar,
        (
            ARRAY_AGG(d.period ORDER BY d.published_on DESC, d.doc_id DESC)
            FILTER (WHERE d.doc_type = 'concall')
        )[1] AS latest_concall
    FROM documents d
    WHERE d.company_id IS NOT NULL
    GROUP BY d.company_id
),
px_latest AS (
    SELECT
        p.company_id,
        MAX(p.trade_date) AS latest_price_date
    FROM prices p
    GROUP BY p.company_id
),
shp_latest AS (
    SELECT
        s.company_id,
        (ARRAY_AGG(s.quarter ORDER BY s.quarter_end DESC, s.available_from DESC))[1] AS latest_shp_quarter
    FROM shareholding s
    GROUP BY s.company_id
)
SELECT
    c.company_id,
    c.name,
    c.company_type,
    c.taxonomy_type,
    c.analysis_archetype,
    c.default_basis,
    c.status,
    fl.latest_fin_period,
    dl.latest_ar,
    dl.latest_concall,
    pl.latest_price_date,
    sl.latest_shp_quarter
FROM companies c
LEFT JOIN fin_latest fl ON fl.company_id = c.company_id
LEFT JOIN doc_latest dl ON dl.company_id = c.company_id
LEFT JOIN px_latest pl ON pl.company_id = c.company_id
LEFT JOIN shp_latest sl ON sl.company_id = c.company_id;

-- 3. Optional carrying-cost & listed book-NCI columns on `entity_holdings` ([HIGH-01], [HIGH-05])
ALTER TABLE entity_holdings
    ADD COLUMN IF NOT EXISTS book_carrying_value_inr_crore NUMERIC,
    ADD COLUMN IF NOT EXISTS book_nci_inr_crore            NUMERIC;
