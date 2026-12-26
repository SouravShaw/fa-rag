-- =====================================================================
-- Phase 1.5 Skills & Forensics Hardening Migration (003)
-- 1. Expands `events.category` CHECK constraint to include SEBI PIT
--    insider trading, statutory auditor changes, and regulatory orders
--    (while preserving `pledge_sast` & `pledge_invocation`).
-- 2. Expands `methodology_seams.domain` CHECK constraint to include
--    `dividend_tax` (Finance Act 2020 DDT abolition seam).
-- =====================================================================

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'events'::regclass AND contype = 'c' AND conname = 'events_category_check'
    ) THEN
        ALTER TABLE events DROP CONSTRAINT events_category_check;
    END IF;
    ALTER TABLE events
        ADD CONSTRAINT events_category_check CHECK (
            category IN (
                'announcement', 'rating', 'pledge_sast', 'pledge_invocation',
                'forensic_audit', 'structural_break', 'accounting_regime_break',
                'corporate_action', 'insider_trading_pit', 'auditor_change',
                'regulatory_order'
            )
        );
END $$;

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
                'dividend_tax', 'accounting_standard', 'macro_statistics'
            )
        );
END $$;
