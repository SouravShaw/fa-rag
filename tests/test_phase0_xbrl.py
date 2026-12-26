"""
Phase 0B unit tests: Nifty 50 seed catalog, 4-taxonomy Tier-1 NSE XBRL parser
(Reg-33, Reg-23(9) RPT, Reg-31 SHP), reconciliation/quarantine checks, and
NSE Bhavcopy / corporate-action normalization.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from fa_rag.ingestion.market_data import (
    make_bonus_action,
    make_demerger_action,
    make_dividend_action,
    make_rights_action,
    make_split_action,
    parse_nse_bhavcopy_csv,
)
from fa_rag.ingestion.seed_loader import load_seed_catalog
from fa_rag.ingestion.xbrl_parser import (
    detect_xbrl_filing_kind,
    infer_basis_from_xbrl,
    parse_reg23_9_rpt_xbrl,
    parse_reg31_shp_xbrl,
    parse_reg33_xbrl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_nifty50_seed_catalog_invariants() -> None:
    """Verify 50 active Nifty 50 constituents, 4 taxonomies, post-demerger TMPV/TMCV, crosswalk & seams."""
    from fa_rag.ingestion.seed_loader import load_methodology_seams

    catalog = load_seed_catalog(REPO_ROOT / "config" / "nifty50_seed.yaml")
    active = [c for c in catalog.companies if c.status == "active_nifty50"]
    assert len(active) == 50

    taxonomies = {c.taxonomy_type for c in catalog.companies}
    assert taxonomies == {"c_and_i_indas", "nbfc_indas", "bank_igaap", "insurer_irdai_indas117"}

    by_id = {c.company_id: c for c in catalog.companies}
    # Post-Oct 2025 Tata Motors demerger: TMPV active (retaining INE155A01022), TMCV peer_only
    assert by_id["TMPV"].status == "active_nifty50" and by_id["TMPV"].isin == "INE155A01022"
    assert by_id["TMCV"].status == "peer_only" and by_id["TMCV"].isin == "INE1TAE01010"
    assert any(
        h.company_id == "TMPV" and h.id_value == "TATAMOTORS" for h in catalog.identifier_history
    )
    assert any(
        h.company_id == "ETERNAL" and h.id_value == "ZOMATO" for h in catalog.identifier_history
    )

    # Banks must default to standalone + bank_igaap
    for bank_id in ("HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK"):
        assert by_id[bank_id].default_basis == "standalone"
        assert by_id[bank_id].taxonomy_type == "bank_igaap"

    # NBFCs default to consolidated
    assert by_id["BAJFINANCE"].default_basis == "consolidated"
    assert by_id["BAJFINANCE"].taxonomy_type == "nbfc_indas"

    # Holdcos consolidating Bank/NBFC subsidiaries hard-block consolidated EV/EBITDA
    for holdco in ("GRASIM", "LT", "M&M", "BAJAJFINSV"):
        assert by_id[holdco].has_listed_subsidiaries is True
        assert by_id[holdco].has_nbfc_subsidiary is True
        assert by_id[holdco].analysis_archetype == "conglomerate_sotp"

    # IRDAI April 1, 2026 Ind-AS 117 accounting_regime_break events present for insurers
    irdai_events = [
        e for e in catalog.events if e.category == "accounting_regime_break" and e.event_date == date(2026, 4, 1)
    ]
    assert {e.company_id for e in irdai_events} == {"HDFCLIFE", "SBILIFE"}
    assert len(catalog.entity_holdings) >= 10
    assert len(catalog.macro_anchors) >= 2

    # Verify 2026 methodology seams registry covers all required breaks
    seams = {s.seam_id for s in load_methodology_seams(REPO_ROOT / "config" / "methodology_seams.yaml")}
    for expected_seam in (
        "nifty50_pe_consolidated_switch",
        "sebi_reg31_shp_category_seam",
        "india_buyback_tax_capital_gains",
        "irdai_insurer_indas_forbearance",
        "india_macro_base_year_2026",
    ):
        assert expected_seam in seams


def test_reg33_c_and_i_indas_annual_q4_segments_and_quarantine() -> None:
    """Verify C&I Ind-AS canonical ₹ Cr conversion, reported 3M Q4 priority, segments & reconciliation."""
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="FY25">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2024-04-01</xbrli:startDate><xbrli:endDate>2025-03-31</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:context id="Q4FY25">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-03-31</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:context id="BS_FY25">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-03-31</xbrli:instant></xbrli:period>
      </xbrli:context>
      <xbrli:context id="SEG_FS_FY25">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2024-04-01</xbrli:startDate><xbrli:endDate>2025-03-31</xbrli:endDate></xbrli:period>
        <xbrli:scenario>
          <xbrldi:explicitMember dimension="in-bse-fin:SegmentAxis">in-bse-fin:FinancialServices</xbrldi:explicitMember>
        </xbrli:scenario>
      </xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <xbrli:unit id="INRPerShare"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>

      <in-bse-fin:NatureOfReportStandaloneConsolidated contextRef="FY25">Consolidated</in-bse-fin:NatureOfReportStandaloneConsolidated>
      <!-- FY25 P&L in raw INR (160,000 Cr revenue) -->
      <in-bse-fin:RevenueFromOperations contextRef="FY25" unitRef="INR" decimals="-7">1600000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:OtherIncome contextRef="FY25" unitRef="INR" decimals="-7">30000000000</in-bse-fin:OtherIncome>
      <in-bse-fin:FinanceCosts contextRef="FY25" unitRef="INR" decimals="-7">5000000000</in-bse-fin:FinanceCosts>
      <in-bse-fin:DepreciationDepletionAndAmortisationExpense contextRef="FY25" unitRef="INR" decimals="-7">45000000000</in-bse-fin:DepreciationDepletionAndAmortisationExpense>
      <in-bse-fin:Expenses contextRef="FY25" unitRef="INR" decimals="-7">1260000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="FY25" unitRef="INR" decimals="-7">370000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="FY25" unitRef="INR" decimals="-7">100000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="FY25" unitRef="INR" decimals="-7">270000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ProfitOrLossAttributableToOwnersOfParent contextRef="FY25" unitRef="INR" decimals="-7">269500000000</in-bse-fin:ProfitOrLossAttributableToOwnersOfParent>
      <in-bse-fin:DilutedEarningsLossPerShareFromContinuingOperations contextRef="FY25" unitRef="INRPerShare">64.85</in-bse-fin:DilutedEarningsLossPerShareFromContinuingOperations>

      <!-- Explicit 3-month Q4FY25 (reported, NOT derived FY-9M) -->
      <in-bse-fin:RevenueFromOperations contextRef="Q4FY25" unitRef="INR" decimals="-7">410000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:OtherIncome contextRef="Q4FY25" unitRef="INR" decimals="-7">8000000000</in-bse-fin:OtherIncome>
      <in-bse-fin:Expenses contextRef="Q4FY25" unitRef="INR" decimals="-7">323000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="Q4FY25" unitRef="INR" decimals="-7">95000000000</in-bse-fin:ProfitBeforeTax>

      <!-- FY25 Balance Sheet + Leases -->
      <in-bse-fin:Assets contextRef="BS_FY25" unitRef="INR" decimals="-7">1400000000000</in-bse-fin:Assets>
      <in-bse-fin:EquityAndLiabilities contextRef="BS_FY25" unitRef="INR" decimals="-7">1400000000000</in-bse-fin:EquityAndLiabilities>
      <in-bse-fin:LeaseLiabilitiesNoncurrent contextRef="BS_FY25" unitRef="INR" decimals="-7">65000000000</in-bse-fin:LeaseLiabilitiesNoncurrent>
      <in-bse-fin:LeaseLiabilitiesCurrent contextRef="BS_FY25" unitRef="INR" decimals="-7">15000000000</in-bse-fin:LeaseLiabilitiesCurrent>

      <!-- Segment -->
      <in-bse-fin:SegmentRevenue contextRef="SEG_FS_FY25" unitRef="INR" decimals="-7">440000000000</in-bse-fin:SegmentRevenue>
      <in-bse-fin:SegmentResult contextRef="SEG_FS_FY25" unitRef="INR" decimals="-7">110000000000</in-bse-fin:SegmentResult>
    </xbrli:xbrl>
    """
    assert detect_xbrl_filing_kind(xml) == "xbrl_reg33"
    assert infer_basis_from_xbrl(xml) == "consolidated"

    bundle = parse_reg33_xbrl(
        xml,
        company_id="INFY",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2025, 4, 17),
    )
    assert bundle.reconciliation.passed is True
    assert len(bundle.raw_facts) >= 15

    fy_map = {(f.period, f.line_item): f for f in bundle.financials}
    assert fy_map[("FY25", "revenue_from_ops")].value_inr_crore == Decimal("160000.0000")
    assert fy_map[("FY25", "reported_ebitda")].value_inr_crore == Decimal("39000.0000")
    assert fy_map[("FY25", "lease_liabilities")].value_inr_crore == Decimal("8000.0000")
    # Per-share EPS keeps native unit AND sets share_basis_date = period_end (Ind-AS 33 protection)
    eps = fy_map[("FY25", "raw_diluted_eps")]
    assert eps.unit == "inr_per_share" and eps.value_inr_crore == Decimal("64.8500")
    assert eps.share_basis_date == date(2025, 3, 31)

    # Explicit reported 3M Q4FY25 captured directly
    q4_rev = fy_map[("Q4FY25", "revenue_from_ops")]
    assert q4_rev.period_type == "quarterly" and q4_rev.derived_source == "reported"
    assert q4_rev.value_inr_crore == Decimal("41000.0000")

    # Segment extracted
    assert len(bundle.segments) == 1
    assert bundle.segments[0].segment_name == "FinancialServices"
    assert bundle.segments[0].revenue_inr_crore == Decimal("44000.0000")

    # Corrupt PBT by ₹5,000 Cr -> reconciliation MUST fail and trigger quarantine
    bad_xml = xml.replace(b"370000000000", b"420000000000")
    bad_bundle = parse_reg33_xbrl(
        bad_xml,
        company_id="INFY",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2025, 4, 17),
    )
    assert bad_bundle.reconciliation.passed is False
    assert any("indas_pl_to_pbt" in r for r in bad_bundle.reconciliation.quarantined_reasons)


def test_reg33_bank_igaap_nbfc_and_insurer_zero_false_quarantine() -> None:
    """Verify Banks (Form A/B), NBFCs, and Insurers reconcile cleanly with zero false quarantines."""
    # 1. Bank I-GAAP (HDFCBANK standalone)
    bank_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/bank">
      <xbrli:context id="Q2FY26">
        <xbrli:entity><xbrli:identifier scheme="nse">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-07-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:context id="H1_BS">
        <xbrli:entity><xbrli:identifier scheme="nse">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="INR_Crores"><xbrli:measure>INR_Crores</xbrli:measure></xbrli:unit>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-bse-fin:NatureOfReportStandaloneConsolidated contextRef="Q2FY26">Standalone</in-bse-fin:NatureOfReportStandaloneConsolidated>
      <in-bse-fin:InterestEarned contextRef="Q2FY26" unitRef="INR_Crores">74000</in-bse-fin:InterestEarned>
      <in-bse-fin:InterestExpended contextRef="Q2FY26" unitRef="INR_Crores">44000</in-bse-fin:InterestExpended>
      <in-bse-fin:OtherIncome contextRef="Q2FY26" unitRef="INR_Crores">11500</in-bse-fin:OtherIncome>
      <in-bse-fin:OperatingExpenses contextRef="Q2FY26" unitRef="INR_Crores">16900</in-bse-fin:OperatingExpenses>
      <in-bse-fin:OperatingProfitBeforeProvisionsAndContingencies contextRef="Q2FY26" unitRef="INR_Crores">24600</in-bse-fin:OperatingProfitBeforeProvisionsAndContingencies>
      <in-bse-fin:ProvisionsOtherThanTaxAndContingencies contextRef="Q2FY26" unitRef="INR_Crores">2700</in-bse-fin:ProvisionsOtherThanTaxAndContingencies>
      <in-bse-fin:TaxExpense contextRef="Q2FY26" unitRef="INR_Crores">5100</in-bse-fin:TaxExpense>
      <in-bse-fin:NetProfitLossForPeriod contextRef="Q2FY26" unitRef="INR_Crores">16800</in-bse-fin:NetProfitLossForPeriod>
      <in-bse-fin:PercentageOfGrossNpa contextRef="H1_BS" unitRef="pure">1.36</in-bse-fin:PercentageOfGrossNpa>
      <in-bse-fin:CapitalAdequacyRatio contextRef="H1_BS" unitRef="pure">19.80</in-bse-fin:CapitalAdequacyRatio>
    </xbrli:xbrl>
    """
    bank_bundle = parse_reg33_xbrl(
        bank_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="standalone",
        available_from=date(2025, 10, 19),
    )
    assert bank_bundle.reconciliation.passed is True
    bmap = {f.line_item: f.value_inr_crore for f in bank_bundle.financials}
    assert bmap["nii"] == Decimal("30000.0000")
    assert bmap["gnpa_pct"] == Decimal("1.3600")
    assert bmap["crar_pct"] == Decimal("19.8000")

    # 2. NBFC Ind-AS (BAJFINANCE consolidated, Q1 P&L-only — no BS/CF!)
    nbfc_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/nbfc">
      <xbrli:context id="Q1FY26">
        <xbrli:entity><xbrli:identifier scheme="nse">BAJFINANCE</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2025-06-30</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="INR_Lakhs"><xbrli:measure>INR_Lakhs</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="Q1FY26" unitRef="INR_Lakhs">1610000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:Expenses contextRef="Q1FY26" unitRef="INR_Lakhs">1080000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="Q1FY26" unitRef="INR_Lakhs">530000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:ProfitLossForPeriod contextRef="Q1FY26" unitRef="INR_Lakhs">391200</in-bse-fin:ProfitLossForPeriod>
    </xbrli:xbrl>
    """
    nbfc_bundle = parse_reg33_xbrl(
        nbfc_xml,
        company_id="BAJFINANCE",
        taxonomy_type="nbfc_indas",
        basis="consolidated",
        available_from=date(2025, 7, 24),
    )
    assert nbfc_bundle.reconciliation.passed is True
    nmap = {f.line_item: f.value_inr_crore for f in nbfc_bundle.financials}
    # 16,10,000 Lakhs == 16,100.0000 Crores
    assert nmap["revenue_from_ops"] == Decimal("16100.0000")

    # 3. Insurer IRDAI / Ind-AS 117 (HDFCLIFE)
    ins_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-irdai="http://www.nseindia.com/xbrl/irdai">
      <xbrli:context id="FY25">
        <xbrli:entity><xbrli:identifier scheme="nse">HDFCLIFE</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2024-04-01</xbrli:startDate><xbrli:endDate>2025-03-31</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="INR_Crores"><xbrli:measure>INR_Crores</xbrli:measure></xbrli:unit>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-irdai:NetPremiumEarned contextRef="FY25" unitRef="INR_Crores">68500</in-irdai:NetPremiumEarned>
      <in-irdai:TransferFromPolicyholdersAccount contextRef="FY25" unitRef="INR_Crores">1950</in-irdai:TransferFromPolicyholdersAccount>
      <in-irdai:ProfitBeforeTax contextRef="FY25" unitRef="INR_Crores">1920</in-irdai:ProfitBeforeTax>
      <in-irdai:TaxExpense contextRef="FY25" unitRef="INR_Crores">110</in-irdai:TaxExpense>
      <in-irdai:ProfitLossForPeriod contextRef="FY25" unitRef="INR_Crores">1810</in-irdai:ProfitLossForPeriod>
      <in-irdai:SolvencyRatio contextRef="FY25" unitRef="pure">1.94</in-irdai:SolvencyRatio>
    </xbrli:xbrl>
    """
    ins_bundle = parse_reg33_xbrl(
        ins_xml,
        company_id="HDFCLIFE",
        taxonomy_type="insurer_irdai_indas117",
        basis="standalone",
        available_from=date(2025, 4, 18),
    )
    assert ins_bundle.reconciliation.passed is True
    assert all(f.accounting_standard == "irdai_schedule_ii" for f in ins_bundle.financials)
    imap = {(f.statement, f.line_item): f.value_inr_crore for f in ins_bundle.financials}
    assert imap[("policyholder_pl", "net_premium_earned")] == Decimal("68500.0000")
    assert imap[("shareholder_pl", "attributable_pat")] == Decimal("1810.0000")
    assert imap[("kpi", "solvency_ratio")] == Decimal("1.9400")

    # 4. Early-adopter Ind-AS 117 insurer XML detected distinctly from Schedule II
    from fa_rag.ingestion.xbrl_parser import detect_accounting_standard

    indas_ins_xml = ins_xml.replace(
        b"http://www.nseindia.com/xbrl/irdai",
        b"http://www.sebi.gov.in/xbrl/IntegratedFinance_LI_IndAS117/2026-10-14",
    )
    assert detect_accounting_standard(indas_ins_xml, "insurer_irdai_indas117") == "irdai_ind_as_117"
    assert detect_accounting_standard(ins_xml, "insurer_irdai_indas117") == "irdai_schedule_ii"
    assert detect_accounting_standard(bank_xml, "bank_igaap") == "bank_igaap"


def test_reg23_9_rpt_and_reg31_shp_xbrl_parsers() -> None:
    """Verify SEBI Reg-23(9) RPT extraction and Reg-31 SHP + shares_outstanding extraction."""
    rpt_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
                xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/in-capmkt">
      <xbrli:context id="RPT1_D">
        <xbrli:entity><xbrli:identifier scheme="nse">HINDUNILVR</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-capmkt:RPTAxis">in-capmkt:RPT1</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="RPT1_I">
        <xbrli:entity><xbrli:identifier scheme="nse">HINDUNILVR</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-capmkt:RPTAxis">in-capmkt:RPT1</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:unit id="INR_Crores"><xbrli:measure>INR_Crores</xbrli:measure></xbrli:unit>
      <in-capmkt:NameOfCounterparty contextRef="RPT1_D">Unilever PLC</in-capmkt:NameOfCounterparty>
      <in-capmkt:RelationshipOfCounterparty contextRef="RPT1_D">Holding Company / Promoter</in-capmkt:RelationshipOfCounterparty>
      <in-capmkt:TypeOfRelatedPartyTransaction contextRef="RPT1_D">Royalty and Central Services Fee</in-capmkt:TypeOfRelatedPartyTransaction>
      <in-capmkt:ValueOfTransactionDuringTheReportingPeriod contextRef="RPT1_D" unitRef="INR_Crores">945.50</in-capmkt:ValueOfTransactionDuringTheReportingPeriod>
      <in-capmkt:ClosingBalance contextRef="RPT1_I" unitRef="INR_Crores">120.25</in-capmkt:ClosingBalance>
    </xbrli:xbrl>
    """
    assert detect_xbrl_filing_kind(rpt_xml) == "xbrl_reg23_9"
    rpt = parse_reg23_9_rpt_xbrl(rpt_xml, company_id="HINDUNILVR", available_from=date(2025, 10, 25))
    assert len(rpt.transactions) == 1
    tx = rpt.transactions[0]
    assert tx.half_year_period == "H1FY26"
    assert tx.relationship_type == "promoter"
    assert tx.tx_category == "royalty"
    assert tx.value_inr_crore == Decimal("945.5000")
    assert tx.closing_balance_crore == Decimal("120.2500")

    shp_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
                xmlns:in-bse-shp="http://www.bseindia.com/xbrl/shp">
      <xbrli:context id="TOT">
        <xbrli:entity><xbrli:identifier scheme="nse">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-bse-shp:ShareholdingPatternAxis">in-bse-shp:ShareholdingPatternTotal</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="PROM">
        <xbrli:entity><xbrli:identifier scheme="nse">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-bse-shp:ShareholdingPatternAxis">in-bse-shp:PromoterAndPromoterGroup</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="FII">
        <xbrli:entity><xbrli:identifier scheme="nse">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-bse-shp:ShareholdingPatternAxis">in-bse-shp:ForeignPortfolioInvestors</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="DII">
        <xbrli:entity><xbrli:identifier scheme="nse">INFY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-bse-shp:ShareholdingPatternAxis">in-bse-shp:DomesticInstitutionalInvestors</xbrldi:explicitMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-bse-shp:NumberOfShares contextRef="TOT" unitRef="shares">4152000000</in-bse-shp:NumberOfShares>
      <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="PROM" unitRef="pure">14.61</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
      <in-bse-shp:NumberOfShares contextRef="PROM" unitRef="shares">606607200</in-bse-shp:NumberOfShares>
      <in-bse-shp:SharesPledgedOrOtherwiseEncumberedNumberOfShares contextRef="PROM" unitRef="shares">0</in-bse-shp:SharesPledgedOrOtherwiseEncumberedNumberOfShares>
      <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="FII" unitRef="pure">33.20</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
      <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="DII" unitRef="pure">38.10</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
    </xbrli:xbrl>
    """
    assert detect_xbrl_filing_kind(shp_xml) == "xbrl_reg31"
    shp = parse_reg31_shp_xbrl(shp_xml, company_id="INFY", available_from=date(2025, 10, 15))
    assert shp.shareholding is not None
    assert shp.shareholding.quarter == "Q2FY26"
    assert shp.shareholding.promoter_pct == Decimal("14.6100")
    assert shp.shareholding.pledged_pct == Decimal("0.0000")
    assert shp.shareholding.fii_pct == Decimal("33.2000")
    assert shp.shares_outstanding is not None
    assert shp.shares_outstanding.issued_shares_crore == Decimal("415.200000")


def test_bhavcopy_udiff_and_legacy_plus_corporate_actions() -> None:
    """Verify both NSE UDiFF & legacy Bhavcopy CSVs plus strict split vs demerger multiplier math."""
    udiff = (
        "TradDt,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n"
        "2025-03-28,INFY,EQ,1580.0,1605.5,1572.0,1595.25,6500000\n"
        "2025-03-28,INFY,N1,100.0,101.0,99.0,100.5,1000\n"
        "2025-03-28,RANDOMCO,EQ,10.0,11.0,9.0,10.5,500\n"
    )
    rows_u = parse_nse_bhavcopy_csv(udiff, allowed_symbols={"INFY", "TCS"})
    assert len(rows_u) == 1
    assert rows_u[0].company_id == "INFY" and rows_u[0].close == Decimal("1595.25")

    legacy = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY,TIMESTAMP\n"
        "TCS,EQ,3610.0,3650.0,3590.0,3625.50,2100000,28-MAR-2025\n"
    )
    rows_l = parse_nse_bhavcopy_csv(legacy, allowed_symbols={"INFY", "TCS"})
    assert len(rows_l) == 1
    assert rows_l[0].trade_date == date(2025, 3, 28)

    # Corporate actions separation invariants
    split = make_split_action("HDFCBANK", date(2019, 9, 19), new_shares=2, old_shares=1)
    assert split.split_bonus_factor == Decimal("0.50000000") and split.price_adj_multiplier == Decimal("1.0")

    bonus = make_bonus_action("RELIANCE", date(2024, 10, 28), bonus_shares=1, for_every_held=1)
    assert bonus.split_bonus_factor == Decimal("0.50000000") and bonus.price_adj_multiplier == Decimal("1.0")

    demerger = make_demerger_action(
        "RELIANCE",
        date(2023, 7, 20),
        ex_demerger_spos_price=Decimal("2580.00"),
        cum_demerger_close_price=Decimal("2841.85"),
    )
    assert demerger.split_bonus_factor == Decimal("1.0")
    assert Decimal("0.90") < demerger.price_adj_multiplier < Decimal("0.91")

    rights = make_rights_action(
        "RELIANCE",
        date(2020, 5, 13),
        rights_shares=Decimal(1),
        for_every_held=Decimal(15),
        subscription_price=Decimal(1257),
        cum_rights_close_price=Decimal(1460),
    )
    assert Decimal("0.99") < rights.split_bonus_factor < Decimal("1.0")

    div = make_dividend_action("INFY", date(2025, 5, 30), cash_dividend_inr=Decimal("22.00"))
    assert div.split_bonus_factor == Decimal("1.0") and div.price_adj_multiplier == Decimal("1.0")

    # Live NSE corporate-action subject parser
    from fa_rag.ingestion.market_data import parse_nse_corporate_action_row

    a_div = parse_nse_corporate_action_row(
        {"symbol": "RELIANCE", "exDate": "05-Jun-2026", "subject": "Dividend - Rs 6 Per Share"}
    )
    assert a_div is not None and a_div.action_type == "dividend" and a_div.cash_dividend_inr == Decimal(6)
    a_bon = parse_nse_corporate_action_row(
        {"symbol": "RELIANCE", "exDate": "28-Oct-2024", "subject": "Bonus 1:1"}
    )
    assert a_bon is not None and a_bon.action_type == "bonus" and a_bon.split_bonus_factor == Decimal("0.50000000")
    a_spl = parse_nse_corporate_action_row(
        {
            "symbol": "TRENT",
            "exDate": "12-Sep-2016",
            "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share",
        }
    )
    assert a_spl is not None and a_spl.action_type == "split" and a_spl.split_bonus_factor == Decimal("0.10000000")


def test_nse_downloader_deduplicates_revisions_and_parses_dates() -> None:
    """Verify Integrated Filing deduplication keeps revisions and parses NSE broadcast timestamps."""
    from fa_rag.ingestion.nse_downloader import (
        deduplicate_integrated_filings,
        parse_nse_broadcast_date,
    )

    assert parse_nse_broadcast_date("30-Oct-2026 21:32:55") == date(2026, 10, 30)
    assert parse_nse_broadcast_date("21-OCT-2026 16:25:15") == date(2026, 10, 21)

    sample_rows = [
        {
            "symbol": "RELIANCE",
            "qe_Date": "30-SEP-2026",
            "consolidated": "Consolidated",
            "type_Sub": "Original",
            "broadcast_Date": "18-Oct-2026 19:00:00",
            "seq_Id": "100",
            "xbrl": "https://nsearchives.nseindia.in/old.xml",
        },
        {
            "symbol": "RELIANCE",
            "qe_Date": "30-SEP-2026",
            "consolidated": "Consolidated",
            "type_Sub": "Revision",
            "broadcast_Date": "30-Oct-2026 21:32:55",
            "seq_Id": "105",
            "xbrl": "https://nsearchives.nseindia.in/revised.xml",
        },
        {
            "symbol": "RELIANCE",
            "qe_Date": "30-SEP-2026",
            "consolidated": "Non-Consolidated",
            "type_Sub": "Original",
            "broadcast_Date": "18-Oct-2026 19:05:00",
            "seq_Id": "101",
            "xbrl": "https://nsearchives.nseindia.in/standalone.xml",
        },
    ]
    deduped = deduplicate_integrated_filings(sample_rows)
    assert len(deduped) == 2
    urls = {r["xbrl"] for r in deduped}
    assert urls == {
        "https://nsearchives.nseindia.in/revised.xml",
        "https://nsearchives.nseindia.in/standalone.xml",
    }


def test_xbrl_filing_level_percentage_scale_preserves_sub_1pct_nnpa() -> None:
    """
    Filing-level percentage scale detection must NOT multiply 0.41% NNPA into 41%
    when the same filing reports CRAR=19.80 on a 0..100 scale, while still converting
    true 0..1 fractions (CRAR=0.1980, NNPA=0.0041 -> 19.80%, 0.41%).
    """
    pct_0_100_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/bank">
      <xbrli:context id="H1_BS">
        <xbrli:entity><xbrli:identifier scheme="nse">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2025-09-30</xbrli:instant></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-bse-fin:PercentageOfGrossNpa contextRef="H1_BS" unitRef="pure">1.36</in-bse-fin:PercentageOfGrossNpa>
      <in-bse-fin:PercentageOfNetNpa contextRef="H1_BS" unitRef="pure">0.41</in-bse-fin:PercentageOfNetNpa>
      <in-bse-fin:CapitalAdequacyRatio contextRef="H1_BS" unitRef="pure">19.80</in-bse-fin:CapitalAdequacyRatio>
    </xbrli:xbrl>
    """
    b1 = parse_reg33_xbrl(
        pct_0_100_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="standalone",
        available_from=date(2025, 10, 19),
    )
    m1 = {f.line_item: f.value_inr_crore for f in b1.financials}
    assert m1["nnpa_pct"] == Decimal("0.4100")
    assert m1["gnpa_pct"] == Decimal("1.3600")
    assert m1["crar_pct"] == Decimal("19.8000")

    frac_0_1_xml = (
        pct_0_100_xml.replace(b">1.36<", b">0.0136<")
        .replace(b">0.41<", b">0.0041<")
        .replace(b">19.80<", b">0.1980<")
    )
    b2 = parse_reg33_xbrl(
        frac_0_1_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="standalone",
        available_from=date(2025, 10, 19),
    )
    m2 = {f.line_item: f.value_inr_crore for f in b2.financials}
    assert m2["nnpa_pct"] == Decimal("0.4100")
    assert m2["gnpa_pct"] == Decimal("1.3600")
    assert m2["crar_pct"] == Decimal("19.8000")


async def test_nse_downloader_rpt_fetch_and_403_cookie_retry(tmp_path: Path) -> None:
    """Verify NSE 403 WAF cookie warm-up retry and SEBI Reg-23(9) RPT XBRL download + PIT sidecar."""
    import json

    import httpx

    from fa_rag.ingestion.nse_downloader import fetch_symbol_xbrl_filings

    rpt_calls = 0
    warmed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal rpt_calls, warmed
        path = request.url.path
        if path == "/":
            warmed = True
            return httpx.Response(200, text="ok", headers={"Set-Cookie": "nsit=testcookie"})
        if path == "/api/corporate-related-party-transactions":
            rpt_calls += 1
            if rpt_calls == 1:
                return httpx.Response(403, text="Akamai blocked")
            return httpx.Response(
                200,
                json=[
                    {
                        "symbol": "HINDUNILVR",
                        "toDate": "30-SEP-2026",
                        "broadcastDate": "24-Oct-2026 18:15:00",
                        "seqId": "9001",
                        "xbrl": "https://nsearchives.nseindia.in/rpt_hul_h1fy27.xml",
                    }
                ],
            )
        if path == "/rpt_hul_h1fy27.xml":
            return httpx.Response(200, content=b"<xbrli:xbrl><test/></xbrli:xbrl>")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        stats = await fetch_symbol_xbrl_filings(
            "HINDUNILVR",
            output_root=tmp_path,
            limit_integrated=0,
            limit_legacy_reg33=0,
            limit_shp=0,
            limit_rpt=2,
            delay_seconds=0.0,
            client=client,
        )

    assert warmed is True
    assert rpt_calls == 2
    assert stats["downloaded"] == 1
    assert stats["failed"] == 0

    xml_files = list((tmp_path / "HINDUNILVR").glob("*_RPT_*.xml"))
    assert len(xml_files) == 1
    meta = json.loads(xml_files[0].with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["filing_kind"] == "xbrl_reg23_9"
    assert meta["available_from"] == "2026-10-24"


def test_general_insurance_ifgi_reconciliation_and_solvency_normalization() -> None:
    """SEBI General Insurance (`IFGI`, e.g., ICICIGI) must reconcile PBT - ProvisionForTax = PAT,
    derive attributable_net_worth from PaidUpEquityCapital + ReservesAndSurplus (not GI ShareholdersFunds),
    and normalize percentage-scaled SolvencyRatio (`0.0267` -> `2.6700`)."""
    gi_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/2025-01-31/in-capmkt">
      <xbrli:context id="OneD">
        <xbrli:entity><xbrli:identifier scheme="nse">ICICIGI</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:context id="OneI">
        <xbrli:entity><xbrli:identifier scheme="nse">ICICIGI</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-capmkt:GrossPremiumsWritten contextRef="OneD" unitRef="INR">77020900000</in-capmkt:GrossPremiumsWritten>
      <in-capmkt:ProfitOrLossBeforeTax contextRef="OneD" unitRef="INR">12474100000</in-capmkt:ProfitOrLossBeforeTax>
      <in-capmkt:ProvisionForTax contextRef="OneD" unitRef="INR">3010100000</in-capmkt:ProvisionForTax>
      <in-capmkt:ProfitLossAfterTax contextRef="OneD" unitRef="INR">9464000000</in-capmkt:ProfitLossAfterTax>
      <in-capmkt:CombinedRatio contextRef="OneD" unitRef="pure">1.0705</in-capmkt:CombinedRatio>
      <in-capmkt:SolvencyRatio contextRef="OneD" unitRef="pure">0.0275</in-capmkt:SolvencyRatio>
      <in-capmkt:PaidUpEquityCapital contextRef="OneI" unitRef="INR">4996100000</in-capmkt:PaidUpEquityCapital>
      <in-capmkt:ReservesAndSurplus contextRef="OneI" unitRef="INR">175056900000</in-capmkt:ReservesAndSurplus>
      <in-capmkt:ShareholdersFunds contextRef="OneI" unitRef="INR">-5616400000</in-capmkt:ShareholdersFunds>
    </xbrli:xbrl>
    """
    bundle = parse_reg33_xbrl(
        gi_xml.encode("utf-8"),
        company_id="ICICIGI",
        taxonomy_type="insurer_irdai_indas117",
        basis="standalone",
        available_from=date(2026, 10, 19),
    )
    assert bundle.reconciliation.passed is True
    assert any(c.check_name == "insurer_pbt_to_pat" and c.passed for c in bundle.reconciliation.checks)
    by_item = {f.line_item: f.value_inr_crore for f in bundle.financials}
    assert by_item["pbt"] == Decimal("1247.4100")
    assert by_item["tax_expense"] == Decimal("301.0100")
    assert by_item["attributable_pat"] == Decimal("946.4000")
    assert by_item["solvency_ratio"] == Decimal("2.7500")
    assert by_item["attributable_net_worth"] == Decimal("18005.3000")


def test_legacy_in_bse_fin_annual_missing_and_misheadered_contexts() -> None:
    """Legacy 2020-2024 NSE `in-bse-fin` Annual XBRLs either omit `OneD`/`FourD`/`OneI`
    contexts (FY21-FY22) or copy-paste 3M Q4 `startDate` onto 12M `FourD` (FY23-FY24).
    Verify `_parse_contexts` reconciles against `DateOfStartOfReportingPeriod`."""
    legacy_fy21_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:DateOfStartOfReportingPeriod contextRef="FourD">2020-04-01</in-bse-fin:DateOfStartOfReportingPeriod>
      <in-bse-fin:DateOfEndOfReportingPeriod contextRef="FourD">2021-03-31</in-bse-fin:DateOfEndOfReportingPeriod>
      <in-bse-fin:RevenueFromOperations contextRef="FourD" unitRef="INR">1641770000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:OtherIncome contextRef="FourD" unitRef="INR">31340000000</in-bse-fin:OtherIncome>
      <in-bse-fin:Expenses contextRef="FourD" unitRef="INR">1235510000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="FourD" unitRef="INR">437600000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="FourD" unitRef="INR">111980000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="FourD" unitRef="INR">325620000000</in-bse-fin:ProfitLossForPeriod>
    </xbrli:xbrl>
    """
    bundle = parse_reg33_xbrl(
        legacy_fy21_xml.encode("utf-8"),
        company_id="TCS",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2021, 4, 15),
    )
    assert bundle.reconciliation.passed is True
    annual_rev = [
        f for f in bundle.financials if f.period == "FY21" and f.period_type == "annual" and f.line_item == "revenue_from_ops"
    ]
    assert len(annual_rev) == 1
    assert annual_rev[0].value_inr_crore == Decimal("164177.0000")



