"""
Comprehensive Verification Suite for All Technical & Institutional Financial Audit Remediations
(C-1..C-5, H-1..H-6, M-1..M-4, L-1..L-2, and Golden Evaluation Governance Harness).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.config import Settings
from fa_rag.domain.compute import (
    compute_beneish_m_score_for_pair,
    expand_sql_line_items_for_metrics,
    run_compute_stage,
    solve_reverse_dcf_fcf_cagr,
)
from fa_rag.domain.models import (
    CompanyInfo,
    RawIntakeResult,
    ResolvedTurn,
    StructuredAnswer,
)
from fa_rag.domain.verifier import (
    detect_target_price_violation,
    detect_temporal_leak,
    find_bare_financial_quantities,
    verify_and_render_answer,
)
from fa_rag.evals import run_golden_eval_suite
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.ingestion.lecture_ingestor import (
    DEFAULT_PRECHUNKED_LECTURE_DATE,
    ingest_prechunked_lecture_file,
)
from fa_rag.ingestion.market_data import (
    CorporateActionRecord,
    apply_corporate_action_overrides,
    load_corporate_action_overrides,
    parse_nse_bhavcopy_csv,
    parse_nse_corporate_action_row,
)
from fa_rag.ingestion.nse_downloader import compute_effective_pit_date
from fa_rag.ingestion.seed_loader import load_seed_catalog
from fa_rag.ingestion.xbrl_parser import (
    detect_xbrl_filing_kind,
    parse_reg31_shp_xbrl,
    parse_reg33_xbrl,
)
from fa_rag.llm import estimate_gemini_cost_usd, unwrap_structured_output


class _MiniRelianceRepo:
    """Self-contained minimal fake repository for workflow multi-turn & outage tests."""

    def __init__(self) -> None:
        self.traces: list[dict[str, Any]] = []
        self._rel = CompanyInfo(
            company_id="RELIANCE",
            name="Reliance Industries Ltd.",
            nse_symbol="RELIANCE",
            sector="Oil, Gas & Consumable Fuels",
            industry="Integrated Oil & Gas",
            company_type="non_financial",
            taxonomy_type="c_and_i_indas",
            analysis_archetype="conglomerate_sotp",
            default_basis="consolidated",
        )

    async def get_latest_data_version(self) -> tuple[str, str]:
        return ("v2.6.4-test", "hash")

    async def get_alias_lookup_map(self) -> dict[str, str]:
        return {"reliance": "RELIANCE", "ril": "RELIANCE"}

    async def resolve_company_mentions(
        self, mentions: list[str]
    ) -> tuple[list[CompanyInfo], list[str]]:
        out: list[CompanyInfo] = []
        oos: list[str] = []
        for m in mentions:
            if m.strip().lower() in ("reliance", "ril"):
                if self._rel not in out:
                    out.append(self._rel)
            else:
                oos.append(m)
        return out, oos

    async def get_company_coverage(self, company_ids: list[str]) -> dict[str, dict[str, str]]:
        return {cid: {"reg33_core": "available"} for cid in company_ids}

    async def get_financials(
        self,
        company_ids: list[str],
        line_items: list[str],
        *,
        basis_by_company: dict[str, Any],
        as_of: date,
        periods: list[str] | None = None,
        limit_periods_per_company: int = 5,
    ) -> list[dict[str, Any]]:
        if "RELIANCE" not in company_ids or "revenue_from_ops" not in line_items:
            return []
        if periods and "Q2FY27" not in periods:
            return []
        return [
            {
                "company_id": "RELIANCE",
                "period": "Q2FY27",
                "period_type": "quarterly",
                "period_end": date(2026, 9, 30),
                "period_months": 3,
                "basis": basis_by_company.get("RELIANCE", "consolidated"),
                "statement": "pl",
                "line_item": "revenue_from_ops",
                "value": 332861.0,
                "unit": "inr_crore",
                "accounting_standard": "ind_as",
                "source_doc_id": "xbrl:reg33:RELIANCE:consolidated:Q2FY27",
                "available_from": date(2026, 10, 18),
            }
        ]

    async def get_latest_price_and_shares(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, dict[str, Any]]:
        return {}

    async def get_latest_shareholding(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, dict[str, Any]]:
        return {}

    async def screen_nifty50(
        self, line_item: str, *, op: str, threshold: float, as_of: date, period_type: str = "quarterly", limit: int = 15
    ) -> list[dict[str, Any]]:
        return []

    async def search_concepts(
        self, query: str, *, source_filter: str = "all", top_k: int = 5, as_of: date | None = None
    ) -> list[Any]:
        return []

    async def record_query_trace(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)

# =====================================================================
# C-1, C-2, L-1: XBRL PARSER (ALL 4 TAXONOMIES) & FAIL-CLOSED RECON
# =====================================================================


def test_c1_c2_l1_xbrl_4_taxonomies_rpts_leases_segments_audit_and_fail_closed() -> None:
    """Verify expanded C&I/Bank/NBFC/Insurer XBRL extraction, embedded RPTs, leases, audit flags, and fail-closed recon."""
    # 1. C&I Integrated Filing XML with CapEx, Lease Payments, Dimensional Lease Liabilities (with real SEBI typo!),
    #    Segment Description, Embedded RPTs, Modified Audit Opinion, and Consolidated NCI exceptional scaling.
    ci_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl
      xmlns:xbrli="http://www.xbrl.org/2003/instance"
      xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
      xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin"
      xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/2025-01-31/in-capmkt">
      <xbrli:context id="FY26">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:context id="FY26I">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2026-03-31</xbrli:instant></xbrli:period>
      </xbrli:context>
      <xbrli:context id="LeaseNC">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2026-03-31</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:typedMember dimension="in-bse-fin:OtherNoncurrentFinancialLiabilitiesAxis"><in-bse-fin:OtherNoncurrentFinancialLiabilitiesDomain>LeaseNC1</in-bse-fin:OtherNoncurrentFinancialLiabilitiesDomain></xbrldi:typedMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="LeaseC">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2026-03-31</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:typedMember dimension="in-bse-fin:OtherCurrentFinancialLiabilitiesAxis"><in-bse-fin:OtherCurrentFinancialLiabilitiesDomain>LeaseC1</in-bse-fin:OtherCurrentFinancialLiabilitiesDomain></xbrldi:typedMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="Seg1">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period>
        <xbrli:scenario><xbrldi:typedMember dimension="in-bse-fin:BusinessSegmentsAxis"><in-bse-fin:BusinessSegmentsDomain>SegA</in-bse-fin:BusinessSegmentsDomain></xbrldi:typedMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:context id="Rpt1">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-10-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period>
        <xbrli:scenario><xbrldi:typedMember dimension="in-capmkt:RelatedPartyTransactionAxis"><in-capmkt:RelatedPartyTransactionDomain>RPT_1</in-capmkt:RelatedPartyTransactionDomain></xbrldi:typedMember></xbrli:scenario>
      </xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:NatureOfReportStandaloneConsolidated contextRef="FY26">Consolidated</in-bse-fin:NatureOfReportStandaloneConsolidated>
      <in-bse-fin:DeclarationOfUnmodifiedOpinionOrStatementOnImpactOfAuditQualification contextRef="FY26">Qualified Opinion</in-bse-fin:DeclarationOfUnmodifiedOpinionOrStatementOnImpactOfAuditQualification>
      <in-bse-fin:RevenueFromOperations contextRef="FY26" unitRef="INR" decimals="-5">100000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:OtherIncome contextRef="FY26" unitRef="INR" decimals="-5">5000000000</in-bse-fin:OtherIncome>
      <in-bse-fin:Expenses contextRef="FY26" unitRef="INR" decimals="-5">85000000000</in-bse-fin:Expenses>
      <in-bse-fin:ExceptionalItemsBeforeTax contextRef="FY26" unitRef="INR" decimals="-5">-1000000000</in-bse-fin:ExceptionalItemsBeforeTax>
      <in-bse-fin:ProfitBeforeTax contextRef="FY26" unitRef="INR" decimals="-5">19000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="FY26" unitRef="INR" decimals="-5">4750000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="FY26" unitRef="INR" decimals="-5">14250000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ProfitOrLossAttributableToOwnersOfParent contextRef="FY26" unitRef="INR" decimals="-5">11400000000</in-bse-fin:ProfitOrLossAttributableToOwnersOfParent>
      <in-bse-fin:CashFlowsFromUsedInOperatingActivities contextRef="FY26" unitRef="INR" decimals="-5">16000000000</in-bse-fin:CashFlowsFromUsedInOperatingActivities>
      <in-bse-fin:PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities contextRef="FY26" unitRef="INR" decimals="-5">3000000000</in-bse-fin:PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities>
      <in-bse-fin:PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities contextRef="FY26" unitRef="INR" decimals="-5">500000000</in-bse-fin:PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities>
      <in-bse-fin:PaymentsOfLeaseLiabilitiesClassifiedAsFinancingActivities contextRef="FY26" unitRef="INR" decimals="-5">2000000000</in-bse-fin:PaymentsOfLeaseLiabilitiesClassifiedAsFinancingActivities>
      <in-bse-fin:DescriptionOfOtherNoncurrentFinancialLiabilities contextRef="LeaseNC">Lease Liabilties</in-bse-fin:DescriptionOfOtherNoncurrentFinancialLiabilities>
      <in-bse-fin:OtherNoncurrentFinancialLiabilities contextRef="LeaseNC" unitRef="INR" decimals="-5">18000000000</in-bse-fin:OtherNoncurrentFinancialLiabilities>
      <in-bse-fin:DescriptionOfOtherCurrentFinancialLiabilities contextRef="LeaseC">Lease liabilities</in-bse-fin:DescriptionOfOtherCurrentFinancialLiabilities>
      <in-bse-fin:OtherCurrentFinancialLiabilities contextRef="LeaseC" unitRef="INR" decimals="-5">2000000000</in-bse-fin:OtherCurrentFinancialLiabilities>
      <in-bse-fin:DescriptionOfReportableSegment contextRef="Seg1">Westside &amp; Zudio Retail</in-bse-fin:DescriptionOfReportableSegment>
      <in-bse-fin:SegmentRevenueFromOperations contextRef="Seg1" unitRef="INR" decimals="-5">98000000000</in-bse-fin:SegmentRevenueFromOperations>
      <in-capmkt:NameOfTheCounterparty contextRef="Rpt1">Tata Sons Pvt Ltd</in-capmkt:NameOfTheCounterparty>
      <in-capmkt:RelationshipOfTheCounterpartyWithTheListedEntityOrItsSubsidiary contextRef="Rpt1">Promoter</in-capmkt:RelationshipOfTheCounterpartyWithTheListedEntityOrItsSubsidiary>
      <in-capmkt:TypeOfRelatedPartyTransaction contextRef="Rpt1">Brand Royalty</in-capmkt:TypeOfRelatedPartyTransaction>
      <in-capmkt:ValueOfTransactionDuringTheReportingPeriod contextRef="Rpt1" unitRef="INR" decimals="-5">1500000000</in-capmkt:ValueOfTransactionDuringTheReportingPeriod>
    </xbrli:xbrl>"""

    # Must classify as Reg-33 (NOT Reg-23(9)) even though RPTs are embedded!
    assert detect_xbrl_filing_kind(ci_xml) == "xbrl_reg33"
    b_ci = parse_reg33_xbrl(
        ci_xml,
        company_id="TRENT",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2026, 5, 10),
    )
    fin_map = {r.line_item: r.value_inr_crore for r in b_ci.financials}
    assert fin_map["capex"] == Decimal("-350.0000")
    assert fin_map["lease_payments"] == Decimal("200.0000")
    assert fin_map["lease_liabilities"] == Decimal("2000.0000")
    # Consolidated attributable_pat / pat = 1140 / 1425 = 0.80 -> exceptional -100 * (1 - 0.25) * 0.80 = -60 -> adj_pat = 1140 + 60 = 1200
    assert fin_map["adjusted_attributable_pat"] == Decimal("1200.0000")
    assert len(b_ci.rpts) == 1 and b_ci.rpts[0].tx_category == "royalty" and b_ci.rpts[0].value_inr_crore == Decimal("150.0000")
    assert len(b_ci.segments) == 1 and b_ci.segments[0].segment_name == "Westside & Zudio Retail"
    assert len(b_ci.audit_events) == 1 and b_ci.audit_events[0].category == "forensic_audit"
    assert b_ci.reconciliation.passed is True

    # 2. Bank CET1 + AT1 -> derived Tier-1 CRAR + HDFCBANK 100% public SHP -> promoter_pct == 0.0
    bank_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="Q2"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <in-bse-fin:InterestEarned contextRef="Q2" unitRef="INR">800000000000</in-bse-fin:InterestEarned>
      <in-bse-fin:InterestExpended contextRef="Q2" unitRef="INR">450000000000</in-bse-fin:InterestExpended>
      <in-bse-fin:OtherIncome contextRef="Q2" unitRef="INR">100000000000</in-bse-fin:OtherIncome>
      <in-bse-fin:OperatingExpenses contextRef="Q2" unitRef="INR">180000000000</in-bse-fin:OperatingExpenses>
      <in-bse-fin:OperatingProfitBeforeProvisionsAndContingencies contextRef="Q2" unitRef="INR">270000000000</in-bse-fin:OperatingProfitBeforeProvisionsAndContingencies>
      <in-bse-fin:ProvisionsAndContingencies contextRef="Q2" unitRef="INR">30000000000</in-bse-fin:ProvisionsAndContingencies>
      <in-bse-fin:ProfitBeforeExtraordinaryItemsAndTax contextRef="Q2" unitRef="INR">240000000000</in-bse-fin:ProfitBeforeExtraordinaryItemsAndTax>
      <in-bse-fin:TaxExpense contextRef="Q2" unitRef="INR">60000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="Q2" unitRef="INR">180000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:CET1Ratio contextRef="Q2" unitRef="pure">0.1680</in-bse-fin:CET1Ratio>
      <in-bse-fin:AdditionalTier1Ratio contextRef="Q2" unitRef="pure">0.0080</in-bse-fin:AdditionalTier1Ratio>
    </xbrli:xbrl>"""
    b_bank = parse_reg33_xbrl(
        bank_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="standalone",
        available_from=date(2026, 10, 18),
    )
    bmap = {r.line_item: r.value_inr_crore for r in b_bank.financials}
    assert bmap["cet1_ratio_pct"] == Decimal("16.8000")
    assert bmap["tier1_crar_pct"] == Decimal("17.6000")
    assert b_bank.reconciliation.passed is True

    shp_public_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" xmlns:in-bse-shp="http://www.bseindia.com/xbrl/shp">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:instant>2026-09-30</xbrli:instant></xbrli:period>
        <xbrli:scenario><xbrldi:explicitMember dimension="in-bse-shp:CategoryOfShareholderAxis">in-bse-shp:PublicShareholdingMember</xbrldi:explicitMember></xbrli:scenario></xbrli:context>
      <xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
      <xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
      <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="C1" unitRef="pure">100.00</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
      <in-bse-shp:NumberOfShares contextRef="C1" unitRef="shares">7630000000</in-bse-shp:NumberOfShares>
    </xbrli:xbrl>"""
    shp_bundle = parse_reg31_shp_xbrl(shp_public_xml, company_id="HDFCBANK", available_from=date(2026, 10, 20))
    assert shp_bundle.shareholding is not None
    assert shp_bundle.shareholding.promoter_pct == Decimal("0.0000")
    assert shp_bundle.shareholding.pledged_pct == Decimal("0.0000")

    # 3. Insurer IRDAI Shareholders' PBT - ProvisionsForTaxes == PAT
    ins_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/2025-01-31/in-capmkt">
      <xbrli:context id="Q2"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">HDFCLIFE</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-capmkt:ProfitLossBeforeTax contextRef="Q2" unitRef="INR">6000000000</in-capmkt:ProfitLossBeforeTax>
      <in-capmkt:ProvisionsForTaxes contextRef="Q2" unitRef="INR">800000000</in-capmkt:ProvisionsForTaxes>
      <in-capmkt:ProfitLossAfterTaxBeforeExtraordinaryItems contextRef="Q2" unitRef="INR">5200000000</in-capmkt:ProfitLossAfterTaxBeforeExtraordinaryItems>
    </xbrli:xbrl>"""
    b_ins = parse_reg33_xbrl(
        ins_xml,
        company_id="HDFCLIFE",
        taxonomy_type="insurer_irdai_indas117",
        basis="standalone",
        available_from=date(2026, 10, 19),
    )
    assert b_ins.reconciliation.passed is True

    # 4. C-2 Fail-closed reconciliation: empty XML and P&L-with-zero-identities MUST fail!
    empty_xml = b'<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"/>'
    b_empty = parse_reg33_xbrl(
        empty_xml,
        company_id="TRENT",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2026, 5, 10),
    )
    assert b_empty.reconciliation.passed is False

    vacuous_pl_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="Q2"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TRENT</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="Q2" unitRef="INR">1000000000</in-bse-fin:RevenueFromOperations>
    </xbrli:xbrl>"""
    b_vac = parse_reg33_xbrl(
        vacuous_pl_xml,
        company_id="TRENT",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2026, 5, 10),
    )
    rec_vac = b_vac.reconciliation
    assert rec_vac.passed is False and any(
        "missing_mandatory_identity_inputs" in r.lower() for r in rec_vac.quarantined_reasons
    )


# =====================================================================
# C-4: TRUTH VERIFIER HARDENING (UNITLESS, TARGET PRICE, INTRA-FY, BEAR STRIP)
# =====================================================================


def test_c4_verifier_unitless_target_price_intra_fy_and_bear_case_strip() -> None:
    """Verify unitless financial detection, Target Price block, intra-FY leak, and Bear-Case stripping."""
    # Unitless financial numbers caught; statutory codes pass
    assert find_bare_financial_quantities("Trades at P/E of 28 with solvency ratio of 1.9.") != []
    assert find_bare_financial_quantities("Cycle stood at 42 days and EPS was 64.85 per share.") != []
    assert find_bare_financial_quantities("Beneish M-Score was -1.45 on 45,000 debt.") != []
    assert find_bare_financial_quantities("Under SEBI Reg 23(9), Schedule XII, Tier-1 CET1, Ind-AS 116 applied.") == []

    # Target price prohibition on live company turns (exempt on pure concept turns / explicit disclaimer)
    assert detect_target_price_violation("Our 12-month target price is {{f:1}}.", company_ids=["TCS"]) != []
    assert detect_target_price_violation("We provide Reverse-DCF ranges without a target price.", company_ids=["TCS"]) == []
    assert detect_target_price_violation("A target price represents an analyst estimate.", company_ids=[]) == []

    # Exact Indian period_end intra-FY temporal leak on 2025-04-05
    assert detect_temporal_leak(["FY25 and Q4FY25 ended cleanly."], as_of=date(2025, 4, 5)) == []
    leaks_fy26 = detect_temporal_leak(["In FY26, Q1FY26 and H1FY26 expanded."], as_of=date(2025, 4, 5))
    assert len(leaks_fy26) == 3

    # Bear-Case & Thesis-Breaker temporal leaks MUST be stripped from final_response!
    comp = run_compute_stage(
        lane="lookup",
        resolved=ResolvedTurn(standalone_query="INFY PAT", intent="metric", company_ids=["INFY"]),
        as_of=date(2025, 4, 5),
        data_version="v2.6",
        turn_no=1,
        financial_rows=[
            {"company_id": "INFY", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 26233.0, "unit": "inr_crore", "available_from": date(2024, 4, 20)}
        ],
        market_data={},
        shareholding_data={},
        concept_passages=[],
    )
    draft = StructuredAnswer(
        risks_and_bear_case=["Q1FY26 revenue slowdown could hurt margins."],
        thesis_breaker="FY26 guidance cut below expectations.",
        sentences=["Infosys FY24 PAT was {{f:1}}."],
    )
    rep, rendered = verify_and_render_answer(
        draft=draft, compute=comp, passages=[], as_of=date(2025, 4, 5), company_ids=["INFY"]
    )
    assert rep.passed is False
    assert rep.temporal_leak_detected is True
    assert rep.stripped_count == 2
    assert "Q1FY26" not in rendered
    assert "FY26 guidance" not in rendered


# =====================================================================
# C-5 & M-4: CORPORATE ACTIONS (SPOS, RIGHTS, DILATION), BHAVCOPY DEDUP & MIGRATION
# =====================================================================


def test_c5_m4_corporate_actions_bhavcopy_dedup_and_migration_004() -> None:
    """Verify SPOS demerger/TERP rights overrides, EQ>BE Bhavcopy dedup, and migration 004 DDL."""
    csv_text = (
        "TckrSymb,SctySrs,TradDt,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal\n"
        "RELIANCE,BE,2026-11-27,1380,1390,1370,1385,1000,1385000\n"
        "RELIANCE,EQ,2026-11-27,1381,1395,1375,1382.60,5000000,6913000000\n"
        "TRENT,BE,2026-11-27,6200,6250,6150,6210,20000,124200000\n"
    )
    recs = parse_nse_bhavcopy_csv(csv_text, allowed_symbols={"RELIANCE", "TRENT"})
    by_sym = {r.company_id: r for r in recs}
    assert by_sym["RELIANCE"].series == "EQ"
    assert by_sym["RELIANCE"].close == Decimal("1382.6000")
    assert by_sym["RELIANCE"].turnover_inr_crore == Decimal("691.3000")
    assert by_sym["TRENT"].series == "BE"

    # Uncurated rights issue parsing stays neutral (`1.0`) until audited TERP override is applied ([HIGH-06])
    rights_rec = parse_nse_corporate_action_row(
        {"symbol": "BHARTIARTL", "exDate": "27-Sep-2021", "subject": "Rights 1:14 @ Premium Rs 530"}
    )
    assert rights_rec is not None and rights_rec.action_type == "rights"
    assert rights_rec.shares_dilation_factor == Decimal("1.0")
    merged_rights = apply_corporate_action_overrides([rights_rec], allowed_symbols={"BHARTIARTL"})
    bharti_rights = next(a for a in merged_rights if a.company_id == "BHARTIARTL" and a.action_type == "rights")
    assert bharti_rights.shares_dilation_factor > Decimal("1.0")
    assert bharti_rights.split_bonus_factor < Decimal("1.0")

    # Curated SPOS demerger overrides replace 1.0 placeholder while keeping shares_dilation_factor == 1.0
    overrides = load_corporate_action_overrides()
    assert len(overrides) >= 4
    raw_demerger = CorporateActionRecord(
        company_id="ITC",
        ex_date=date(2025, 1, 6),
        action_type="demerger",
        ratio_num=Decimal(1),
        ratio_den=Decimal(1),
        price_adj_multiplier=Decimal("1.0"),
        shares_dilation_factor=Decimal("1.0"),
    )
    merged = apply_corporate_action_overrides([raw_demerger], allowed_symbols={"ITC"})
    itc_dem = next(a for a in merged if a.company_id == "ITC" and a.action_type == "demerger")
    assert itc_dem.price_adj_multiplier < Decimal("1.0")
    assert itc_dem.shares_dilation_factor == Decimal("1.0")  # Demergers NEVER scale shares!

    # Migration 004 DDL contains HNSW index, schema_migrations, is_active, dilation, broadcast_timestamp, fa_rag_ro
    ddl = Path("db/migrations/004_audit_remediation.sql").read_text(encoding="utf-8")
    for token in (
        "schema_migrations",
        "idx_chunk_emb_hnsw",
        "is_active",
        "shares_dilation_factor",
        "broadcast_timestamp",
        "capital_gains_tax",
        "fa_rag_ro",
    ):
        assert token in ddl


# =====================================================================
# H-1, H-2, C-3: COMPUTE MATH FIXES + INSTITUTIONAL ENGINES
# =====================================================================


def test_h1_h2_c3_compute_math_fixes_and_institutional_engines() -> None:
    """Verify stale P/E guard, 6M->12M Pre-Ind-AS 116 pairing, 2-pt avg ROIC+NCI, Reverse-DCF, Beneish, and BE alert."""
    trent = CompanyInfo(
        company_id="TRENT",
        name="Trent Ltd.",
        nse_symbol="TRENT",
        sector="Consumer Services",
        industry="Retailing",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="lease_heavy",
        default_basis="consolidated",
    )
    # C-3: report lane expands full SQL line items even when target_metrics is empty!
    rep_items = expand_sql_line_items_for_metrics([], {"TRENT": trent}, lane="report")
    assert {"lease_liabilities", "lease_payments", "minority_interest", "net_ppe", "trade_receivables"} <= set(rep_items)

    # 1. Stale historical FY22 P/E guard on 2026 spot market cap
    stale_comp = run_compute_stage(
        lane="lookup",
        resolved=ResolvedTurn(
            standalone_query="Trent FY22 P/E",
            intent="metric",
            company_ids=["TRENT"],
            companies={"TRENT": trent},
            resolved_periods=["FY22"],
            basis_by_company={"TRENT": "consolidated"},
            normalized_metrics=["pe_ttm", "pb_ratio"],
        ),
        as_of=date(2026, 11, 29),
        data_version="v2.6",
        turn_no=1,
        financial_rows=[
            {"company_id": "TRENT", "period": "FY22", "period_type": "annual", "period_end": date(2022, 3, 31), "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 100.0, "unit": "inr_crore", "available_from": date(2022, 5, 1)},
            {"company_id": "TRENT", "period": "FY22", "period_type": "annual", "period_end": date(2022, 3, 31), "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 2000.0, "unit": "inr_crore", "available_from": date(2022, 5, 1)},
        ],
        market_data={"TRENT": {"trade_date": date(2026, 11, 27), "adj_close": 6200.0, "adjusted_shares_crore": 35.55, "series": "BE"}},
        shareholding_data={},
        concept_passages=[],
    )
    assert not any(f.metric in ("pe_ttm", "pb_ratio") for f in stale_comp.facts)
    assert any("Valuation Alignment Guard" in w for w in stale_comp.methodology_warnings)
    assert any("Surveillance Alert" in w and "BE" in w for w in stale_comp.methodology_warnings)

    # 2. H-1: 6M H1FY27 lease payments annualized to 12M for Pre-Ind-AS 116 EV/EBITDA + 2-pt avg Capital with NCI
    paired_comp = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Analyze Trent",
            intent="report",
            company_ids=["TRENT"],
            companies={"TRENT": trent},
            basis_by_company={"TRENT": "consolidated"},
            normalized_metrics=["ev_to_ebitda_pre_ind_as_116", "roce_ebit"],
        ),
        as_of=date(2026, 11, 29),
        data_version="v2.6",
        turn_no=1,
        financial_rows=[
            # FY26 (12M): EBITDA=3000, EBIT=2000, NW=6000, NCI=1000, Debt=3000 -> CE_26 = 10,000
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 3000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 2000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 6000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "minority_interest", "value": 1000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 3000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            {"company_id": "TRENT", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "lease_liabilities", "value": 2000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
            # FY25 BS: NW=4000, NCI=1000, Debt=1000 -> CE_25 = 6,000 -> Avg CE = (10,000 + 6,000)/2 = 8,000 -> ROCE = 2000 / 8000 = 25.00%
            {"company_id": "TRENT", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 4000.0, "unit": "inr_crore", "available_from": date(2025, 5, 1)},
            {"company_id": "TRENT", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "minority_interest", "value": 1000.0, "unit": "inr_crore", "available_from": date(2025, 5, 1)},
            {"company_id": "TRENT", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 1000.0, "unit": "inr_crore", "available_from": date(2025, 5, 1)},
            # H1FY27 6M lease payments = 500 Cr -> annualized to 1,000 Cr!
            {"company_id": "TRENT", "period": "H1FY27", "period_type": "half_yearly", "period_end": date(2026, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "cf", "line_item": "lease_payments", "value": -500.0, "unit": "inr_crore", "available_from": date(2026, 10, 25)},
        ],
        market_data={"TRENT": {"trade_date": date(2026, 11, 27), "adj_close": 1000.0, "adjusted_shares_crore": 30.0}},  # MCap = 30,000
        shareholding_data={},
        concept_passages=[],
    )
    facts_by_m = {f.metric: f for f in paired_comp.facts}
    # ROCE = 2000 / 8000 = 25.00%
    assert facts_by_m["roce_ebit"].value == 25.0
    # Pre-Ind-AS EV = 30,000 + 3,000 + 1,000 - 2,000 = 32,000; Pre-Ind-AS EBITDA = 3,000 - (500 * 2) = 2,000 -> 16.00x!
    assert facts_by_m["ev_to_ebitda_pre_ind_as_116"].value == 16.0
    assert any("Annualized" in w and "lease cash outflows" in w for w in paired_comp.methodology_warnings)

    # 3. Direct mathematical verification of Reverse-DCF & Beneish M-Score
    g_impl = solve_reverse_dcf_fcf_cagr(
        enterprise_value_cr=200000.0,
        base_fcf_cr=10000.0,
        wacc_pct=11.0,
        terminal_growth_pct=5.0,
    )
    assert g_impl is not None and 5.0 < g_impl < 25.0
    m_score = compute_beneish_m_score_for_pair(
        {"revenue_from_ops": 110.0, "trade_receivables": 22.0, "cost_of_materials": 55.0, "cash_and_cash_equivalents": 15.0, "inventories": 13.0, "net_ppe": 30.0, "total_assets": 100.0, "depreciation": 5.0, "other_expenses": 15.0, "total_debt_incl_leases": 20.0, "current_liabilities": 20.0, "attributable_pat": 12.0, "cfo": 14.0},
        {"revenue_from_ops": 100.0, "trade_receivables": 20.0, "cost_of_materials": 50.0, "cash_and_cash_equivalents": 13.0, "inventories": 12.0, "net_ppe": 28.0, "total_assets": 92.0, "depreciation": 4.8, "other_expenses": 14.0, "total_debt_incl_leases": 19.0, "current_liabilities": 18.0, "attributable_pat": 10.0, "cfo": 11.0},
    )
    assert m_score is not None and m_score < -1.78


# =====================================================================
# H-4, H-5, H-6: SEED SURVIVORSHIP, POST-15:30 IST PIT, CGT 2024 SEAM, LECTURE DATE
# =====================================================================


def test_h4_h5_h6_seed_survivorship_ist_pit_cgt_seam_and_lecture_date(tmp_path: Path) -> None:
    """Verify survivorship-bias seed catalog, IST 15:30 PIT cutoff, CGT 2024 seam, and pre-2020 lecture date."""
    catalog = load_seed_catalog()
    active_n50 = [c for c in catalog.companies if c.status == "active_nifty50"]
    peer_subs = [c for c in catalog.companies if c.status == "peer_only"]
    former_n50 = [c for c in catalog.companies if c.status == "former_nifty50"]
    assert len(active_n50) == 50
    assert len(peer_subs) >= 7
    assert len(former_n50) >= 3
    assert len(catalog.index_membership_history) >= 8
    assert any(h.company_id == "LTIM" and h.effective_to is not None for h in catalog.index_membership_history)
    assert any(h.company_id == "ETERNAL" and h.effective_from == date(2025, 3, 28) for h in catalog.index_membership_history)
    assert all(h.subsidiary_company_id is not None for h in catalog.entity_holdings if h.listed_nse_symbol)

    # Post-15:30 IST Friday shifts to Monday; 14:30 IST stays same day; Saturday shifts to Monday
    assert compute_effective_pit_date("30-Oct-2026 16:15:00", date(2026, 10, 30))[0] == date(2026, 11, 2)  # Friday post-close -> Monday
    assert compute_effective_pit_date("30-Oct-2026 14:30:00", date(2026, 10, 30))[0] == date(2026, 10, 30)  # Friday intraday -> Friday
    assert compute_effective_pit_date("31-Oct-2026 11:00:00", date(2026, 10, 31))[0] == date(2026, 11, 2)  # Saturday -> Monday

    # Capital gains tax July 23, 2024 seam present in methodology_seams.yaml
    seams_yaml = yaml.safe_load(Path("config/methodology_seams.yaml").read_text(encoding="utf-8"))
    assert any(s["seam_id"] == "india_capital_gains_tax_2024" and s["domain"] == "capital_gains_tax" for s in seams_yaml["seams"])

    # Pre-2020 lectures default to 2019-10-01 (never `date.today()`)
    sample_jsonl = tmp_path / "lec.jsonl"
    sample_jsonl.write_text(
        '{"chunk_id": "fa_lecture01_01", "lecture_no": 1, "lecture_title": "Intro", "section": "Basics", "text": "Dividend taxation example"}\n',
        encoding="utf-8",
    )
    bundles = ingest_prechunked_lecture_file(sample_jsonl)
    assert bundles[0][0].published_on == DEFAULT_PRECHUNKED_LECTURE_DATE


# =====================================================================
# H-3, M-2, M-3: MULTI-TURN CONTEXT, CONFIG GA MODELS, ANSWER FALLBACK, TELEMETRY & GOLDEN EVAL
# =====================================================================


@pytest.mark.asyncio
async def test_h3_m2_m3_multiturn_resilience_telemetry_and_golden_eval() -> None:
    """Verify GA Gemini defaults, multi-turn clarification carryover, Answer LLM retry & outage fallback, telemetry, and golden eval suite."""
    # M-2: Default 3-provider model IDs
    s = Settings(_env_file=None)
    assert s.gemini_fast_model == "gemini-3.8-flash"
    assert s.gemini_pro_model == "gemini-3.8-flash"
    assert s.tokenharbor_fast_model == "mimo-v2.6-flash:free"
    assert s.opencode_fast_model == "deepseek-v4.1-flash"

    # M-3: `unwrap_structured_output` extracts token usage & cost cleanly
    raw_msg = AIMessage(
        content="{}",
        usage_metadata={
            "input_tokens": 2000,
            "output_tokens": 400,
            "total_tokens": 2400,
            "input_token_details": {"cache_read": 1000, "cache_creation": 200},
        },
    )
    parsed_ans, usage = unwrap_structured_output(
        {"raw": raw_msg, "parsed": StructuredAnswer(sentences=["Ok."]), "parsing_error": None},
        StructuredAnswer,
    )
    assert parsed_ans.sentences == ["Ok."]
    assert usage["cache_read_tokens"] == 1000
    assert estimate_gemini_cost_usd("gemini-2.5-pro", usage) > 0.0

    # H-3: Multi-turn clarification resume carries prior metrics/periods & sends context to coupled_intake
    seen_intake_prompts: list[str] = []

    def multi_intake(msgs: Any) -> RawIntakeResult:
        prompt = str(msgs[-1].content)
        seen_intake_prompts.append(prompt)
        if "Reliance" in prompt:
            return RawIntakeResult(
                standalone_query="Reliance Q2FY27 revenue",
                intent="metric",
                raw_company_mentions=["Reliance"],
                raw_metrics=[],  # Omit metric intentionally to verify deterministic carryover!
            )
        return RawIntakeResult(
            standalone_query="What is Q2FY27 revenue?",
            intent="metric",
            raw_metrics=["revenue"],
            raw_period_phrases=["Q2FY27"],
        )

    repo = _MiniRelianceRepo()
    g_mt = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(multi_intake),
        answer_runnable=RunnableLambda(
            lambda _: {
                "raw": raw_msg,
                "parsed": StructuredAnswer(sentences=["Reliance revenue was {{f:1}}."], citations=["NSE Reg-33 XBRL"]),
                "parsing_error": None,
            }
        ),
        checkpointer=InMemorySaver(),
    )
    cfg = {"configurable": {"thread_id": "t-multiturn-carry"}, "recursion_limit": 25}
    r1 = await g_mt.ainvoke(
        {"user_query": "What is Q2FY27 revenue?", "as_of_date": date(2026, 11, 29), "messages": [HumanMessage(content="What is Q2FY27 revenue?")]},
        config=cfg,
    )
    assert r1["lane"] == "clarify"
    r2 = await g_mt.ainvoke(
        {"user_query": "Reliance", "as_of_date": date(2026, 11, 29), "messages": [HumanMessage(content="Reliance")]},
        config=cfg,
    )
    assert r2["lane"] == "lookup"
    assert "Active metrics: ['revenue_from_ops']" in seen_intake_prompts[-1]
    assert "Pending clarification prompt:" in seen_intake_prompts[-1]
    assert r2["basis"] == "consolidated"
    assert "₹3,32,861.00 Cr" in r2["final_response"]
    # Telemetry populated with honest provider cost (>= 0 for local/self-hosted models), cache_read_tokens, and tool_calls!
    last_trace = repo.traces[-1]
    assert last_trace["cache_read_tokens"] == 1000
    assert last_trace["token_cost_usd"] is not None and last_trace["token_cost_usd"] >= 0.0
    assert len(last_trace["tool_calls"]) >= 1

    # M-2: Answer LLM transient 503 retries once; persistent error gracefully falls back to verified SQL tables!
    err_503 = httpx.HTTPStatusError(
        "503 Service Unavailable",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(503),
    )
    attempts = 0

    def always_503(_: Any) -> StructuredAnswer:
        nonlocal attempts
        attempts += 1
        raise err_503

    repo_fb = _MiniRelianceRepo()
    g_fb = build_phase1_graph(
        repo=repo_fb,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Reliance Q2FY27 revenue",
                intent="metric",
                raw_company_mentions=["Reliance"],
                raw_metrics=["revenue"],
            )
        ),
        answer_runnable=RunnableLambda(always_503),
        checkpointer=InMemorySaver(),
    )
    r_fb = await g_fb.ainvoke(
        {"user_query": "Reliance Q2FY27 revenue", "as_of_date": date(2026, 11, 29)},
        config={"configurable": {"thread_id": "t-ans-fallback"}, "recursion_limit": 25},
    )
    assert attempts == 2  # 1 initial + 1 transient 503 retry
    assert r_fb["error_code"] == "answer_llm_fallback"
    assert "Answer Synthesis Unavailable" in r_fb["final_response"]
    assert "₹3,32,861.00 Cr" in r_fb["final_response"]
    assert repo_fb.traces[-1]["error_code"] == "answer_llm_fallback"

    # Evaluation & Governance Roadmap: full offline golden evaluation suite passes 100%!
    eval_report = await run_golden_eval_suite()
    assert eval_report["schema_errors"] == []
    assert eval_report["total"] >= 15
    assert eval_report["failed"] == 0, f"Golden eval failures: {[r for r in eval_report['results'] if not r['passed']]}"
