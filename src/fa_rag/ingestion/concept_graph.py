"""
Structured Concept Knowledge Graph Builder (`concept_edges`, Spec v2.6 §4.2 & §5).

Populates PostgreSQL `concept_edges (source, relation, target, source_doc_id, chapter_no)`
strictly referencing verified `documents.doc_id` rows from Zerodha Varsity
(`varsity_chapter`) and Custom Lectures (`lecture_text`).
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from fa_rag.config import settings


@dataclass(frozen=True)
class ConceptEdgeRecord:
    """Single directed fundamental-analysis concept relationship grounded in a corpus doc."""

    source: str
    relation: str
    target: str
    source_doc_id: str
    chapter_no: int | None = None


# Curated institutional Indian fundamental analysis concept graph mapped strictly to
# ingested Zerodha Varsity FA/Sector Analysis chapters and Custom Lecture doc_ids.
CANONICAL_CONCEPT_EDGES: tuple[ConceptEdgeRecord, ...] = (
    # Core Financial Statements & Annual Report Reading
    ConceptEdgeRecord("Annual Report", "contains", "MD&A", "varsity:fundamental-analysis:03:read-annual-report-company", 3),
    ConceptEdgeRecord("Annual Report", "contains", "Independent Auditor Report", "varsity:fundamental-analysis:03:read-annual-report-company", 3),
    ConceptEdgeRecord("Independent Auditor Report", "includes", "CARO 2020 Disclosures", "lecture:fa-course-03", None),
    ConceptEdgeRecord("P&L Statement", "reports", "Revenue From Operations", "varsity:fundamental-analysis:04:understanding-pl-statement-part1", 4),
    ConceptEdgeRecord("P&L Statement", "reports", "EBITDA", "varsity:fundamental-analysis:05:understanding-pl-statement-part2", 5),
    ConceptEdgeRecord("P&L Statement", "reports", "PAT", "varsity:fundamental-analysis:05:understanding-pl-statement-part2", 5),
    ConceptEdgeRecord("Balance Sheet", "links_to", "P&L Statement", "varsity:fundamental-analysis:06:understanding-balance-sheet-statement-part-1", 6),
    ConceptEdgeRecord("Balance Sheet", "reports", "Shareholders Equity", "varsity:fundamental-analysis:06:understanding-balance-sheet-statement-part-1", 6),
    ConceptEdgeRecord("Balance Sheet", "reports", "Total Borrowings", "varsity:fundamental-analysis:07:understanding-balance-sheet-statement-part-2", 7),
    ConceptEdgeRecord("Balance Sheet", "reports", "Working Capital", "lecture:fa-course-04", None),
    ConceptEdgeRecord("Cash Flow Statement", "validates", "PAT", "varsity:fundamental-analysis:08:cash-flow-statement", 8),
    ConceptEdgeRecord("Operating Cash Flow", "minus_capex_equals", "Free Cash Flow", "varsity:fundamental-analysis:08:cash-flow-statement", 8),
    ConceptEdgeRecord("Operating Cash Flow", "validates", "Earnings Quality", "lecture:fa-course-06", None),
    # Profitability, Return Ratios & DuPont
    ConceptEdgeRecord("ROE", "decomposed_by", "DuPont Analysis", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("DuPont Analysis", "multiplies", "Net Profit Margin", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("DuPont Analysis", "multiplies", "Asset Turnover", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("DuPont Analysis", "multiplies", "Financial Leverage", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("ROCE", "contrasts_with", "ROE", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("ROCE", "uses", "Operating EBIT", "varsity:fundamental-analysis:09:financial-ratio-analysis", 9),
    ConceptEdgeRecord("ROCE", "uses", "Capital Employed", "lecture:fa-course-07", None),
    ConceptEdgeRecord("ROIC", "compared_against", "WACC", "varsity:fundamental-analysis:14:dcf-primer", 14),
    # Leverage, Solvency & Efficiency
    ConceptEdgeRecord("Debt to Equity", "measures", "Financial Leverage", "varsity:fundamental-analysis:10:financial-ratios-part-2", 10),
    ConceptEdgeRecord("Interest Coverage Ratio", "measures", "Debt Servicing Safety", "varsity:fundamental-analysis:10:financial-ratios-part-2", 10),
    ConceptEdgeRecord("Debt to Equity", "requires_caution_for", "Banks and NBFCs", "lecture:fa-course-05", None),
    ConceptEdgeRecord("Cash Conversion Cycle", "measures", "Working Capital Efficiency", "varsity:fundamental-analysis:10:financial-ratios-part-2", 10),
    ConceptEdgeRecord("Inventory Turnover", "drives", "Cash Conversion Cycle", "lecture:fa-course-08", None),
    ConceptEdgeRecord("Receivables Days", "detects", "Channel Stuffing Risk", "varsity:fundamental-analysis:10:financial-ratios-part-2", 10),
    # Valuation Multiples & DCF
    ConceptEdgeRecord("P/E Ratio", "uses", "EPS", "varsity:fundamental-analysis:11:financial-ratios-part-3", 11),
    ConceptEdgeRecord("P/B Ratio", "uses", "Book Value Per Share", "varsity:fundamental-analysis:11:financial-ratios-part-3", 11),
    ConceptEdgeRecord("EV/EBITDA", "neutralizes", "Capital Structure Differences", "lecture:fa-course-09", None),
    ConceptEdgeRecord("EV/EBITDA", "requires_adjustment_for", "Ind-AS 116 Lease Liabilities", "lecture:fa-course-09", None),
    ConceptEdgeRecord("Free Cash Flow", "drives", "DCF Valuation", "varsity:fundamental-analysis:14:dcf-primer", 14),
    ConceptEdgeRecord("DCF Valuation", "sensitive_to", "Terminal Growth Rate", "varsity:fundamental-analysis:14:dcf-primer", 14),
    ConceptEdgeRecord("DCF Valuation", "requires", "Margin of Safety", "varsity:fundamental-analysis:15:equity-research-part-2", 15),
    ConceptEdgeRecord("Investment Due Diligence", "checks", "Corporate Governance", "varsity:fundamental-analysis:12:investment-due-diligence", 12),
    ConceptEdgeRecord("Economic Moat", "sustains", "ROIC", "varsity:fundamental-analysis:13:equity-research-part-1", 13),
    # Governance & Shareholding
    ConceptEdgeRecord("Promoter Pledge", "signals", "Governance & Margin Call Risk", "lecture:fa-course-03", None),
    ConceptEdgeRecord("Shareholding Pattern", "discloses", "Promoter Pledge", "lecture:fa-course-02", None),
    ConceptEdgeRecord("Related Party Transactions", "checks", "Cash Tunneling Risk", "varsity:fundamental-analysis:12:investment-due-diligence", 12),
    ConceptEdgeRecord("Management Analysis", "evaluates", "Capital Allocation", "lecture:fa-course-11", None),
    # Indian Sector Analysis Taxonomy Edges
    ConceptEdgeRecord("Banks", "valued_by", "P/ABV and RoA", "varsity:sector-analysis:08:banking-part-1", 8),
    ConceptEdgeRecord("Banks", "measured_by", "NIM and CASA", "varsity:sector-analysis:08:banking-part-1", 8),
    ConceptEdgeRecord("Banks", "monitored_by", "GNPA, NNPA and PCR", "varsity:sector-analysis:09:banking-part-2", 9),
    ConceptEdgeRecord("Insurance", "measured_by", "VNB Margin and Embedded Value", "varsity:sector-analysis:03:insurance-part-1", 3),
    ConceptEdgeRecord("Insurance", "monitored_by", "Solvency Ratio and Persistency", "varsity:sector-analysis:04:understanding-insurance-sector-part-2", 4),
    ConceptEdgeRecord("IT Services", "measured_by", "Deal TCV, Attrition and Utilization", "varsity:sector-analysis:05:information-technology", 5),
    ConceptEdgeRecord("Steel and Commodities", "valued_by", "Mid-Cycle EV/EBITDA", "varsity:sector-analysis:10:steel-part-1", 10),
    ConceptEdgeRecord("Steel and Commodities", "monitored_by", "EBITDA Per Tonne", "varsity:sector-analysis:11:steel-part-2", 11),
    ConceptEdgeRecord("Cement", "monitored_by", "Capacity Utilization and EBITDA/Tonne", "varsity:sector-analysis:02:cement", 2),
    ConceptEdgeRecord("Retail", "monitored_by", "Same Store Sales Growth and Ind-AS 116", "varsity:sector-analysis:14:retail-part-1", 14),
    ConceptEdgeRecord("Automobiles", "monitored_by", "Volume Mix and Realizations", "varsity:sector-analysis:06:automobiles-part-1", 6),
    ConceptEdgeRecord("Real Estate", "monitored_by", "Pre-Sales and Collections", "varsity:sector-analysis:16:real-estate-part-1", 16),
    ConceptEdgeRecord("Hotels", "monitored_by", "RevPAR and Occupancy Rate", "varsity:sector-analysis:12:hotels-part-1", 12),
    ConceptEdgeRecord("Sector Analysis", "aligns_with", "EIC Framework", "lecture:fa-course-10", None),
)


async def persist_concept_edges(
    edges: tuple[ConceptEdgeRecord, ...] = CANONICAL_CONCEPT_EDGES,
    *,
    dsn: str | None = None,
) -> dict[str, int]:
    """
    Idempotently upsert `concept_edges` rows for all edges whose `source_doc_id`
    exists in PostgreSQL `documents`.
    """
    conn_str = dsn or settings.require_database_url()
    inserted = 0
    skipped_missing_doc = 0
    async with await psycopg.AsyncConnection.connect(conn_str) as conn, conn.cursor() as cur:
        await cur.execute("SELECT doc_id FROM documents")
        existing_docs = {str(r[0]) for r in await cur.fetchall()}

        edge_rows = []
        for edge in edges:
            if edge.source_doc_id not in existing_docs:
                skipped_missing_doc += 1
                continue
            edge_rows.append(
                (edge.source, edge.relation, edge.target, edge.source_doc_id, edge.chapter_no)
            )
        if edge_rows:
            await cur.executemany(
                """
                INSERT INTO concept_edges (source, relation, target, source_doc_id, chapter_no)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (source, relation, target, source_doc_id) DO UPDATE SET
                    chapter_no = EXCLUDED.chapter_no
                """,
                edge_rows,
            )
            inserted = len(edge_rows)
        await conn.commit()

    return {"persisted": inserted, "skipped_missing_doc": skipped_missing_doc}
