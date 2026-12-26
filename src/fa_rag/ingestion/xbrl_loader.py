"""
PostgreSQL 16 loaders for Tier-1 NSE XBRL bundles, prices, corporate actions,
and `metric_coverage_matrix` refresh (Phase 0).

Design invariants (v2.6):
- **Quarantine-on-Reconciliation-Failure:** `persist_reg33_bundle` NEVER loads a Reg-33
  filing whose taxonomy-specific reconciliation failed (`reconciliation.passed == False`);
  instead it writes an auditable JSON report under `data/quarantine/` so bad filings can
  be inspected without polluting `financials`.
- **Raw Lineage:** Every Reg-33, Reg-23(9), and Reg-31 load stages `raw_xbrl_facts`
  alongside the normalized relational tables inside a single ACID transaction.
- **Coverage Matrix Refresh:** `refresh_metric_coverage_matrix()` computes live per-company
  coverage across `reg33_pl`, `reg33_bs_cf`, `reg23_9_rpt`, `reg31_shp`,
  `annual_report_pdf`, and `concall_pdf` so Phase 1's S0 abstention gate knows exactly
  what is reported vs. `unavailable_in_poc`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from fa_rag.config import settings
from fa_rag.ingestion.chunking import DocumentRecord
from fa_rag.ingestion.market_data import CorporateActionRecord, PriceRecord
from fa_rag.ingestion.nse_downloader import DownloadedXbrlMeta, compute_effective_pit_date
from fa_rag.ingestion.seed_loader import load_seed_catalog
from fa_rag.ingestion.xbrl_parser import (
    BasisType,
    RawXbrlFact,
    Reg31Bundle,
    Reg33Bundle,
    Reg239Bundle,
    TaxonomyType,
    _parse_xml_bytes,
    detect_xbrl_filing_kind,
    infer_basis_from_xbrl,
    parse_reg23_9_rpt_xbrl,
    parse_reg31_shp_xbrl,
    parse_reg33_xbrl,
    read_xbrl_file,
)


async def _upsert_document_and_raw_facts(
    cur: psycopg.AsyncCursor,
    doc: DocumentRecord,
    raw_facts: list[RawXbrlFact],
) -> None:
    """Upsert `documents` metadata and replace staged `raw_xbrl_facts` for `doc.doc_id`.

    Must run inside the same transaction before inserting normalized rows so foreign
    key references (`source_doc_id -> documents.doc_id`) are satisfied atomically.
    """
    await cur.execute(
        """
        INSERT INTO documents (doc_id, company_id, source_name, doc_type, title, period, url, published_on, hash)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (doc_id) DO UPDATE SET
            title = EXCLUDED.title,
            period = EXCLUDED.period,
            url = EXCLUDED.url,
            published_on = EXCLUDED.published_on,
            hash = EXCLUDED.hash
        """,
        (
            doc.doc_id,
            doc.company_id,
            doc.source_name,
            doc.doc_type,
            doc.title,
            doc.period,
            doc.url,
            doc.published_on,
            doc.hash,
        ),
    )
    # Replace raw staged facts idempotently for this exact `doc_id`
    await cur.execute("DELETE FROM raw_xbrl_facts WHERE doc_id = %s", (doc.doc_id,))
    if raw_facts:
        await cur.executemany(
            """
            INSERT INTO raw_xbrl_facts (
                doc_id, taxonomy_type, tag_name, context_ref, period_start, period_end,
                value_raw, unit_ref, raw_scale, decimals
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    f.doc_id,
                    f.taxonomy_type,
                    f.tag_name,
                    f.context_ref,
                    f.period_start,
                    f.period_end,
                    f.value_raw,
                    f.unit_ref,
                    f.raw_scale,
                    f.decimals,
                )
                for f in raw_facts
            ],
        )


async def persist_reg33_bundle(
    bundle: Reg33Bundle,
    *,
    dsn: str | None = None,
    quarantine_dir: Path | None = None,
    broadcast_timestamp: datetime | None = None,
    conn: psycopg.AsyncConnection | None = None,
) -> tuple[bool, int, int]:
    """
    Persist a reconciled Reg-33 XBRL bundle into `documents`, `raw_xbrl_facts`,
    `financials`, `segments`, embedded `rpt_transactions`, and `events` (audit qualifications).

    If `bundle.reconciliation.passed` is `False`, refuses to load into `financials`,
    writes a quarantine audit JSON under `data/quarantine/`, and returns `(False, 0, 0)`.

    Returns:
        Tuple `(loaded, financials_count, segments_count)`.
    """
    if not bundle.reconciliation.passed:
        # Quarantine failed filings to JSON for inspection without polluting `financials`.
        q_dir = quarantine_dir or (settings.data_dir / "quarantine")
        q_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", bundle.document.doc_id)
        (q_dir / f"{safe_id}.json").write_text(
            json.dumps(
                {
                    "document": bundle.document.model_dump(mode="json"),
                    "reconciliation": bundle.reconciliation.model_dump(mode="json"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return False, 0, 0

    async def _run(active_conn: psycopg.AsyncConnection) -> None:
        async with active_conn.cursor() as cur:
            await _upsert_document_and_raw_facts(cur, bundle.document, bundle.raw_facts)

            # Prefetch latest existing financial vintages for this bundle in 1 query (replaces N SELECTs)
            if bundle.financials:
                fin_cids = list({f.company_id for f in bundle.financials})
                fin_bases = list({f.basis for f in bundle.financials})
                fin_periods = list({f.period for f in bundle.financials})
                await cur.execute(
                    """
                    SELECT DISTINCT ON (company_id, period, period_type, basis, statement, line_item)
                           company_id, period, period_type, basis, statement, line_item,
                           version, value_inr_crore, available_from
                    FROM financials
                    WHERE company_id = ANY(%s)
                      AND basis = ANY(%s)
                      AND period = ANY(%s)
                    ORDER BY company_id, period, period_type, basis, statement, line_item,
                             version DESC, available_from DESC
                    """,
                    (fin_cids, fin_bases, fin_periods),
                )
                ex_fin_map: dict[tuple[str, str, str, str, str, str], tuple[int, object, date | None]] = {
                    (r[0], r[1], r[2], r[3], r[4], r[5]): (int(r[6]), r[7], r[8])
                    for r in await cur.fetchall()
                }
                fin_insert_params: list[tuple[object, ...]] = []
                for fin in bundle.financials:
                    # Bitemporal PIT vintage persistence ([CRITICAL-2])
                    fkey = (
                        fin.company_id,
                        fin.period,
                        fin.period_type,
                        fin.basis,
                        fin.statement,
                        fin.line_item,
                    )
                    existing_fin = ex_fin_map.get(fkey)
                    target_version = fin.version
                    if existing_fin is not None:
                        ex_ver, ex_val, ex_avail = existing_fin
                        same_val = (
                            ex_val is not None
                            and abs(Decimal(str(ex_val)) - fin.value_inr_crore) <= Decimal("0.0001")
                        )
                        if same_val:
                            if ex_avail is not None and fin.available_from >= ex_avail:
                                continue
                            target_version = int(ex_ver)
                        elif ex_avail is not None and fin.available_from != ex_avail:
                            target_version = int(ex_ver) + 1
                        else:
                            target_version = int(ex_ver)
                    new_avail = (
                        min(existing_fin[2], fin.available_from)
                        if existing_fin is not None and existing_fin[2] is not None and target_version == existing_fin[0]
                        else fin.available_from
                    )
                    ex_fin_map[fkey] = (target_version, fin.value_inr_crore, new_avail)
                    fin_insert_params.append(
                        (
                            fin.company_id,
                            fin.period,
                            fin.period_type,
                            fin.period_end,
                            fin.period_months,
                            fin.basis,
                            fin.statement,
                            fin.line_item,
                            fin.value_inr_crore,
                            fin.unit,
                            fin.is_discontinued_ops,
                            fin.derived_source,
                            fin.accounting_standard,
                            fin.share_basis_date,
                            fin.source_doc_id,
                            fin.available_from,
                            broadcast_timestamp,
                            target_version,
                        )
                    )
                if fin_insert_params:
                    await cur.executemany(
                        """
                        INSERT INTO financials (
                            company_id, period, period_type, period_end, period_months, basis,
                            statement, line_item, value_inr_crore, unit, is_discontinued_ops,
                            derived_source, accounting_standard, share_basis_date, source_doc_id,
                            available_from, broadcast_timestamp, version
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (company_id, period, period_type, basis, statement, line_item, version)
                        DO UPDATE SET
                            period_end = EXCLUDED.period_end,
                            period_months = EXCLUDED.period_months,
                            value_inr_crore = EXCLUDED.value_inr_crore,
                            unit = EXCLUDED.unit,
                            is_discontinued_ops = EXCLUDED.is_discontinued_ops,
                            derived_source = EXCLUDED.derived_source,
                            accounting_standard = EXCLUDED.accounting_standard,
                            share_basis_date = EXCLUDED.share_basis_date,
                            source_doc_id = CASE
                                WHEN EXCLUDED.available_from <= financials.available_from THEN EXCLUDED.source_doc_id
                                ELSE financials.source_doc_id
                            END,
                            available_from = LEAST(financials.available_from, EXCLUDED.available_from),
                            broadcast_timestamp = COALESCE(EXCLUDED.broadcast_timestamp, financials.broadcast_timestamp)
                        """,
                        fin_insert_params,
                    )

            # Prefetch latest existing segment vintages in 1 query and batch-upsert
            if bundle.segments:
                seg_cids = list({s.company_id for s in bundle.segments})
                seg_bases = list({s.basis for s in bundle.segments})
                seg_periods = list({s.period for s in bundle.segments})
                await cur.execute(
                    """
                    SELECT DISTINCT ON (company_id, period, period_type, basis, segment_name)
                           company_id, period, period_type, basis, segment_name,
                           version, revenue_inr_crore, ebit_inr_crore, available_from
                    FROM segments
                    WHERE company_id = ANY(%s)
                      AND basis = ANY(%s)
                      AND period = ANY(%s)
                    ORDER BY company_id, period, period_type, basis, segment_name,
                             version DESC, available_from DESC
                    """,
                    (seg_cids, seg_bases, seg_periods),
                )
                ex_seg_map: dict[tuple[str, str, str, str, str], tuple[int, object, object, date | None]] = {
                    (r[0], r[1], r[2], r[3], r[4]): (int(r[5]), r[6], r[7], r[8])
                    for r in await cur.fetchall()
                }
                seg_insert_params: list[tuple[object, ...]] = []
                for seg in bundle.segments:
                    skey = (seg.company_id, seg.period, seg.period_type, seg.basis, seg.segment_name)
                    ex_seg = ex_seg_map.get(skey)
                    seg_ver = seg.version
                    if ex_seg is not None:
                        s_ver, s_rev, s_ebit, s_avail = ex_seg
                        same_seg = (
                            (s_rev is None and seg.revenue_inr_crore is None)
                            or (
                                s_rev is not None
                                and seg.revenue_inr_crore is not None
                                and abs(Decimal(str(s_rev)) - seg.revenue_inr_crore) <= Decimal("0.0001")
                            )
                        ) and (
                            (s_ebit is None and seg.ebit_inr_crore is None)
                            or (
                                s_ebit is not None
                                and seg.ebit_inr_crore is not None
                                and abs(Decimal(str(s_ebit)) - seg.ebit_inr_crore) <= Decimal("0.0001")
                            )
                        )
                        if same_seg and s_avail is not None and seg.available_from >= s_avail:
                            continue
                        if not same_seg and s_avail is not None and seg.available_from != s_avail:
                            seg_ver = int(s_ver) + 1
                        else:
                            seg_ver = int(s_ver)
                    new_s_avail = (
                        min(ex_seg[3], seg.available_from)
                        if ex_seg is not None and ex_seg[3] is not None and seg_ver == ex_seg[0]
                        else seg.available_from
                    )
                    ex_seg_map[skey] = (seg_ver, seg.revenue_inr_crore, seg.ebit_inr_crore, new_s_avail)
                    seg_insert_params.append(
                        (
                            seg.company_id,
                            seg.period,
                            seg.period_type,
                            seg.basis,
                            seg.segment_name,
                            seg.revenue_inr_crore,
                            seg.ebit_inr_crore,
                            seg.assets_inr_crore,
                            seg.liabilities_inr_crore,
                            seg.source_doc_id,
                            seg.available_from,
                            seg_ver,
                        )
                    )
                if seg_insert_params:
                    await cur.executemany(
                        """
                        INSERT INTO segments (
                            company_id, period, period_type, basis, segment_name,
                            revenue_inr_crore, ebit_inr_crore, assets_inr_crore, liabilities_inr_crore,
                            source_doc_id, available_from, version
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (company_id, period, period_type, basis, segment_name, version)
                        DO UPDATE SET
                            revenue_inr_crore = EXCLUDED.revenue_inr_crore,
                            ebit_inr_crore = EXCLUDED.ebit_inr_crore,
                            assets_inr_crore = EXCLUDED.assets_inr_crore,
                            liabilities_inr_crore = EXCLUDED.liabilities_inr_crore,
                            source_doc_id = CASE
                                WHEN EXCLUDED.available_from <= segments.available_from THEN EXCLUDED.source_doc_id
                                ELSE segments.source_doc_id
                            END,
                            available_from = LEAST(segments.available_from, EXCLUDED.available_from)
                        """,
                        seg_insert_params,
                    )

            # Persist embedded SEBI Integrated Filing RPT disclosures idempotently per `source_doc_id`
            if bundle.rpts:
                await cur.execute(
                    "DELETE FROM rpt_transactions WHERE source_doc_id = %s",
                    (bundle.document.doc_id,),
                )
                await cur.executemany(
                    """
                    INSERT INTO rpt_transactions (
                        company_id, half_year_period, counterparty_name, relationship_type,
                        tx_category, value_inr_crore, closing_balance_crore,
                        source_doc_id, available_from
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            tx.company_id,
                            tx.half_year_period,
                            tx.counterparty_name,
                            tx.relationship_type,
                            tx.tx_category,
                            tx.value_inr_crore,
                            tx.closing_balance_crore,
                            tx.source_doc_id,
                            tx.available_from,
                        )
                        for tx in bundle.rpts
                    ],
                )

            # Persist statutory modified/qualified audit opinion alerts idempotently
            for ev in bundle.audit_events:
                await cur.execute(
                    """
                    SELECT 1 FROM events
                    WHERE company_id = %s AND event_date = %s AND title = %s
                    """,
                    (ev.company_id, ev.event_date, ev.title),
                )
                if await cur.fetchone() is None:
                    await cur.execute(
                        """
                        INSERT INTO events (company_id, event_date, category, title, url, summary)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (ev.company_id, ev.event_date, ev.category, ev.title, ev.url, ev.summary),
                    )
        await active_conn.commit()

    if conn is not None:
        await _run(conn)
    else:
        conn_str = dsn or settings.require_database_url()
        async with await psycopg.AsyncConnection.connect(conn_str) as owned_conn:
            await _run(owned_conn)

    return True, len(bundle.financials), len(bundle.segments)


async def persist_reg23_9_bundle(
    bundle: Reg239Bundle,
    *,
    dsn: str | None = None,
    conn: psycopg.AsyncConnection | None = None,
) -> int:
    """Persist a SEBI Reg-23(9) Half-Yearly RPT bundle into `rpt_transactions`.

    Returns:
        Number of `RptRecord` rows inserted for this filing.

    Example:
        >>> n_tx = await persist_reg23_9_bundle(bundle_rpt)
    """
    async def _run(active_conn: psycopg.AsyncConnection) -> None:
        async with active_conn.cursor() as cur:
            await _upsert_document_and_raw_facts(cur, bundle.document, bundle.raw_facts)
            # Replace all RPT rows for this `source_doc_id` so re-ingestion is idempotent.
            await cur.execute(
                "DELETE FROM rpt_transactions WHERE source_doc_id = %s", (bundle.document.doc_id,)
            )
            if bundle.transactions:
                await cur.executemany(
                    """
                    INSERT INTO rpt_transactions (
                        company_id, half_year_period, counterparty_name, relationship_type,
                        tx_category, value_inr_crore, closing_balance_crore,
                        source_doc_id, available_from
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            tx.company_id,
                            tx.half_year_period,
                            tx.counterparty_name,
                            tx.relationship_type,
                            tx.tx_category,
                            tx.value_inr_crore,
                            tx.closing_balance_crore,
                            tx.source_doc_id,
                            tx.available_from,
                        )
                        for tx in bundle.transactions
                    ],
                )
        await active_conn.commit()

    if conn is not None:
        await _run(conn)
    else:
        conn_str = dsn or settings.require_database_url()
        async with await psycopg.AsyncConnection.connect(conn_str) as owned_conn:
            await _run(owned_conn)
    return len(bundle.transactions)


async def persist_reg31_bundle(
    bundle: Reg31Bundle,
    *,
    dsn: str | None = None,
    broadcast_timestamp: datetime | None = None,
    conn: psycopg.AsyncConnection | None = None,
) -> tuple[bool, bool]:
    """Persist a SEBI Reg-31 SHP bundle into `shareholding` and `shares_outstanding`.

    Returns:
        Tuple `(wrote_shareholding, wrote_shares_outstanding)`.
    """
    wrote_shp = False
    wrote_shares = False

    async def _run(active_conn: psycopg.AsyncConnection) -> None:
        nonlocal wrote_shp, wrote_shares
        async with active_conn.cursor() as cur:
            await _upsert_document_and_raw_facts(cur, bundle.document, bundle.raw_facts)

            if bundle.shareholding is not None:
                shp = bundle.shareholding
                await cur.execute(
                    """
                    SELECT version, promoter_pct, pledged_pct, available_from
                    FROM shareholding
                    WHERE company_id = %s AND quarter = %s
                    ORDER BY version DESC, available_from DESC
                    LIMIT 1
                    """,
                    (shp.company_id, shp.quarter),
                )
                ex_shp = await cur.fetchone()
                shp_ver = shp.version
                if ex_shp is not None:
                    sh_v, sh_p, sh_pl, sh_av = ex_shp
                    same_shp = (sh_p == shp.promoter_pct and sh_pl == shp.pledged_pct)
                    if not same_shp and sh_av is not None and shp.available_from != sh_av:
                        shp_ver = int(sh_v) + 1
                    else:
                        shp_ver = int(sh_v)
                await cur.execute(
                    """
                    INSERT INTO shareholding (
                        company_id, quarter, promoter_pct, pledged_pct, fii_pct, dii_pct,
                        public_pct, source_doc_id, available_from, broadcast_timestamp, version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (company_id, quarter, version) DO UPDATE SET
                        promoter_pct = EXCLUDED.promoter_pct,
                        pledged_pct = EXCLUDED.pledged_pct,
                        fii_pct = EXCLUDED.fii_pct,
                        dii_pct = EXCLUDED.dii_pct,
                        public_pct = EXCLUDED.public_pct,
                        source_doc_id = CASE
                            WHEN EXCLUDED.available_from <= shareholding.available_from THEN EXCLUDED.source_doc_id
                            ELSE shareholding.source_doc_id
                        END,
                        available_from = LEAST(shareholding.available_from, EXCLUDED.available_from),
                        broadcast_timestamp = COALESCE(EXCLUDED.broadcast_timestamp, shareholding.broadcast_timestamp)
                    """,
                    (
                        shp.company_id,
                        shp.quarter,
                        shp.promoter_pct,
                        shp.pledged_pct,
                        shp.fii_pct,
                        shp.dii_pct,
                        shp.public_pct,
                        shp.source_doc_id,
                        shp.available_from,
                        broadcast_timestamp,
                        shp_ver,
                    ),
                )
                wrote_shp = True

            if bundle.shares_outstanding is not None:
                sh = bundle.shares_outstanding
                await cur.execute(
                    """
                    SELECT version, issued_shares_crore, available_from
                    FROM shares_outstanding
                    WHERE company_id = %s AND as_of_date = %s
                    ORDER BY version DESC, available_from DESC
                    LIMIT 1
                    """,
                    (sh.company_id, sh.as_of_date),
                )
                ex_sh = await cur.fetchone()
                sh_ver = sh.version
                if ex_sh is not None:
                    so_v, so_val, so_av = ex_sh
                    same_so = (
                        so_val is not None
                        and abs(Decimal(str(so_val)) - sh.issued_shares_crore) <= Decimal("0.000001")
                    )
                    if not same_so and so_av is not None and sh.available_from != so_av:
                        sh_ver = int(so_v) + 1
                    else:
                        sh_ver = int(so_v)
                await cur.execute(
                    """
                    INSERT INTO shares_outstanding (
                        company_id, as_of_date, issued_shares_crore, source_doc_id,
                        available_from, version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (company_id, as_of_date, version) DO UPDATE SET
                        issued_shares_crore = EXCLUDED.issued_shares_crore,
                        source_doc_id = CASE
                            WHEN EXCLUDED.available_from <= shares_outstanding.available_from THEN EXCLUDED.source_doc_id
                            ELSE shares_outstanding.source_doc_id
                        END,
                        available_from = LEAST(shares_outstanding.available_from, EXCLUDED.available_from)
                    """,
                    (
                        sh.company_id,
                        sh.as_of_date,
                        sh.issued_shares_crore,
                        sh.source_doc_id,
                        sh.available_from,
                        sh_ver,
                    ),
                )
                wrote_shares = True

        await active_conn.commit()

    if conn is not None:
        await _run(conn)
    else:
        conn_str = dsn or settings.require_database_url()
        async with await psycopg.AsyncConnection.connect(conn_str) as owned_conn:
            await _run(owned_conn)
    return wrote_shp, wrote_shares


async def persist_prices(
    records: Iterable[PriceRecord],
    *,
    dsn: str | None = None,
) -> int:
    """Idempotently upsert daily raw OHLCV records into `prices`.

    Returns:
        Number of `PriceRecord` rows upserted.

    Example:
        >>> count = await persist_prices([price_rec_1, price_rec_2])
    """
    rows = list(records)
    if not rows:
        return 0
    conn_str = dsn or settings.require_database_url()
    async with (
        await psycopg.AsyncConnection.connect(conn_str) as conn,
        conn.cursor() as cur,
    ):
        await cur.executemany(
            """
            INSERT INTO prices (
                company_id, trade_date, open, high, low, close, volume, series,
                turnover_inr_crore, delivery_qty, delivery_pct, asm_gsm_stage
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (company_id, trade_date) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume,
                series = EXCLUDED.series,
                turnover_inr_crore = EXCLUDED.turnover_inr_crore,
                delivery_qty = COALESCE(EXCLUDED.delivery_qty, prices.delivery_qty),
                delivery_pct = COALESCE(EXCLUDED.delivery_pct, prices.delivery_pct),
                asm_gsm_stage = COALESCE(EXCLUDED.asm_gsm_stage, prices.asm_gsm_stage)
            """,
            [
                (
                    r.company_id,
                    r.trade_date,
                    r.open,
                    r.high,
                    r.low,
                    r.close,
                    r.volume,
                    r.series,
                    r.turnover_inr_crore,
                    r.delivery_qty,
                    r.delivery_pct,
                    r.asm_gsm_stage,
                )
                for r in rows
            ],
        )
        await conn.commit()
    return len(rows)


async def persist_corporate_actions(
    records: Iterable[CorporateActionRecord],
    *,
    dsn: str | None = None,
) -> int:
    """Idempotently insert auditable corporate actions (deduplicated on company, ex_date,
    action_type).

    Returns:
        Number of newly inserted corporate action rows.

    Example:
        >>> inserted = await persist_corporate_actions(actions)
    """
    rows = list(records)
    if not rows:
        return 0
    conn_str = dsn or settings.require_database_url()
    inserted = 0
    async with (
        await psycopg.AsyncConnection.connect(conn_str) as conn,
        conn.cursor() as cur,
    ):
        # Prefetch existing corporate actions for all involved companies in 1 query
        ca_cids = list({r.company_id for r in rows})
        await cur.execute(
            """
            SELECT DISTINCT ON (company_id, ex_date, action_type)
                   company_id, ex_date, action_type, action_id,
                   split_bonus_factor, price_adj_multiplier,
                   shares_dilation_factor, cash_dividend_inr
            FROM corporate_actions
            WHERE company_id = ANY(%s)
            ORDER BY company_id, ex_date, action_type, action_id
            """,
            (ca_cids,),
        )
        ex_ca_map: dict[tuple[str, date, str], tuple[int | None, object, object, object, object]] = {
            (r[0], r[1], r[2]): (int(r[3]), r[4], r[5], r[6], r[7]) for r in await cur.fetchall()
        }
        ca_inserts: list[tuple[object, ...]] = []
        ca_updates: list[tuple[object, ...]] = []
        for r in rows:
            ca_key = (r.company_id, r.ex_date, r.action_type)
            existing = ex_ca_map.get(ca_key)
            if existing is None:
                ca_inserts.append(
                    (
                        r.company_id,
                        r.ex_date,
                        r.action_type,
                        r.ratio_num,
                        r.ratio_den,
                        r.split_bonus_factor,
                        r.price_adj_multiplier,
                        r.shares_dilation_factor,
                        r.cash_dividend_inr,
                        r.source_doc_id,
                    )
                )
                ex_ca_map[ca_key] = (
                    None,
                    r.split_bonus_factor,
                    r.price_adj_multiplier,
                    r.shares_dilation_factor,
                    r.cash_dividend_inr,
                )
                inserted += 1
            else:
                action_id, ex_sb, ex_pa, ex_sd, ex_div = existing
                div_upgraded = (
                    r.action_type == "dividend"
                    and r.cash_dividend_inr is not None
                    and (ex_div is None or Decimal(str(r.cash_dividend_inr)) > Decimal(str(ex_div)))
                )
                should_upgrade = (
                    r.is_curated
                    or div_upgraded
                    or (ex_pa == Decimal("1.0") and r.price_adj_multiplier != Decimal("1.0"))
                    or (ex_sb == Decimal("1.0") and r.split_bonus_factor != Decimal("1.0"))
                    or (ex_sd == Decimal("1.0") and r.shares_dilation_factor != Decimal("1.0"))
                )
                if should_upgrade:
                    if action_id is not None:
                        ca_updates.append(
                            (
                                r.ratio_num,
                                r.ratio_den,
                                r.split_bonus_factor,
                                r.price_adj_multiplier,
                                r.shares_dilation_factor,
                                r.cash_dividend_inr,
                                r.source_doc_id,
                                action_id,
                            )
                        )
                        ex_ca_map[ca_key] = (
                            action_id,
                            r.split_bonus_factor,
                            r.price_adj_multiplier,
                            r.shares_dilation_factor,
                            r.cash_dividend_inr if r.cash_dividend_inr is not None else ex_div,
                        )
                        inserted += 1
                    else:
                        # Duplicate key upgrading a newly queued insert in the same batch
                        ca_inserts = [
                            (
                                r.company_id,
                                r.ex_date,
                                r.action_type,
                                r.ratio_num if r.ratio_num is not None else prev[3],
                                r.ratio_den if r.ratio_den is not None else prev[4],
                                r.split_bonus_factor,
                                r.price_adj_multiplier,
                                r.shares_dilation_factor,
                                r.cash_dividend_inr if r.cash_dividend_inr is not None else prev[8],
                                r.source_doc_id if r.source_doc_id is not None else prev[9],
                            )
                            if (prev[0], prev[1], prev[2]) == ca_key
                            else prev
                            for prev in ca_inserts
                        ]
                        ex_ca_map[ca_key] = (
                            None,
                            r.split_bonus_factor,
                            r.price_adj_multiplier,
                            r.shares_dilation_factor,
                            r.cash_dividend_inr if r.cash_dividend_inr is not None else ex_div,
                        )
        if ca_inserts:
            await cur.executemany(
                """
                INSERT INTO corporate_actions (
                    company_id, ex_date, action_type, ratio_num, ratio_den,
                    split_bonus_factor, price_adj_multiplier, shares_dilation_factor,
                    cash_dividend_inr, source_doc_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                ca_inserts,
            )
        if ca_updates:
            await cur.executemany(
                """
                UPDATE corporate_actions
                SET ratio_num = COALESCE(%s, ratio_num),
                    ratio_den = COALESCE(%s, ratio_den),
                    split_bonus_factor = %s,
                    price_adj_multiplier = %s,
                    shares_dilation_factor = %s,
                    cash_dividend_inr = COALESCE(%s, cash_dividend_inr),
                    source_doc_id = COALESCE(%s, source_doc_id)
                WHERE action_id = %s
                """,
                ca_updates,
            )
        await conn.commit()
    return inserted


async def materialize_ratios(dsn: str | None = None) -> int:
    """
    Deterministically compute and persist point-in-time institutional ratios into the
    PostgreSQL `ratios` table (alongside `universe_pct_rank` across active Nifty 50 peers)
    so `screen_nifty50` and peer-relative percentile badges run with full SQL speed.
    """
    conn_str = dsn or settings.require_database_url()
    written = 0

    async with (
        await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            SELECT company_id, company_type, default_basis, status
            FROM companies
            """
        )
        co_meta = {str(r["company_id"]): r for r in await cur.fetchall()}

        await cur.execute(
            """
            SELECT company_id, effective_from, effective_to
            FROM index_membership
            WHERE index_name = 'NIFTY50'
            """
        )
        n50_intervals: dict[str, list[tuple[date, date | None]]] = defaultdict(list)
        for im_r in await cur.fetchall():
            n50_intervals[str(im_r["company_id"])].append(
                (im_r["effective_from"], im_r["effective_to"])
            )

        def _was_nifty50_member(cid_chk: str, ref_dt: date) -> bool:
            if not n50_intervals:
                meta_chk = co_meta.get(cid_chk) or {}
                return str(meta_chk.get("status", "active_nifty50")) == "active_nifty50"
            for eff_from, eff_to in n50_intervals.get(cid_chk, ()):
                if eff_from <= ref_dt and (eff_to is None or eff_to >= ref_dt):
                    return True
            return False

        # Bitemporal PIT materialization ([CRIT-05]): fetch ALL versions of `financials`
        # so comparative restatements emit `version = 2, 3, ...` instead of overwriting
        # as-first-reported `version = 1` ratios or advancing their `available_from`.
        await cur.execute(
            """
            SELECT company_id, period, period_type, period_end, period_months, basis,
                   line_item, value_inr_crore, available_from, version
            FROM financials
            ORDER BY company_id, period, period_type, basis, available_from ASC, version ASC
            """
        )
        all_fin = await cur.fetchall()

        raw_grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
        for r in all_fin:
            cid = str(r["company_id"])
            meta = co_meta.get(cid)
            if not meta or str(r["basis"]) != str(meta["default_basis"]):
                continue
            key = (cid, str(r["period"]), str(r["period_type"]), str(r["basis"]))
            raw_grouped[key].append(dict(r))

        def _d(row: dict | None) -> Decimal | None:
            if row is None or row.get("value_inr_crore") is None:
                return None
            return Decimal(str(row["value_inr_crore"]))

        def _q(val: Decimal) -> Decimal:
            return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

        def _snapshot_as_of(rows_for_key: list[dict], cutoff: date) -> dict[str, dict]:
            snap: dict[str, dict] = {}
            for rr in rows_for_key:
                if rr["available_from"] <= cutoff:
                    li = str(rr["line_item"])
                    prev_rr = snap.get(li)
                    if prev_rr is None or (rr["version"], rr["available_from"]) >= (
                        prev_rr["version"],
                        prev_rr["available_from"],
                    ):
                        snap[li] = rr
            return snap

        # Index all annual rows by `(cid, period_end, period)` so 2-point averages & 5Y CFO/PAT
        # strictly use prior-year snapshots available on or before each vintage's `available_from`.
        annual_raw_by_co: dict[str, list[tuple[date, str, list[dict]]]] = defaultdict(list)
        for (cid, period, ptype, _basis), rlist in raw_grouped.items():
            if ptype == "annual" and rlist:
                annual_raw_by_co[cid].append((rlist[0]["period_end"], period, rlist))
        for seq in annual_raw_by_co.values():
            seq.sort(key=lambda t: t[0])

        computed_rows: list[dict] = []
        for (cid, period, ptype, basis), rlist in raw_grouped.items():
            meta = co_meta[cid]
            ctype = str(meta["company_type"])
            vintage_dates = sorted({rr["available_from"] for rr in rlist})

            for ver_idx, v_dt in enumerate(vintage_dates, start=1):
                fmap = _snapshot_as_of(rlist, v_dt)
                if not fmap:
                    continue
                sample = next(iter(fmap.values()))
                avail = v_dt
                p_end_dt: date = sample["period_end"]
                months = int(sample.get("period_months") or 12)
                ann_mult = (
                    Decimal(12) / Decimal(months) if months != 12 and ptype == "annual" else Decimal(1)
                )
                prev_fmap: dict[str, dict] | None = None
                if ptype == "annual":
                    prior_cands = [
                        (pe, pr_rows)
                        for pe, _p, pr_rows in annual_raw_by_co.get(cid, [])
                        if pe < p_end_dt
                    ]
                    if prior_cands:
                        prev_fmap = _snapshot_as_of(prior_cands[-1][1], v_dt) or None

                def _emit(
                    metric: str,
                    val: Decimal | None,
                    inputs: list[str],
                    status: str = "computed",
                    *,
                    _cid: str = cid,
                    _period: str = period,
                    _ptype: str = ptype,
                    _basis: str = basis,
                    _avail: date = avail,
                    _ver: int = ver_idx,
                    _pend: date = p_end_dt,
                ) -> None:
                    computed_rows.append(
                        {
                            "company_id": _cid,
                            "period": _period,
                            "period_type": _ptype,
                            "period_end": _pend,
                            "basis": _basis,
                            "metric": metric,
                            "value": _q(val) if val is not None else None,
                            "status": status,
                            "formula_version": "v2.6.5",
                            "inputs": inputs,
                            "available_from": _avail,
                            "version": _ver,
                        }
                    )

                rev = _d(fmap.get("revenue_from_ops"))
                ebitda = _d(fmap.get("reported_ebitda"))
                ebit = _d(fmap.get("operating_ebit"))
                pat = _d(fmap.get("attributable_pat"))
                pbt = _d(fmap.get("pbt"))
                tax = _d(fmap.get("tax_expense"))
                oi = _d(fmap.get("other_income"))
                fc = _d(fmap.get("finance_costs"))
                nw = _d(fmap.get("attributable_net_worth"))
                mi = _d(fmap.get("minority_interest")) or Decimal(0)
                pref = _d(fmap.get("preference_capital")) or Decimal(0)
                tot_debt = _d(fmap.get("total_debt_incl_leases")) or Decimal(0)
                fin_debt = _d(fmap.get("financial_debt_ex_leases"))
                cfo = _d(fmap.get("cfo"))
                capex = _d(fmap.get("capex"))
                dep = _d(fmap.get("depreciation"))
                assoc = _d(fmap.get("associates_investments")) or Decimal(0)

                if ctype == "non_financial":
                    if rev and rev > 0 and ebitda is not None:
                        _emit("ebitda_margin_pct", (ebitda / rev) * Decimal(100), ["reported_ebitda", "revenue_from_ops"])
                    if rev and rev > 0 and pat is not None:
                        _emit("pat_margin_pct", (pat / rev) * Decimal(100), ["attributable_pat", "revenue_from_ops"])
                    if cfo is not None and capex is not None:
                        _emit("fcf", cfo - abs(capex), ["cfo", "capex"])
                    if capex is not None and dep and dep > 0:
                        _emit("capex_to_depreciation", abs(capex) / dep, ["capex", "depreciation"])
                    if cfo is not None and ebitda and ebitda > 0:
                        _emit("cfo_to_ebitda", (cfo / ebitda) * Decimal(100), ["cfo", "reported_ebitda"])
                    if ebit is not None and fc and fc > 0:
                        _emit("interest_coverage", ebit / fc, ["operating_ebit", "finance_costs"])
                    if fin_debt is not None and nw and nw > 0:
                        _emit("d_e_ex_leases", fin_debt / nw, ["financial_debt_ex_leases", "attributable_net_worth"])
                    if oi is not None and pbt and pbt > 0:
                        _emit("other_income_pct_pbt", (oi / pbt) * Decimal(100), ["other_income", "pbt"])
                    if ptype == "annual" and ebit is not None and nw is not None:
                        ce_end = nw + mi + pref + tot_debt
                        ce_denom = ce_end
                        if prev_fmap and _d(prev_fmap.get("attributable_net_worth")) is not None:
                            ce_prev = (
                                (_d(prev_fmap.get("attributable_net_worth")) or Decimal(0))
                                + (_d(prev_fmap.get("minority_interest")) or Decimal(0))
                                + (_d(prev_fmap.get("preference_capital")) or Decimal(0))
                                + (_d(prev_fmap.get("total_debt_incl_leases")) or Decimal(0))
                            )
                            ce_denom = (ce_end + ce_prev) / Decimal(2)
                        if ce_denom > 0:
                            _emit("roce_ebit", ((ebit * ann_mult) / ce_denom) * Decimal(100), ["operating_ebit", "capital_employed"])
                    if ptype == "annual" and ebit is not None and nw is not None:
                        etr = Decimal("0.2517")
                        if pbt and pbt > 0 and tax is not None:
                            etr = min(max(tax / pbt, Decimal(0)), Decimal("0.40"))
                        nopat = (ebit * ann_mult) * (Decimal(1) - etr)
                        cash_tot = (
                            (_d(fmap.get("cash_and_cash_equivalents")) or Decimal(0))
                            + (_d(fmap.get("current_investments")) or Decimal(0))
                            + (_d(fmap.get("other_bank_balances")) or Decimal(0))
                        )
                        op_cash = (rev * Decimal("0.02")) if rev and rev > 0 else Decimal(0)
                        ic_end = nw + mi + pref + tot_debt - max(Decimal(0), cash_tot - op_cash) - assoc
                        gw_end = _d(fmap.get("goodwill")) or Decimal(0)
                        ic_ex_end = ic_end - gw_end
                        ic_denom = ic_end
                        ic_ex_denom = ic_ex_end
                        if prev_fmap and _d(prev_fmap.get("attributable_net_worth")) is not None:
                            prev_rev = _d(prev_fmap.get("revenue_from_ops"))
                            prev_cash_tot = (
                                (_d(prev_fmap.get("cash_and_cash_equivalents")) or Decimal(0))
                                + (_d(prev_fmap.get("current_investments")) or Decimal(0))
                                + (_d(prev_fmap.get("other_bank_balances")) or Decimal(0))
                            )
                            prev_assoc = _d(prev_fmap.get("associates_investments")) or Decimal(0)
                            prev_op_cash = (
                                (prev_rev * Decimal("0.02")) if prev_rev and prev_rev > 0 else Decimal(0)
                            )
                            ic_prev = (
                                (_d(prev_fmap.get("attributable_net_worth")) or Decimal(0))
                                + (_d(prev_fmap.get("minority_interest")) or Decimal(0))
                                + (_d(prev_fmap.get("preference_capital")) or Decimal(0))
                                + (_d(prev_fmap.get("total_debt_incl_leases")) or Decimal(0))
                                - max(Decimal(0), prev_cash_tot - prev_op_cash)
                                - prev_assoc
                            )
                            gw_prev = _d(prev_fmap.get("goodwill")) or Decimal(0)
                            ic_ex_prev = ic_prev - gw_prev
                            if ic_prev > 0:
                                ic_denom = (ic_end + ic_prev) / Decimal(2)
                            if ic_ex_prev > 0:
                                ic_ex_denom = (ic_ex_end + ic_ex_prev) / Decimal(2)
                        if ic_denom > 0:
                            _emit("roic_incl_goodwill", (nopat / ic_denom) * Decimal(100), ["nopat", "ic_incl_goodwill"])
                        if ic_ex_denom > 0:
                            _emit("roic_ex_goodwill", (nopat / ic_ex_denom) * Decimal(100), ["nopat", "ic_ex_goodwill"])
                    # Materialize Beneish M-Score & rolling 5Y CFO/PAT so `screen_nifty50` supports forensic screens
                    if ptype == "annual" and prev_fmap is not None:
                        from fa_rag.domain.compute import compute_beneish_m_score_for_pair

                        cur_dict = {
                            k: float(v["value_inr_crore"])
                            for k, v in fmap.items()
                            if v.get("value_inr_crore") is not None
                        }
                        prev_dict = {
                            k: float(v["value_inr_crore"])
                            for k, v in prev_fmap.items()
                            if v.get("value_inr_crore") is not None
                        }
                        m_sc = compute_beneish_m_score_for_pair(cur_dict, prev_dict)
                        if m_sc is not None:
                            _emit("beneish_m_score", Decimal(str(m_sc)), ["beneish_8_indices"])
                    if ptype == "annual":
                        ann_seq = [
                            _snapshot_as_of(pr_rows, v_dt)
                            for pe, _p, pr_rows in annual_raw_by_co.get(cid, [])
                            if pe <= p_end_dt
                        ][-5:]
                        cfo_vals = [_d(fm.get("cfo")) for fm in ann_seq if _d(fm.get("cfo")) is not None and _d(fm.get("attributable_pat")) is not None]
                        pat_vals = [_d(fm.get("attributable_pat")) for fm in ann_seq if _d(fm.get("cfo")) is not None and _d(fm.get("attributable_pat")) is not None]
                        if len(cfo_vals) >= 3:
                            sum_cfo = sum((x for x in cfo_vals if x is not None), Decimal(0))
                            sum_pat = sum((x for x in pat_vals if x is not None), Decimal(0))
                            if sum_pat > 0:
                                _emit("cfo_to_pat_5y", (sum_cfo / sum_pat) * Decimal(100), ["sum_5y_cfo", "sum_5y_pat"])
                    # Cash Conversion Cycle scaled by actual `period_months` for 15M transitional FYs ([NEW-07])
                    tr = _d(fmap.get("trade_receivables"))
                    inv = _d(fmap.get("inventories"))
                    tp = _d(fmap.get("trade_payables"))
                    if ptype in ("annual", "half_yearly") and rev and rev > 0 and tr is not None and tp is not None:
                        days_in_p = (Decimal(365) * Decimal(months)) / Decimal(12)
                        cogs = (
                            (_d(fmap.get("cost_of_materials")) or Decimal(0))
                            + (_d(fmap.get("purchases_stock_in_trade")) or Decimal(0))
                            + (_d(fmap.get("inventory_change")) or Decimal(0))
                        )
                        cogs_denom = cogs if cogs > 0 else rev
                        dso = (tr / rev) * days_in_p
                        dio = ((inv or Decimal(0)) / cogs_denom) * days_in_p
                        dpo = (tp / cogs_denom) * days_in_p
                        _emit("ccc_days", dso + dio - dpo, ["trade_receivables", "inventories", "trade_payables"])

                if ptype == "annual" and pat is not None and nw and nw > 0:
                    nw_denom = nw
                    if prev_fmap and _d(prev_fmap.get("attributable_net_worth")) is not None:
                        prev_nw = _d(prev_fmap.get("attributable_net_worth"))
                        if prev_nw and prev_nw > 0:
                            nw_denom = (nw + prev_nw) / Decimal(2)
                    _emit("roe", ((pat * ann_mult) / nw_denom) * Decimal(100), ["attributable_pat", "attributable_net_worth"])

                if tax is not None and pbt and pbt > 0:
                    _emit("effective_tax_rate_pct", (tax / pbt) * Decimal(100), ["tax_expense", "pbt"])

                if ctype == "bank":
                    adv = _d(fmap.get("advances"))
                    dep_b = _d(fmap.get("deposits"))
                    opex = _d(fmap.get("operating_expenses"))
                    nii = _d(fmap.get("nii"))
                    if adv is not None and dep_b and dep_b > 0:
                        _emit("cd_ratio_pct", (adv / dep_b) * Decimal(100), ["advances", "deposits"])
                    if opex is not None and nii is not None:
                        tot_inc = nii + (oi or Decimal(0))
                        if tot_inc > 0:
                            _emit("cost_to_income_pct", (opex / tot_inc) * Decimal(100), ["operating_expenses", "nii", "other_income"])

        # Compute cross-sectional `universe_pct_rank` strictly across contemporaneous Nifty 50
        # `index_membership` at `period_end` (eliminating static survivorship bias, [CRIT-05]),
        # deduplicating to latest vintage per `(company_id, period, period_type, metric)` within each bucket.
        _LOWER_IS_BETTER_METRICS = {
            "d_e_ex_leases",
            "ccc_days",
            "other_income_pct_pbt",
            "cost_to_income_pct",
            "beneish_m_score",
            "gnpa_pct",
            "nnpa_pct",
            "effective_tax_rate_pct",
            "cd_ratio_pct",
        }
        latest_ver_by_key: dict[tuple[str, str, str, str, str], int] = {}
        for row in computed_rows:
            k_v = (row["company_id"], row["period"], row["period_type"], row["basis"], row["metric"])
            if row["version"] > latest_ver_by_key.get(k_v, 0):
                latest_ver_by_key[k_v] = row["version"]

        buckets: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
        for row in computed_rows:
            k_v = (row["company_id"], row["period"], row["period_type"], row["basis"], row["metric"])
            if row["version"] != latest_ver_by_key.get(k_v):
                continue
            meta_r = co_meta.get(row["company_id"]) or {}
            if row["value"] is not None and _was_nifty50_member(row["company_id"], row["period_end"]):
                buckets[(row["period"], row["period_type"], row["metric"], str(meta_r.get("company_type", "")))].append(row)
        for (_p, _pt, metric_name, _ct), bucket in buckets.items():
            n = len(bucket)
            if n < 2:
                continue
            invert = metric_name in _LOWER_IS_BETTER_METRICS
            ordered = sorted(bucket, key=lambda r: r["value"], reverse=invert)
            for idx, r in enumerate(ordered):
                r["universe_pct_rank"] = _q((Decimal(idx) / Decimal(n - 1)) * Decimal(100))

        if computed_rows:
            await cur.executemany(
                """
                INSERT INTO ratios (
                    company_id, period, period_type, basis, metric, value, status,
                    universe_pct_rank, formula_version, inputs, available_from, version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (company_id, period, period_type, basis, metric, version)
                DO UPDATE SET
                    value = EXCLUDED.value,
                    status = EXCLUDED.status,
                    universe_pct_rank = EXCLUDED.universe_pct_rank,
                    formula_version = EXCLUDED.formula_version,
                    inputs = EXCLUDED.inputs,
                    available_from = EXCLUDED.available_from
                """,
                [
                    (
                        row["company_id"],
                        row["period"],
                        row["period_type"],
                        row["basis"],
                        row["metric"],
                        row["value"],
                        row["status"],
                        row.get("universe_pct_rank"),
                        row["formula_version"],
                        json.dumps(row["inputs"]),
                        row["available_from"],
                        row["version"],
                    )
                    for row in computed_rows
                ],
            )
            written = len(computed_rows)

        await conn.commit()
    return written


async def refresh_metric_coverage_matrix(dsn: str | None = None) -> tuple[int, str]:
    """
    Recompute `metric_coverage_matrix` from live PostgreSQL tables (`financials`,
    `rpt_transactions`, `shareholding`, `documents`) and publish a fresh `data_versions`
    snapshot ID.

    Ensures every seeded company has explicit coverage rows (`reported` vs
    `unavailable_in_poc`) so Phase 1's S0 abstention gate never hallucinates missing
    filings or qualitative sections.

    Returns:
        Tuple `(total_matrix_rows, version_id)`.

    Example:
        >>> total_rows, version_id = await refresh_metric_coverage_matrix()
        >>> version_id.startswith("v2.6-")
        True
    """
    conn_str = dsn or settings.require_database_url()
    total_rows = 0

    async with (
        await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn,
        conn.cursor() as cur,
    ):
        # 1. Reg-33 P&L coverage per (company_id, period)
        await cur.execute(
            """
            INSERT INTO metric_coverage_matrix (company_id, metric_group, period, status, updated_at)
            SELECT DISTINCT company_id, 'reg33_pl', period, 'reported', NOW()
            FROM financials
            WHERE statement IN ('pl', 'policyholder_pl', 'shareholder_pl')
            ON CONFLICT (company_id, metric_group, period) DO UPDATE SET
                status = EXCLUDED.status, updated_at = NOW()
            """
        )
        # 2. Reg-33 BS/CF coverage per (company_id, period)
        await cur.execute(
            """
            INSERT INTO metric_coverage_matrix (company_id, metric_group, period, status, updated_at)
            SELECT DISTINCT company_id, 'reg33_bs_cf', period, 'reported', NOW()
            FROM financials
            WHERE statement IN ('bs', 'cf')
            ON CONFLICT (company_id, metric_group, period) DO UPDATE SET
                status = EXCLUDED.status, updated_at = NOW()
            """
        )
        # 3. Reg-23(9) RPT coverage
        await cur.execute(
            """
            INSERT INTO metric_coverage_matrix (company_id, metric_group, period, status, updated_at)
            SELECT DISTINCT company_id, 'reg23_9_rpt', half_year_period, 'reported', NOW()
            FROM rpt_transactions
            ON CONFLICT (company_id, metric_group, period) DO UPDATE SET
                status = EXCLUDED.status, updated_at = NOW()
            """
        )
        # 4. Reg-31 Shareholding coverage
        await cur.execute(
            """
            INSERT INTO metric_coverage_matrix (company_id, metric_group, period, status, updated_at)
            SELECT DISTINCT company_id, 'reg31_shp', quarter, 'reported', NOW()
            FROM shareholding
            ON CONFLICT (company_id, metric_group, period) DO UPDATE SET
                status = EXCLUDED.status, updated_at = NOW()
            """
        )
        # 5. Annual Report & Concall PDFs (explicitly mark `unavailable_in_poc` when absent)
        await cur.execute(
            """
            INSERT INTO metric_coverage_matrix (company_id, metric_group, period, status, updated_at)
            SELECT c.company_id, grp.metric_group, 'LATEST',
                   CASE WHEN EXISTS (
                       SELECT 1 FROM documents d
                       WHERE d.company_id = c.company_id AND d.doc_type = grp.doc_type
                   ) THEN 'reported' ELSE 'unavailable_in_poc' END,
                   NOW()
            FROM companies c
            CROSS JOIN (VALUES
                ('annual_report_pdf', 'annual_report'),
                ('concall_pdf', 'concall')
            ) AS grp(metric_group, doc_type)
            ON CONFLICT (company_id, metric_group, period) DO UPDATE SET
                status = EXCLUDED.status, updated_at = NOW()
            """
        )

        await cur.execute("SELECT COUNT(*) AS cnt FROM metric_coverage_matrix")
        row = await cur.fetchone()
        total_rows = int(row["cnt"]) if row else 0

        # Compute deterministic data_version fingerprint across documents + coverage
        await cur.execute("SELECT doc_id, hash FROM documents ORDER BY doc_id")
        doc_rows = await cur.fetchall()
        digest = hashlib.sha256(
            "\n".join(f"{r['doc_id']}:{r['hash']}" for r in doc_rows).encode("utf-8")
        ).hexdigest()[:16]
        version_id = f"v2.6-{date.today().isoformat()}-{digest[:8]}"

        await cur.execute(
            """
            SELECT concepts_corpus_hash FROM data_versions
            WHERE concepts_corpus_hash IS NOT NULL
            ORDER BY loaded_at DESC LIMIT 1
            """
        )
        prev = await cur.fetchone()
        concepts_hash = prev["concepts_corpus_hash"] if prev else None

        await cur.execute(
            """
            INSERT INTO data_versions (version_id, concepts_corpus_hash, notes)
            VALUES (%s, %s, %s)
            ON CONFLICT (version_id) DO UPDATE SET
                concepts_corpus_hash = COALESCE(EXCLUDED.concepts_corpus_hash, data_versions.concepts_corpus_hash),
                notes = EXCLUDED.notes,
                loaded_at = NOW()
            """,
            (
                version_id,
                concepts_hash,
                f"Coverage refresh: {total_rows} matrix rows across {len(doc_rows)} docs",
            ),
        )
        await conn.commit()

    # Best-effort ratio materialization so `ratios` table stays synced with `financials`
    try:
        await materialize_ratios(dsn=dsn)
    except Exception as exc:  # noqa: BLE001 - never break coverage refresh on minimal test DBs
        logging.getLogger(__name__).debug("materialize_ratios skipped: %s", exc)

    return total_rows, version_id


def _infer_company_id_from_path(
    xml_path: Path,
    known_ids: set[str],
    symbol_crosswalk: dict[str, str] | None = None,
) -> str | None:
    """Resolve `company_id` from parent folder (`data/xbrl/INFY/...`) or filename
    (`INFY_...xml`), honoring active/historical NSE ticker rebrands via `symbol_crosswalk`.

    Example:
        >>> _infer_company_id_from_path(
        ...     Path("data/xbrl/INFY/INFY_IF_31-Dec-2025.xml"), {"INFY", "TCS"}
        ... )
        'INFY'
    """
    xwalk = symbol_crosswalk or {}
    parent_up = xml_path.parent.name.upper()
    if parent_up in known_ids:
        return parent_up
    if parent_up in xwalk and xwalk[parent_up] in known_ids:
        return xwalk[parent_up]
    stem_tokens = re.split(r"[^A-Za-z0-9&-]+", xml_path.stem.upper())
    if stem_tokens:
        tok = stem_tokens[0]
        if tok in known_ids:
            return tok
        if tok in xwalk and xwalk[tok] in known_ids:
            return xwalk[tok]
    return None


async def ingest_xbrl_directory(
    xbrl_dir: Path,
    *,
    persist: bool = False,
    dsn: str | None = None,
    available_from: date | None = None,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> dict[str, int]:
    """
    Scan `xbrl_dir` recursively for `.xml` / `.xbrl` NSE filings, auto-detect filing type
    (`Reg-33`, `Reg-23(9) RPT`, `Reg-31 SHP`), parse & reconcile using each company's exact
    taxonomy from `config/nifty50_seed.yaml`, and optionally persist to PostgreSQL.

    Returns:
        Summary counts dict with keys `"files_scanned"`, `"reg33_passed"`,
        `"reg33_quarantined"`, `"reg23_9_parsed"`, `"reg31_parsed"`, and
        `"skipped_unknown_company"`.

    Example:
        >>> summary = await ingest_xbrl_directory(Path("data/xbrl"), persist=True)
        >>> summary["reg33_quarantined"]
        0
    """
    catalog = load_seed_catalog()
    company_meta: dict[str, tuple[TaxonomyType, BasisType, int]] = {
        c.company_id: (c.taxonomy_type, c.default_basis, c.fiscal_year_end_month)
        for c in catalog.companies
    }
    known_ids = set(company_meta)
    symbol_crosswalk: dict[str, str] = {
        c.nse_symbol.upper(): c.company_id.upper() for c in catalog.companies
    }
    for hist in catalog.identifier_history:
        if hist.id_type == "nse_symbol":
            symbol_crosswalk.setdefault(hist.id_value.upper(), hist.company_id.upper())

    summary = {
        "files_scanned": 0,
        "reg33_passed": 0,
        "reg33_quarantined": 0,
        "reg23_9_parsed": 0,
        "reg31_parsed": 0,
        "skipped_unknown_company": 0,
    }
    if not xbrl_dir.exists():
        return summary

    xml_files = sorted(
        p for p in xbrl_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".xml", ".xbrl"}
    )
    total_files = len(xml_files)
    pub_dt = available_from or date.today()
    shared_conn: psycopg.AsyncConnection | None = (
        await psycopg.AsyncConnection.connect(dsn or settings.require_database_url())
        if persist and xml_files
        else None
    )
    try:
        for idx, xml_path in enumerate(xml_files, start=1):
            summary["files_scanned"] += 1
            company_id = _infer_company_id_from_path(xml_path, known_ids, symbol_crosswalk)
            if company_id is None:
                summary["skipped_unknown_company"] += 1
                continue

            # Load optional `.meta.json` PIT sidecar written by `nse_downloader.py` so
            # `available_from` uses the close-to-close PIT date (post-15:30 IST advances to
            # next trading weekday, eliminating intraday earnings look-ahead leakage).
            sidecar: DownloadedXbrlMeta | None = None
            meta_path = xml_path.with_suffix(".meta.json")
            legacy_bse_meta_path = xml_path.with_suffix(".xml.meta.json")
            if meta_path.exists():
                sidecar = DownloadedXbrlMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            elif legacy_bse_meta_path.exists():
                raw_bse_m = json.loads(legacy_bse_meta_path.read_text(encoding="utf-8"))
                fallback_eff = date.fromisoformat(
                    str(raw_bse_m.get("effective_pit_date") or raw_bse_m.get("published_on") or pub_dt.isoformat())[:10]
                )
                sidecar = DownloadedXbrlMeta(
                    company_id=str(raw_bse_m.get("company_id") or company_id),
                    filing_kind="xbrl_reg33",
                    source_endpoint=str(raw_bse_m.get("source") or "bse_legacy"),
                    available_from=fallback_eff,
                    effective_pit_date=fallback_eff,
                    broadcast_timestamp=raw_bse_m.get("broadcast_timestamp"),
                    source_url=str(raw_bse_m.get("source_url") or ""),
                )

            broadcast_ts: datetime | None = None
            if sidecar is not None:
                eff_pit, broadcast_ts = compute_effective_pit_date(
                    sidecar.broadcast_timestamp,
                    sidecar.effective_pit_date or sidecar.available_from,
                )
                effective_pub = eff_pit
            else:
                effective_pub = pub_dt
            source_url = sidecar.source_url if sidecar else None

            taxonomy_type, default_basis, fy_end = company_meta[company_id]
            raw_bytes = read_xbrl_file(xml_path)
            parsed_root = _parse_xml_bytes(raw_bytes)
            kind = (
                sidecar.filing_kind
                if sidecar
                else detect_xbrl_filing_kind(raw_bytes, _root=parsed_root)
            )

            if kind == "xbrl_reg33":
                basis = (
                    sidecar.basis
                    if sidecar and sidecar.basis is not None
                    else infer_basis_from_xbrl(
                        raw_bytes, default_basis=default_basis, _root=parsed_root
                    )
                )
                bundle = parse_reg33_xbrl(
                    raw_bytes,
                    company_id=company_id,
                    taxonomy_type=taxonomy_type,
                    basis=basis,
                    available_from=effective_pub,
                    source_url=source_url,
                    fy_end_month=fy_end,
                    _root=parsed_root,
                )
                if bundle.reconciliation.passed:
                    summary["reg33_passed"] += 1
                    if bundle.rpts:
                        summary["reg23_9_parsed"] += 1
                    status_tag = f"reg33:{basis}:ok"
                else:
                    summary["reg33_quarantined"] += 1
                    status_tag = f"reg33:{basis}:quarantined"
                if persist:
                    await persist_reg33_bundle(
                        bundle, dsn=dsn, broadcast_timestamp=broadcast_ts, conn=shared_conn
                    )
            elif kind == "xbrl_reg23_9":
                bundle_rpt = parse_reg23_9_rpt_xbrl(
                    raw_bytes,
                    company_id=company_id,
                    available_from=effective_pub,
                    source_url=source_url,
                )
                summary["reg23_9_parsed"] += 1
                status_tag = "reg23_9:ok"
                if persist:
                    await persist_reg23_9_bundle(bundle_rpt, dsn=dsn, conn=shared_conn)
            else:
                bundle_shp = parse_reg31_shp_xbrl(
                    raw_bytes,
                    company_id=company_id,
                    available_from=effective_pub,
                    source_url=source_url,
                    fy_end_month=fy_end,
                )
                summary["reg31_parsed"] += 1
                status_tag = "reg31:ok"
                if persist:
                    await persist_reg31_bundle(
                        bundle_shp, dsn=dsn, broadcast_timestamp=broadcast_ts, conn=shared_conn
                    )

            # Emit progress every 10 files (plus final file) to keep CLI output concise.
            if on_progress is not None and (idx % 10 == 0 or idx == total_files):
                on_progress(idx, total_files, xml_path.name, status_tag)
    finally:
        if shared_conn is not None:
            await shared_conn.close()

    return summary
