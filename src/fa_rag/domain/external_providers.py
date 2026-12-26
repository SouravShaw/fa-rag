"""
Provider-Abstracted Live External Integrations & Deterministic Calculator (Spec v2.6 §4.1 & §6.5).

Includes:
1. **Trusted Indian Financial News Provider (`fetch_trusted_indian_news`):**
   - Queries trusted Indian financial news RSS feeds (site-filtered Google News RSS for
     Economic Times, Business Standard, LiveMint, Moneycontrol, Reuters, Bloomberg) with
     explicit timeout, circuit breaker, strict `published_on <= as_of` PIT filtering, and
     downstream `filter_trusted_news_items` domain allowlist enforcement.
2. **Live NSE Intraday Quote Provider (`fetch_nse_live_quote`):**
   - Fetches live NSE equity last-traded price (`/api/quote-equity`) ONLY when
     `needs_live_price=True` AND `as_of >= date.today()` (strictly disabled on historical
     back-dated `:as_of` queries to guarantee zero look-ahead leakage).
   - Uses a short TTL cache, explicit timeout, and circuit breaker, degrading silently to
     the cached PostgreSQL Bhavcopy close (`prices` table) on any network failure.
3. **Deterministic Whitelisted Calculator (`run_whitelisted_calculator`):**
   - Zero-LLM-arithmetic calculator exposed to both the Research Planner (`research_tools.py`)
     and local MCP server (`mcp_server.py`) supporting `cagr`, `pct_change`, `delta`,
     `dupont`, `reverse_dcf`, `bank_core_pabv`, and `sotp`.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import urllib.parse
from collections import OrderedDict
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
from lxml import etree as lxml_etree

from fa_rag.config import settings
from fa_rag.domain.camel import TRUSTED_INDIAN_NEWS_DOMAINS

_SAFE_RSS_PARSER = lxml_etree.XMLParser(
    resolve_entities=False,
    no_network=True,
    huge_tree=False,
    recover=False,
)

logger = logging.getLogger(__name__)

_NSE_QUOTE_URL = "https://www.nseindia.in/api/quote-equity"
_NSE_HOME_URL = "https://www.nseindia.in/"
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, application/xml, text/xml, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

_PRIMARY_NEWS_SITES = (
    "economictimes.indiatimes.com",
    "business-standard.com",
    "livemint.com",
    "moneycontrol.com",
)


class _SimpleCircuitBreaker:
    """Lightweight failure-counting circuit breaker so slow/blocked APIs fail fast."""

    def __init__(self, *, max_failures: int = 3, cooldown_seconds: float = 120.0) -> None:
        self._max_failures = max_failures
        self._cooldown = cooldown_seconds
        self._failures = 0
        self._opened_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self._opened_until

    def record_success(self) -> None:
        self._failures = 0
        self._opened_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._max_failures:
            self._opened_until = time.monotonic() + self._cooldown
            self._failures = 0


_NEWS_CB = _SimpleCircuitBreaker(max_failures=3, cooldown_seconds=120.0)
_QUOTE_CB = _SimpleCircuitBreaker(max_failures=3, cooldown_seconds=120.0)
_QUOTE_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_QUOTE_CACHE_MAX_SIZE = 256
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_COLLAPSE_RE = re.compile(r"\s+")
_NEWS_HTTP_CLIENT: httpx.Client | None = None
_NSE_ASYNC_CLIENT: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _get_news_http_client() -> httpx.Client:
    global _NEWS_HTTP_CLIENT
    if _NEWS_HTTP_CLIENT is None or _NEWS_HTTP_CLIENT.is_closed:
        _NEWS_HTTP_CLIENT = httpx.Client(
            headers=_HTTP_HEADERS,
            timeout=settings.news_timeout_seconds,
            follow_redirects=True,
        )
    return _NEWS_HTTP_CLIENT


def _get_nse_async_client() -> httpx.AsyncClient:
    global _NSE_ASYNC_CLIENT
    loop = asyncio.get_running_loop()
    if (
        _NSE_ASYNC_CLIENT is None
        or _NSE_ASYNC_CLIENT[0] is not loop
        or _NSE_ASYNC_CLIENT[0].is_closed()
        or _NSE_ASYNC_CLIENT[1].is_closed
    ):
        client = httpx.AsyncClient(
            headers={**_HTTP_HEADERS, "Referer": _NSE_HOME_URL},
            timeout=httpx.Timeout(settings.live_quote_timeout_seconds),
            follow_redirects=True,
        )
        _NSE_ASYNC_CLIENT = (loop, client)
    return _NSE_ASYNC_CLIENT[1]


def _extract_source_url(item: Any) -> str:
    """Resolve the publisher URL from an RSS `<item>` (`<source url=...>` or `<link>`)."""
    source_el = item.find("source")
    link_el = item.find("link")
    link_text = (link_el.text or "").strip() if link_el is not None else ""
    src_url = (source_el.attrib.get("url") or "").strip() if source_el is not None else ""

    # Google News `<link>` is news.google.com; prefer the canonical publisher `<source url=...>`
    # when its host is allowlisted so `filter_trusted_news_items` can verify the domain cleanly.
    if link_text:
        host = urllib.parse.urlparse(link_text).netloc.lower().removeprefix("www.")
        if any(host == d or host.endswith(f".{d}") for d in TRUSTED_INDIAN_NEWS_DOMAINS):
            return link_text
    if src_url:
        host = urllib.parse.urlparse(src_url).netloc.lower().removeprefix("www.")
        if any(host == d or host.endswith(f".{d}") for d in TRUSTED_INDIAN_NEWS_DOMAINS):
            return src_url
    return link_text or src_url


def parse_rss_news_xml(
    xml_text: str,
    *,
    as_of: date,
    days: int = 90,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Parse an RSS 2.0 XML payload into PIT-safe raw news dicts (`published_on <= as_of`)."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = lxml_etree.fromstring(xml_text.encode("utf-8"), parser=_SAFE_RSS_PARSER)
    except (lxml_etree.XMLSyntaxError, ValueError):
        return []

    cutoff = as_of - timedelta(days=max(1, min(days, 90)))
    results: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        url = _extract_source_url(item)
        if not title or not url:
            continue

        pub_date = as_of
        if pub_raw:
            try:
                pub_date = parsedate_to_datetime(pub_raw).date()
            except (TypeError, ValueError):
                pub_date = as_of

        # Strict PIT & recency window
        if pub_date > as_of or pub_date < cutoff:
            continue

        # Strip simple HTML tags from RSS summary text
        clean_desc = desc
        if "<" in clean_desc and ">" in clean_desc:
            clean_desc = _HTML_TAG_RE.sub(" ", clean_desc)
            clean_desc = _WS_COLLAPSE_RE.sub(" ", clean_desc).strip()

        results.append(
            {
                "title": title,
                "text": clean_desc or title,
                "url": url,
                "published_on": pub_date.isoformat(),
            }
        )
        if len(results) >= limit:
            break
    return results


def fetch_trusted_indian_news(
    company_id: str,
    topic: str,
    days: int,
    as_of: date,
) -> list[dict[str, Any]]:
    """
    Synchronous `NewsProviderFn` fetching recent trusted Indian financial news via
    site-restricted RSS search with timeout & circuit-breaker protection.

    Always enforces `published_on <= as_of` and returns `[]` cleanly when offline.
    """
    if not settings.enable_live_news or not _NEWS_CB.allow():
        return []

    sites_clause = " OR ".join(f"site:{d}" for d in _PRIMARY_NEWS_SITES)
    clean_topic = (topic or "earnings").strip()[:80]
    query = f"{company_id} {clean_topic} ({sites_clause}) when:{max(7, min(days, 90))}d"
    url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode({"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    )
    try:
        client = _get_news_http_client()
        resp = client.get(url, timeout=settings.news_timeout_seconds)
        resp.raise_for_status()
        items = parse_rss_news_xml(resp.text, as_of=as_of, days=days, limit=8)
        _NEWS_CB.record_success()
        return items
    except (httpx.HTTPError, ValueError, OSError) as exc:
        _NEWS_CB.record_failure()
        logger.debug("Live trusted news fetch skipped for %s (%s: %s)", company_id, type(exc).__name__, exc)
        return []


async def fetch_nse_live_quote(
    nse_symbol: str,
    *,
    as_of: date,
) -> dict[str, Any] | None:
    """
    Fetch live NSE cash-market quote (`lastPrice`, `trade_date`, `price_source='nse_live_quote'`).

    PIT Invariant:
    - Strictly refuses to fetch live prices when `as_of < date.today()` so historical
      back-dated queries NEVER suffer look-ahead leakage.
    - Returns `None` on network/API failure so callers seamlessly fall back to PostgreSQL
      Bhavcopy SQL closes (`prices` table).
    """
    if not settings.enable_live_quotes or as_of < date.today() or not _QUOTE_CB.allow():
        return None

    sym = nse_symbol.strip().upper()
    now = time.monotonic()
    cached = _QUOTE_CACHE.get(sym)
    if cached is not None and cached[0] > now:
        _QUOTE_CACHE.move_to_end(sym)
        return dict(cached[1])

    try:
        client = _get_nse_async_client()
        timeout = httpx.Timeout(settings.live_quote_timeout_seconds)
        if not client.cookies:
            await client.get(_NSE_HOME_URL, timeout=timeout)
        resp = await client.get(_NSE_QUOTE_URL, params={"symbol": sym}, timeout=timeout)
        if resp.status_code in (401, 403):
            await client.get(_NSE_HOME_URL, timeout=timeout)
            resp = await client.get(_NSE_QUOTE_URL, params={"symbol": sym}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()

        price_info = payload.get("priceInfo") or {}
        last_price = price_info.get("lastPrice")
        if last_price is None or float(last_price) <= 0:
            return None

        meta = payload.get("metadata") or {}
        quote = {
            "nse_symbol": sym,
            "close": float(last_price),
            "adj_close": float(last_price),
            "trade_date": date.today(),
            "series": str(meta.get("series") or "EQ"),
            "price_source": "nse_live_quote",
            "change_pct": (
                float(price_info["pChange"]) if price_info.get("pChange") is not None else None
            ),
        }
        _QUOTE_CACHE[sym] = (now + settings.live_quote_cache_ttl_seconds, quote)
        _QUOTE_CACHE.move_to_end(sym)
        if len(_QUOTE_CACHE) > _QUOTE_CACHE_MAX_SIZE:
            expired = [k for k, (exp, _) in _QUOTE_CACHE.items() if exp <= now]
            for k in expired:
                _QUOTE_CACHE.pop(k, None)
            while len(_QUOTE_CACHE) > _QUOTE_CACHE_MAX_SIZE:
                _QUOTE_CACHE.popitem(last=False)
        _QUOTE_CB.record_success()
        return dict(quote)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        _QUOTE_CB.record_failure()
        logger.debug("NSE live quote fallback to Bhavcopy SQL for %s (%s: %s)", sym, type(exc).__name__, exc)
        return None


# =====================================================================
# DETERMINISTIC WHITELISTED CALCULATOR (Spec §6.5)
# =====================================================================

CalculatorOp = Literal[
    "cagr",
    "pct_change",
    "delta",
    "dupont",
    "reverse_dcf",
    "bank_core_pabv",
    "sotp",
]


def run_whitelisted_calculator(op: CalculatorOp, params: dict[str, Any]) -> dict[str, Any]:
    """
    Execute a deterministic whitelisted financial calculation (Zero LLM Arithmetic).

    Guards against division-by-zero, negative denominators, and invalid inputs,
    returning `{op, status, result, unit, working}`.
    """
    if op == "cagr":
        start = float(params["start_value"])
        end = float(params["end_value"])
        years = float(params["years"])
        if start <= 0 or end <= 0 or years <= 0:
            return {
                "op": op,
                "status": "nm_negative_denom",
                "result": None,
                "unit": "pct",
                "working": "CAGR is N/M when start_value, end_value, or years <= 0.",
            }
        val = ((end / start) ** (1.0 / years) - 1.0) * 100.0
        return {
            "op": op,
            "status": "computed",
            "result": round(val, 2),
            "unit": "pct",
            "working": f"(({end:.2f} / {start:.2f})^(1/{years:.2f}) - 1) * 100 = {val:.2f}%",
        }

    if op in ("pct_change", "delta"):
        frm = float(params["from_value"])
        to = float(params["to_value"])
        abs_d = to - frm
        direction = "flat" if abs(abs_d) < 1e-9 else ("up" if abs_d > 0 else "down")
        pct_d = ((abs_d / abs(frm)) * 100.0) if abs(frm) > 1e-9 else None
        return {
            "op": op,
            "status": "computed",
            "result": {
                "abs_delta": round(abs_d, 4),
                "pct_delta": round(pct_d, 2) if pct_d is not None else None,
                "direction": direction,
            },
            "unit": "delta",
            "working": f"to ({to:.4f}) - from ({frm:.4f}) = {abs_d:+.4f}",
        }

    if op == "dupont":
        npm = float(params["net_margin_pct"])
        ato = float(params["asset_turnover"])
        em = float(params["equity_multiplier"])
        roe = npm * ato * em
        return {
            "op": op,
            "status": "computed",
            "result": round(roe, 2),
            "unit": "pct",
            "working": f"ROE = Net Margin ({npm:.2f}%) * Asset Turnover ({ato:.2f}x) * Equity Mult ({em:.2f}x) = {roe:.2f}%",
        }

    if op == "reverse_dcf":
        # Enforce Firm-vs-Equity cash-flow & discount-rate consistency ([CRITICAL-5]):
        # - Firm Valuation: Enterprise Value (`enterprise_value` or `market_cap + net_debt`) paired
        #   with Unlevered FCFF (`base_fcff` or `base_fcf + after_tax_interest`) at WACC (`wacc_pct`).
        # - Equity Valuation: `market_cap` paired with Levered FCFE (`base_fcfe`) at `cost_of_equity_pct`.
        from fa_rag.domain.compute import solve_reverse_dcf_fcf_cagr

        term_g_pct = float(params.get("terminal_g_pct", 5.0))
        years = int(params.get("years", 10))
        if "cost_of_equity_pct" in params and "base_fcfe" in params:
            target_val = float(params["market_cap"])
            base_cf = float(params["base_fcfe"])
            disc_pct = float(params["cost_of_equity_pct"])
            mode_lbl = "Equity FCFE / Cost of Equity"
        else:
            net_debt = float(params.get("net_debt", 0.0))
            if "enterprise_value" in params:
                target_val = float(params["enterprise_value"])
            else:
                target_val = float(params["market_cap"]) + net_debt
            # Ind AS 7 (Para 31-33) default: Indian non-financial corporates classify Interest Paid
            # under Financing Activities (CFF), so CFO - |CapEx| already adds back 100% of Finance Costs
            # and includes the interest tax shield `t * I` -> `FCFF = (CFO - |CapEx|) - t * I` ([CRIT-01]).
            # If caller explicitly supplies US-GAAP `after_tax_interest` (or `cfo_includes_interest_paid=True`),
            # add back `I * (1 - t)`.
            raw_base = float(params.get("base_fcff", params.get("base_fcf", 0.0)))
            cfo_includes_int = bool(params.get("cfo_includes_interest_paid", False))
            if "base_fcff" in params:
                base_cf = raw_base
            elif "interest_tax_shield" in params:
                base_cf = raw_base - abs(float(params["interest_tax_shield"]))
            elif "finance_costs" in params and not cfo_includes_int:
                eff_tax_dec = min(max(float(params.get("tax_rate_pct", 25.17)) / 100.0, 0.0), 0.40)
                base_cf = raw_base - (abs(float(params["finance_costs"])) * eff_tax_dec)
            else:
                after_tax_int = float(params.get("after_tax_interest", 0.0))
                base_cf = raw_base + after_tax_int
            disc_pct = float(params["wacc_pct"])
            mode_lbl = "Firm FCFF / WACC (EV)"

        implied = solve_reverse_dcf_fcf_cagr(
            enterprise_value_cr=target_val,
            base_fcf_cr=base_cf,
            wacc_pct=disc_pct,
            terminal_growth_pct=term_g_pct,
            horizon_years=years,
        )
        if implied is None:
            return {
                "op": op,
                "status": "nm_negative_denom",
                "result": None,
                "unit": "pct",
                "working": "Reverse-DCF requires positive EV/MCap, positive base FCFF/FCFE, and discount_rate > terminal_g + 0.5%.",
            }
        return {
            "op": op,
            "status": "computed",
            "result": implied,
            "unit": "pct",
            "working": (
                f"[{mode_lbl}] Implied {years}Y CF CAGR = {implied:.2f}% at r={disc_pct:.2f}%, "
                f"terminal_g={term_g_pct:.2f}%, base_cf={base_cf:.2f}, target_val={target_val:.2f}"
            ),
        }

    if op == "bank_core_pabv":
        parent_mcap = float(params["parent_market_cap"])
        sub_val_post_disc = float(params.get("subsidiary_value_post_discount", 0.0))
        sub_book_cost = float(params.get("subsidiary_book_carrying_value", 0.0))
        net_worth = float(params["standalone_net_worth"])
        net_npa = float(params.get("net_npa", 0.0))
        adj_bv = net_worth - sub_book_cost - net_npa
        core_mcap = parent_mcap - sub_val_post_disc
        if adj_bv <= 0 or core_mcap <= 0:
            return {
                "op": op,
                "status": "nm_negative_denom",
                "result": None,
                "unit": "x",
                "working": "Core Bank P/ABV is N/M when adjusted book value or core mcap <= 0.",
            }
        pabv = core_mcap / adj_bv
        return {
            "op": op,
            "status": "computed",
            "result": round(pabv, 2),
            "unit": "x",
            "working": (
                f"({parent_mcap:.2f} - {sub_val_post_disc:.2f}) / "
                f"({net_worth:.2f} - {sub_book_cost:.2f} - {net_npa:.2f}) = {pabv:.2f}x"
            ),
        }

    if op == "sotp":
        parent_mcap = float(params["parent_market_cap"])
        holdings = params.get("holdings") or []
        disc_pct = float(params.get("holdco_discount_pct", 20.0))
        disc_mult = max(0.0, 1.0 - disc_pct / 100.0)
        gross_sub_val = 0.0
        for h in holdings:
            gross_sub_val += float(h["market_cap"]) * (float(h["stake_pct"]) / 100.0)
        post_disc_sub = gross_sub_val * disc_mult
        implied_core = parent_mcap - post_disc_sub
        return {
            "op": op,
            "status": "computed",
            "result": {
                "gross_listed_subs_value": round(gross_sub_val, 2),
                "post_discount_subs_value": round(post_disc_sub, 2),
                "implied_core_value": round(implied_core, 2),
                "holdco_discount_pct": disc_pct,
            },
            "unit": "inr_crore",
            "working": (
                f"Parent MCap ({parent_mcap:.2f}) - Subs ({gross_sub_val:.2f} * (1 - {disc_pct:.1f}%)) "
                f"= Implied Core {implied_core:.2f} Cr"
            ),
        }

    raise ValueError(f"Unsupported calculator op: {op!r}")
