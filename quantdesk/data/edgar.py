"""SEC EDGAR: recent filings and a Form 4 insider summary.

SEC requires a User-Agent naming the client and a contact (SEC_USER_AGENT in .env). Without one every method
returns empty results and records a warning instead of calling sec.gov. Network or parse failures also degrade to
empty results with a warning, because filings are context, not a reason to stop a scan.
"""
from __future__ import annotations

import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import httpx

from quantdesk.types import Filing, InsiderSummary

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
TICKERS_MAX_AGE = timedelta(days=7)
MIN_INTERVAL = 0.125                 # seconds between requests: 8/s, under SEC's 10/s limit
MAX_FORM4 = 20
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
NY = ZoneInfo("America/New_York")

BASE_FORMS = {"8-K", "10-Q", "10-K", "4", "S-1", "SC 13D", "SC 13G", "SCHEDULE 13D", "SCHEDULE 13G"}
FORMS = BASE_FORMS | {f + "/A" for f in BASE_FORMS}
ITEMS_8K = {
    "1.01": "material agreement", "1.02": "agreement terminated", "1.03": "bankruptcy", "2.01": "acquisition/disposal",
    "2.02": "results of operations", "2.03": "new debt obligation", "2.05": "restructuring costs",
    "2.06": "impairment", "3.01": "delisting notice", "4.01": "auditor change", "4.02": "non-reliance on financials",
    "5.01": "change in control", "5.02": "officer/director change", "5.03": "bylaws/charter amendment",
    "5.07": "shareholder vote", "7.01": "Reg FD disclosure", "8.01": "other events", "9.01": "exhibits",
}

NO_UA_WARNING = "SEC_USER_AGENT is empty: EDGAR filings and Form 4 insider data unavailable"


def _today_ny() -> date:
    return datetime.now(NY).date()


class Edgar:
    """EDGAR client. Caches the ticker->CIK map for a week and Form 4 XML forever (filings are immutable) under
    `cache_dir/edgar/`; submissions are cached in memory for the life of the instance.

    `warnings` collects human-readable problems (for DataPack.warnings). `client`, `sleep`, `clock` and `today`
    exist so tests can run without the network.
    """

    def __init__(self, user_agent: str, cache_dir: Path | str, *, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 today: Callable[[], date] = _today_ny):
        self.user_agent = (user_agent or "").strip()
        self.cache_dir = Path(cache_dir) / "edgar"
        self.warnings: list[str] = []
        self._client = client
        self._sleep = sleep
        self._clock = clock
        self._today = today
        self._last_request = float("-inf")
        self._tickers: dict[str, int] | None = None
        self._subs: dict[int, dict] = {}
        if not self.user_agent:
            self._warn(NO_UA_WARNING)

    @classmethod
    def from_env(cls, cache_dir: Path | str | None = None, **kw) -> "Edgar":
        """Build from SEC_USER_AGENT in the environment or .env; cache defaults to <data_dir>/cache."""
        from quantdesk import config

        config.load_env()
        if cache_dir is None:
            cache_dir = config.load().data_dir / "cache"
        return cls(os.environ.get("SEC_USER_AGENT", ""), cache_dir, **kw)

    @property
    def enabled(self) -> bool:
        return bool(self.user_agent)

    def _warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)
            log.warning(msg)

    # ------------------------------------------------------------------ http
    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(20.0, connect=10.0), follow_redirects=True)
        return self._client

    def _get(self, url: str) -> httpx.Response:
        """Rate-limited GET; retries 429/5xx/transport errors with backoff (max 3), raises on other statuses."""
        last = ""
        for attempt in range(MAX_RETRIES + 1):
            wait = self._last_request + MIN_INTERVAL - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            try:
                r = self._http().get(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"})
            except httpx.TransportError as e:
                last = type(e).__name__
            else:
                if r.status_code == 200:
                    return r
                last = f"HTTP {r.status_code}"
                if r.status_code not in RETRY_STATUS:
                    break
            if attempt < MAX_RETRIES:
                self._sleep(2.0 ** attempt)
        raise RuntimeError(f"GET {url} failed: {last}")

    # ------------------------------------------------------------------ lookups
    def _ticker_map(self) -> dict[str, int]:
        if self._tickers is not None:
            return self._tickers
        path = self.cache_dir / "company_tickers.json"
        raw = None
        if path.exists() and time.time() - path.stat().st_mtime < TICKERS_MAX_AGE.total_seconds():
            try:
                raw = json.loads(path.read_text())
            except ValueError:
                raw = None
        if raw is None:
            text = self._get(TICKERS_URL).text
            raw = json.loads(text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        rows = raw.values() if isinstance(raw, dict) else raw
        self._tickers = {str(r["ticker"]).upper(): int(r["cik_str"]) for r in rows}
        return self._tickers

    def cik(self, symbol: str) -> int | None:
        """CIK for a ticker (BRK.B and BRK-B both work), or None if SEC does not list it."""
        m = self._ticker_map()
        s = symbol.upper()
        return m.get(s) or m.get(s.replace(".", "-")) or m.get(s.replace("-", "."))

    def _submissions(self, cik: int) -> dict:
        if cik not in self._subs:
            self._subs[cik] = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        return self._subs[cik]

    def _company(self, symbol: str) -> tuple[int, dict] | None:
        """(cik, submissions) for an operating company; None for ETFs/funds and unknown symbols."""
        cik = self.cik(symbol)
        if cik is None:
            return None
        subs = self._submissions(cik)
        if (subs.get("entityType") or "").lower() != "operating":
            return None
        return cik, subs

    @staticmethod
    def _recent_rows(subs: dict, since: date):
        rec = (subs.get("filings") or {}).get("recent") or {}
        forms = rec.get("form") or []
        for i, form in enumerate(forms):
            filed = date.fromisoformat(rec["filingDate"][i])
            if filed < since:
                continue
            yield {k: (v[i] if i < len(v) else "") for k, v in rec.items() if isinstance(v, list)} | {
                "form": form, "filed": filed}

    # ------------------------------------------------------------------ public
    def recent_filings(self, symbol: str, days: int = 30) -> list[Filing]:
        """8-K, 10-Q, 10-K, 4, S-1 and 13D/G filings (and their amendments) in the last `days`, newest first."""
        if not self.enabled:
            return []
        try:
            co = self._company(symbol)
            if co is None:
                return []
            cik, subs = co
            out = []
            for row in self._recent_rows(subs, self._today() - timedelta(days=days)):
                if row["form"] not in FORMS:
                    continue
                acc = str(row.get("accessionNumber", "")).replace("-", "")
                doc = row.get("primaryDocument") or ""
                url = ARCHIVE_URL.format(cik=cik, acc=acc, doc=doc) if acc and doc else ""
                out.append(Filing(form=row["form"], filed=row["filed"], title=_title(row), url=url))
            out.sort(key=lambda f: f.filed, reverse=True)
            return out
        except Exception as e:
            self._warn(f"EDGAR filings for {symbol} unavailable: {type(e).__name__}: {e}")
            return []

    def insider_summary(self, symbol: str, days: int = 90) -> InsiderSummary:
        """Open-market insider buys (code P) and sells (code S) from up to 20 recent Form 4s.

        buys/sells count Form 4 filings with at least one such transaction; net_shares = shares bought - sold.
        Grants, option exercises, gifts and tax withholding are ignored.
        """
        summary = InsiderSummary(window_days=days)
        if not self.enabled:
            summary.notes.append(NO_UA_WARNING)
            return summary
        try:
            co = self._company(symbol)
            if co is None:
                return summary
            cik, subs = co
            rows = [r for r in self._recent_rows(subs, self._today() - timedelta(days=days)) if r["form"] == "4"]
            trades: list[dict] = []
            for row in rows[:MAX_FORM4]:
                xml = self._form4_xml(cik, row)
                if xml is None:
                    continue
                tx = parse_form4(xml)
                codes = {t["code"] for t in tx}
                summary.buys += "P" in codes
                summary.sells += "S" in codes
                for t in tx:
                    if t["code"] in ("P", "S"):
                        summary.net_shares += t["shares"] if t["code"] == "P" else -t["shares"]
                        trades.append(t)
            summary.notes.extend(_insider_notes(trades))
            return summary
        except Exception as e:
            msg = f"EDGAR Form 4 for {symbol} unavailable: {type(e).__name__}: {e}"
            self._warn(msg)
            summary.notes.append(msg)
            return summary

    def _form4_xml(self, cik: int, row: dict) -> str | None:
        acc = str(row.get("accessionNumber", "")).replace("-", "")
        doc = str(row.get("primaryDocument") or "")
        if not acc or not doc.lower().endswith(".xml"):
            return None
        doc = doc.rsplit("/", 1)[-1]             # "xslF345X05/form4.xml" is the rendered view; raw XML is beside it
        path = self.cache_dir / "form4" / f"{acc}.xml"
        if path.exists():
            return path.read_text(encoding="utf-8")
        text = self._get(ARCHIVE_URL.format(cik=cik, acc=acc, doc=doc)).text
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text


def _title(row: dict) -> str:
    if row["form"].startswith("8-K") and row.get("items"):
        items = [i.strip() for i in str(row["items"]).split(",") if i.strip()]
        named = [f"{i} {ITEMS_8K[i]}" if i in ITEMS_8K else i for i in items if i != "9.01"]
        return "items " + "; ".join(named or items)
    return str(row.get("primaryDocDescription") or "").strip()


def _text(el: ET.Element | None, path: str) -> str:
    if el is None:
        return ""
    found = el.find(path)
    return (found.text or "").strip() if found is not None and found.text else ""


def parse_form4(xml: str) -> list[dict]:
    """Non-derivative transactions from a Form 4 ownershipDocument:
    [{owner, title, date, code, shares, price, acquired, plan_10b5_1}]."""
    root = ET.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    if root.tag != "ownershipDocument":
        root = root.find(".//ownershipDocument")
        if root is None:
            return []
    owner_el = root.find("reportingOwner")
    owner = _text(owner_el, "reportingOwnerId/rptOwnerName")
    rel = owner_el.find("reportingOwnerRelationship") if owner_el is not None else None
    title = _text(rel, "officerTitle")
    if not title and rel is not None:
        flags = [n for n, tag in (("Director", "isDirector"), ("10% owner", "isTenPercentOwner"))
                 if _text(rel, tag).lower() in ("1", "true")]
        title = ", ".join(flags)
    plan = _text(root, "aff10b5One").lower() in ("1", "true")
    out = []
    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        try:
            shares = float(_text(tx, "transactionAmounts/transactionShares/value") or 0)
        except ValueError:
            shares = 0.0
        try:
            price = float(_text(tx, "transactionAmounts/transactionPricePerShare/value") or "nan")
        except ValueError:
            price = float("nan")
        out.append({"owner": owner, "title": title, "date": _text(tx, "transactionDate/value"),
                    "code": _text(tx, "transactionCoding/transactionCode").upper(), "shares": shares,
                    "price": price, "acquired": _text(tx, "transactionAmounts/transactionAcquiredDisposedCode/value"),
                    "plan_10b5_1": plan})
    return out


def _insider_notes(trades: list[dict], top: int = 5) -> list[str]:
    """One line per insider and side, largest first: 'Cook Tim (CEO) sold 120,000 sh on 2 days (10b5-1)'."""
    agg: dict[tuple[str, str], dict] = {}
    for t in trades:
        key = (t["owner"], t["code"])
        a = agg.setdefault(key, {"title": t["title"], "shares": 0.0, "usd": 0.0, "dates": set(), "plan": False})
        a["shares"] += t["shares"]
        if t["price"] == t["price"]:
            a["usd"] += t["shares"] * t["price"]
        a["dates"].add(t["date"])
        a["plan"] = a["plan"] or t["plan_10b5_1"]
    lines = []
    for (owner, code), a in sorted(agg.items(), key=lambda kv: -kv[1]["shares"])[:top]:
        who = f"{owner} ({a['title']})" if a["title"] else owner
        verb = "bought" if code == "P" else "sold"
        usd = f" (~${a['usd'] / 1e6:,.1f}M)" if a["usd"] >= 1e5 else ""
        last = max(a["dates"]) if a["dates"] else "?"
        plan = ", 10b5-1 plan" if a["plan"] else ""
        lines.append(f"{who} {verb} {a['shares']:,.0f} sh{usd}, last {last}{plan}")
    return lines
