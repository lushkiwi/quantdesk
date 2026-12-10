"""Alpaca market data: adjusted daily bars (CSV-cached per symbol) and news.

Bars follow the shared convention: tz-naive DatetimeIndex at the NY trading date, ascending, unique, float columns
open high low close volume, adjusted for splits and dividends (adjustment=all).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import date, datetime, time as dtime, timedelta
from html import unescape
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from quantdesk.types import NewsItem

log = logging.getLogger(__name__)

DATA_URL = "https://data.alpaca.markets"
NY = ZoneInfo("America/New_York")
COLUMNS = ["open", "high", "low", "close", "volume"]
BAR_FIELDS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
CLOSE_CUTOFF = dtime(16, 15)        # a bar dated today is partial until this NY time
OVERLAP_DAYS = 7                    # calendar days refetched on refresh
MAX_OVERLAP_DIFF = 0.005            # > 0.5% disagreement on the overlap -> adjustments changed, refetch all
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 3


class AlpacaError(RuntimeError):
    """A request to Alpaca failed (4xx, or still failing after the retries)."""


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)


class AlpacaData:
    """Client for Alpaca's market-data API.

    `clock` returns the current time (tz-aware) and `sleep` waits between retries; both exist so tests can control
    them. `client` lets tests inject an httpx.Client with a mock transport.
    """

    def __init__(self, key: str, secret: str, cache_dir: Path | str, *, client: httpx.Client | None = None,
                 clock: Callable[[], datetime] | None = None, sleep: Callable[[float], None] = time.sleep,
                 base_url: str = DATA_URL):
        if not key or not secret:
            raise ValueError("Alpaca key and secret are required (ALPACA_KEY / ALPACA_SECRET in .env)")
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.cache_dir = Path(cache_dir)
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))
        self._clock = clock or (lambda: datetime.now(NY))
        self._sleep = sleep

    @classmethod
    def from_env(cls, cache_dir: Path | str | None = None, **kw) -> "AlpacaData":
        """Build from ALPACA_KEY / ALPACA_SECRET in the environment or .env; cache defaults to <data_dir>/cache."""
        from quantdesk import config

        config.load_env()
        if cache_dir is None:
            cache_dir = config.load().data_dir / "cache"
        return cls(os.environ.get("ALPACA_KEY", ""), os.environ.get("ALPACA_SECRET", ""), cache_dir, **kw)

    # ------------------------------------------------------------------ http
    def _get(self, path: str, params: dict) -> dict:
        """GET with retries on 429/5xx/transport errors (exponential backoff, max 3 retries); 4xx raise at once."""
        url = f"{self.base_url}{path}"
        last = ""
        for attempt in range(MAX_RETRIES + 1):
            try:
                r = self._client.get(url, params=params, headers=self._headers)
            except httpx.TransportError as e:
                last = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:
                    raise AlpacaError(f"GET {path} failed: {last}")
            if attempt < MAX_RETRIES:
                self._sleep(2.0 ** attempt)
        raise AlpacaError(f"GET {path} failed after {MAX_RETRIES} retries: {last}")

    # ------------------------------------------------------------------ bars
    def _now_ny(self) -> datetime:
        now = self._clock()
        return now.astimezone(NY) if now.tzinfo else now.replace(tzinfo=NY)

    def _fetch(self, symbol: str, start: date) -> pd.DataFrame:
        """Fetch every page of daily bars from `start` to the latest and drop a partial bar for today."""
        params = {"symbols": symbol, "timeframe": "1Day", "start": start.isoformat(), "adjustment": "all",
                  "feed": "sip", "limit": 10000}
        rows: list[dict] = []
        token = None
        while True:
            if token:
                params["page_token"] = token
            body = self._get("/v2/stocks/bars", params)
            rows.extend((body.get("bars") or {}).get(symbol) or [])
            token = body.get("next_page_token")
            if not token:
                break
        if not rows:
            return _empty_bars()
        df = pd.DataFrame(rows)
        idx = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY).dt.normalize().dt.tz_localize(None)
        out = df[list(BAR_FIELDS)].rename(columns=BAR_FIELDS).astype(float)
        out.index = pd.DatetimeIndex(idx, name="date")
        out = out[~out.index.duplicated(keep="last")].sort_index()
        now = self._now_ny()
        if now.time() < CLOSE_CUTOFF:
            out = out[out.index < pd.Timestamp(now.date())]
        return out

    def _paths(self, symbol: str) -> tuple[Path, Path]:
        d = self.cache_dir / "bars"
        safe = re.sub(r"[^A-Z0-9._-]", "_", symbol.upper())
        return d / f"{safe}.csv", d / f"{safe}.json"

    def _read_cache(self, symbol: str) -> tuple[pd.DataFrame | None, date | None]:
        csv, meta = self._paths(symbol)
        if not csv.exists() or not meta.exists():
            return None, None
        try:
            df = pd.read_csv(csv, index_col="date", parse_dates=["date"])
            frm = date.fromisoformat(json.loads(meta.read_text())["fetched_from"])
        except Exception as e:                      # corrupt cache: refetch
            log.warning("bar cache for %s unreadable (%s); refetching", symbol, e)
            return None, None
        df = df[COLUMNS].astype(float)
        df.index = pd.DatetimeIndex(df.index, name="date")
        return df, frm

    def _write_cache(self, symbol: str, df: pd.DataFrame, fetched_from: date) -> None:
        csv, meta = self._paths(symbol)
        csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = csv.with_suffix(".csv.tmp")
        df.to_csv(tmp, index_label="date")
        tmp.replace(csv)
        meta.write_text(json.dumps({"fetched_from": fetched_from.isoformat(),
                                    "updated": self._now_ny().isoformat(timespec="seconds")}))

    @staticmethod
    def _overlap_disagrees(old: pd.DataFrame, new: pd.DataFrame) -> bool:
        common = old.index.intersection(new.index)
        if len(common) == 0:
            return True
        a = old.loc[common, ["open", "high", "low", "close"]]
        b = new.loc[common, ["open", "high", "low", "close"]]
        return bool(((a - b).abs() / b.abs()).max().max() > MAX_OVERLAP_DIFF)

    def daily_bars(self, symbol: str, start: date, end: date | None = None) -> pd.DataFrame:
        """Adjusted daily bars for `symbol` from `start` through `end` (default: latest complete bar).

        The CSV cache keeps everything fetched since the earliest requested start. Each call refetches the last
        OVERLAP_DAYS calendar days of the cache and merges; if the overlap moved by more than 0.5% (a new split or
        dividend adjustment), the full range is refetched.
        """
        symbol = symbol.upper()
        cached, fetched_from = self._read_cache(symbol)
        if cached is None or fetched_from is None or start < fetched_from or cached.empty:
            frm = min(start, fetched_from) if fetched_from else start
            full = self._fetch(symbol, frm)
        else:
            frm = fetched_from
            tail = self._fetch(symbol, cached.index[-1].date() - timedelta(days=OVERLAP_DAYS))
            if tail.empty:
                full = cached
            elif self._overlap_disagrees(cached, tail):
                log.info("%s: cached bars disagree with a fresh fetch; refetching from %s", symbol, frm)
                full = self._fetch(symbol, frm)
            else:
                full = pd.concat([cached[cached.index < tail.index[0]], tail])
        if not full.empty:
            self._write_cache(symbol, full, frm)
        out = full[full.index >= pd.Timestamp(start)]
        if end is not None:
            out = out[out.index <= pd.Timestamp(end)]
        return out.copy()

    # ------------------------------------------------------------------ news
    def news(self, symbol: str, days: int = 14, limit: int = 20) -> list[NewsItem]:
        """Most recent `limit` news items tagged with `symbol` over the last `days` days, newest first."""
        start = (self._now_ny() - timedelta(days=days)).astimezone(ZoneInfo("UTC"))
        params = {"symbols": symbol.upper(), "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "sort": "desc",
                  "include_content": "false", "limit": min(limit, 50)}
        items: list[NewsItem] = []
        token = None
        while len(items) < limit:
            if token:
                params["page_token"] = token
            body = self._get("/v1beta1/news", params)
            for n in body.get("news") or []:
                items.append(NewsItem(time=n.get("created_at") or n.get("updated_at"),
                                      headline=_clean(n.get("headline", "")), summary=_clean(n.get("summary", "")),
                                      source=n.get("source", "") or "", url=n.get("url", "") or ""))
            token = body.get("next_page_token")
            if not token:
                break
        items.sort(key=lambda x: x.time, reverse=True)
        return items[:limit]


_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    """Strip HTML tags/entities and collapse whitespace (some summaries arrive as HTML)."""
    return _WS.sub(" ", unescape(_TAG.sub(" ", text or ""))).strip()
