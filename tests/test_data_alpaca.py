from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from quantdesk.data.alpaca import AlpacaData, AlpacaError

NY = ZoneInfo("America/New_York")
SECRET = "test-secret-value"


class FakeAlpaca:
    """Serves /v2/stocks/bars for business days in [start, last_day] with deterministic prices, paginated."""

    def __init__(self, last_day=date(2026, 11, 27), page=4, scale=1.0):
        self.last_day = last_day
        self.page = page
        self.scale = scale
        self.requests: list[httpx.Request] = []
        self.fail: list[int] = []          # status codes to return before succeeding
        self.news: list[dict] = []

    def price(self, d: date) -> float:
        return (100.0 + (d - date(2016, 1, 1)).days * 0.1) * self.scale

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.fail:
            return httpx.Response(self.fail.pop(0), json={"message": "nope"})
        q = req.url.params
        if req.url.path == "/v1beta1/news":
            return httpx.Response(200, json={"news": self.news[: int(q["limit"])], "next_page_token": None})
        start = date.fromisoformat(q["start"][:10])
        days = [d.date() for d in pd.bdate_range(start, self.last_day)]
        offset = int(q.get("page_token", 0))
        chunk = days[offset: offset + self.page]
        bars = []
        for d in chunk:
            utc_hour = 4 if datetime(d.year, d.month, d.day, 12, tzinfo=NY).utcoffset() == timedelta(hours=-4) else 5
            p = self.price(d)
            bars.append({"t": f"{d.isoformat()}T{utc_hour:02d}:00:00Z", "o": p, "h": p + 1, "l": p - 1, "c": p + 0.5,
                         "v": 1000, "n": 10, "vw": p})
        token = str(offset + self.page) if offset + self.page < len(days) else None
        return httpx.Response(200, json={"bars": {q["symbols"]: bars} if bars else {}, "next_page_token": token})


def _client(fake, tmp_path, now=datetime(2026, 11, 27, 18, 0, tzinfo=NY), sleeps=None):
    sleeps = sleeps if sleeps is not None else []
    return AlpacaData("test-key", SECRET, tmp_path, client=httpx.Client(transport=httpx.MockTransport(fake.handler)),
                      clock=lambda: now, sleep=sleeps.append)


def test_bars_paginate_convert_and_follow_convention(tmp_path):
    fake = FakeAlpaca(page=3)
    df = _client(fake, tmp_path).daily_bars("aapl", date(2026, 11, 2))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.tz is None
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert (df.index == df.index.normalize()).all()
    assert df.index[0] == pd.Timestamp("2026-11-02") and df.index[-1] == pd.Timestamp("2026-11-27")
    assert all(dt == "float64" for dt in df.dtypes)
    assert len(df) == len(pd.bdate_range("2026-11-02", "2026-11-27"))
    assert len(fake.requests) == -(-len(df) // 3)
    r = fake.requests[0]
    assert r.headers["APCA-API-KEY-ID"] == "test-key" and r.headers["APCA-API-SECRET-KEY"] == SECRET
    q = r.url.params
    assert (q["timeframe"], q["adjustment"], q["feed"], q["limit"], q["symbols"]) == ("1Day", "all", "sip", "10000", "AAPL")
    assert fake.requests[1].url.params["page_token"] == "3"


def test_dst_timestamps_map_to_ny_date(tmp_path):
    fake = FakeAlpaca(last_day=date(2026, 7, 10))
    df = _client(fake, tmp_path).daily_bars("AAPL", date(2026, 7, 6), date(2026, 7, 10))
    assert df.index[0] == pd.Timestamp("2026-07-06") and df.index[-1] == pd.Timestamp("2026-07-10")
    assert "end" not in fake.requests[0].url.params      # the cache keeps everything; `end` only slices


def test_partial_bar_dropped_before_1615_ny(tmp_path):
    fake = FakeAlpaca()
    early = _client(fake, tmp_path / "a", now=datetime(2026, 11, 27, 16, 14, tzinfo=NY))
    assert early.daily_bars("AAPL", date(2026, 11, 20)).index[-1] == pd.Timestamp("2026-11-26")
    late = _client(fake, tmp_path / "b", now=datetime(2026, 11, 27, 16, 15, tzinfo=NY))
    assert late.daily_bars("AAPL", date(2026, 11, 20)).index[-1] == pd.Timestamp("2026-11-27")
    # a clock in another timezone is converted: 15:00 Chicago == 16:00 New York -> still partial
    chi = _client(fake, tmp_path / "c", now=datetime(2026, 11, 27, 15, 0, tzinfo=ZoneInfo("America/Chicago")))
    assert chi.daily_bars("AAPL", date(2026, 11, 20)).index[-1] == pd.Timestamp("2026-11-26")


def test_cache_refresh_fetches_only_the_tail(tmp_path):
    fake = FakeAlpaca(last_day=date(2026, 11, 20), page=10_000)
    api = _client(fake, tmp_path)
    first = api.daily_bars("AAPL", date(2026, 1, 2))
    assert (tmp_path / "bars" / "AAPL.csv").exists()
    fake.last_day = date(2026, 11, 27)
    fake.requests.clear()
    second = api.daily_bars("AAPL", date(2026, 1, 2))
    assert len(fake.requests) == 1
    assert fake.requests[0].url.params["start"] == "2026-11-13"       # last cached 11-20 minus 7 days
    assert second.index[-1] == pd.Timestamp("2026-11-27")
    pd.testing.assert_frame_equal(second.loc[first.index], first, check_freq=False)
    assert second.index.is_unique and second.index.is_monotonic_increasing
    # later start is served from the same cache (still only a tail refresh)
    fake.requests.clear()
    sub = api.daily_bars("AAPL", date(2026, 6, 1), date(2026, 6, 30))
    assert len(fake.requests) == 1 and sub.index[0] >= pd.Timestamp("2026-06-01")
    assert sub.index[-1] <= pd.Timestamp("2026-06-30")


def test_adjustment_change_triggers_full_refetch(tmp_path):
    fake = FakeAlpaca(last_day=date(2026, 11, 20), page=10_000)
    api = _client(fake, tmp_path)
    api.daily_bars("AAPL", date(2026, 1, 2))
    fake.scale = 0.5                      # e.g. a 2:1 split re-adjusts all history
    fake.requests.clear()
    df = api.daily_bars("AAPL", date(2026, 1, 2))
    assert [r.url.params["start"] for r in fake.requests] == ["2026-11-13", "2026-01-02"]
    assert df["open"].iloc[0] == pytest.approx(fake.price(date(2026, 1, 2)))


def test_earlier_start_than_cache_refetches_from_new_start(tmp_path):
    fake = FakeAlpaca(page=10_000)
    api = _client(fake, tmp_path)
    api.daily_bars("AAPL", date(2026, 6, 1))
    fake.requests.clear()
    df = api.daily_bars("AAPL", date(2026, 1, 2))
    assert [r.url.params["start"] for r in fake.requests] == ["2026-01-02"]
    assert df.index[0] == pd.Timestamp("2026-01-02")


def test_corrupt_cache_is_refetched(tmp_path):
    fake = FakeAlpaca(page=10_000)
    api = _client(fake, tmp_path)
    api.daily_bars("AAPL", date(2026, 11, 2))
    (tmp_path / "bars" / "AAPL.csv").write_text("garbage\n1,2\n")
    assert api.daily_bars("AAPL", date(2026, 11, 2)).index[-1] == pd.Timestamp("2026-11-27")


def test_retry_on_429_and_5xx_then_succeed(tmp_path):
    fake = FakeAlpaca()
    fake.fail = [429, 503]
    sleeps: list[float] = []
    df = _client(fake, tmp_path, sleeps=sleeps).daily_bars("AAPL", date(2026, 11, 23))
    assert len(df) == 5 and sleeps == [1.0, 2.0]


def test_gives_up_after_three_retries(tmp_path):
    fake = FakeAlpaca()
    fake.fail = [500] * 10
    with pytest.raises(AlpacaError) as e:
        _client(fake, tmp_path).daily_bars("AAPL", date(2026, 11, 23))
    assert len(fake.requests) == 4
    assert SECRET not in str(e.value)


def test_no_retry_on_4xx(tmp_path):
    fake = FakeAlpaca()
    fake.fail = [403]
    sleeps: list[float] = []
    with pytest.raises(AlpacaError, match="403"):
        _client(fake, tmp_path, sleeps=sleeps).daily_bars("AAPL", date(2026, 11, 23))
    assert len(fake.requests) == 1 and sleeps == []


def test_missing_keys_rejected(tmp_path):
    with pytest.raises(ValueError):
        AlpacaData("", "", tmp_path)


def test_news_parsing(tmp_path):
    fake = FakeAlpaca()
    fake.news = [
        {"id": 1, "headline": "Older", "summary": "", "source": "benzinga", "url": "https://x/1",
         "created_at": "2026-11-25T13:00:00Z", "symbols": ["AAPL"]},
        {"id": 2, "headline": "Apple &amp; friends", "summary": "<p>Strong <b>iPhone</b>\n sales</p>",
         "source": "benzinga", "url": "https://x/2", "created_at": "2026-11-26T15:30:00Z", "symbols": ["AAPL"]},
    ]
    items = _client(fake, tmp_path).news("aapl", days=7, limit=5)
    assert [i.headline for i in items] == ["Apple & friends", "Older"]
    assert items[0].summary == "Strong iPhone sales"
    assert items[0].time.tzinfo is not None and items[0].source == "benzinga"
    q = fake.requests[0].url.params
    assert q["symbols"] == "AAPL" and q["limit"] == "5" and q["start"] == "2026-11-20T23:00:00Z"


# ---------------------------------------------------------------- live
@pytest.fixture(scope="module")
def live_api(tmp_path_factory):
    api = AlpacaData.from_env(cache_dir=tmp_path_factory.mktemp("alpaca_cache"))
    return api


def _latest_expected_day() -> date:
    now = datetime.now(NY)
    d = now.date() if now.time() >= datetime.strptime("16:15", "%H:%M").time() else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


@pytest.mark.live
@pytest.mark.parametrize("symbol", ["AAPL", "SPY"])
def test_live_daily_bars(live_api, symbol):
    df = live_api.daily_bars(symbol, date(2016, 1, 1))
    print(f"{symbol}: {len(df)} bars {df.index[0].date()} .. {df.index[-1].date()}")
    assert 2600 <= len(df) <= 2800
    assert df.index[0] == pd.Timestamp("2016-01-04")
    assert df.index.is_monotonic_increasing and df.index.is_unique and df.index.tz is None
    assert not df.isna().any().any()
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["high"] >= df["low"]).all()
    # the latest complete session (holidays can push it back a few days)
    assert 0 <= (_latest_expected_day() - df.index[-1].date()).days <= 4
    again = live_api.daily_bars(symbol, date(2016, 1, 1))     # served from the cache plus a tail refresh
    pd.testing.assert_frame_equal(again, df, check_freq=False)


@pytest.mark.live
def test_live_news(live_api):
    items = live_api.news("AAPL", days=14, limit=20)
    print(f"news: {len(items)} items, newest {items[0].time if items else None}")
    assert 0 < len(items) <= 20
    assert all(i.headline and i.time.tzinfo for i in items)
    assert [i.time for i in items] == sorted((i.time for i in items), reverse=True)
