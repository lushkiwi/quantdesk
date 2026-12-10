import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quantdesk.data.pack import MAX_CHARS, build_pack, render_pack
from quantdesk.types import EarningsEvent, Filing, InsiderSummary, NewsItem

AS_OF = date(2026, 11, 27)


def _bars(n: int, seed: int, end=AS_OF) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, n))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 2e6}, index=idx)


def _news(n=20, summary_len=1500, headline_len=400):
    t0 = datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc)
    return [NewsItem(time=t0 - timedelta(hours=7 * i), headline=f"Headline {i} " + "h" * headline_len,
                     summary=f"Summary {i} " + "word " * (summary_len // 5), source="benzinga",
                     url=f"https://example.com/{i}") for i in range(n)]


def _full_pack(**kw):
    hist = [EarningsEvent(date=date(2024 + i // 4, 1 + 3 * (i % 4), 28), eps_estimate=1.5, eps_actual=1.6,
                          surprise_pct=6.7) for i in range(12)]
    hist.append(EarningsEvent(date=date(2027, 1, 28), eps_estimate=2.9))     # after as_of: dropped
    filings = [Filing(form="8-K", filed=date(2026, 11, 2), title="items 2.02 results of operations " + "x" * 200,
                      url="https://www.sec.gov/x")] + [Filing(form="4", filed=date(2026, 11, d)) for d in range(3, 20)]
    insider = InsiderSummary(window_days=90, buys=1, sells=3, net_shares=-58000,
                             notes=["Cook Timothy D (CEO) sold 60,000 sh (~$13.8M), last 2026-11-24, 10b5-1 plan"])
    args = dict(news=_news(), filings=filings, insider=insider, next_earnings=date(2027, 1, 28),
                earnings_history=hist)
    args.update(kw)
    return build_pack("aapl", _bars(300, 1), _bars(320, 2, end=AS_OF + timedelta(days=28)), **args)


def test_build_pack_fields():
    p = _full_pack(warnings=["SEC_USER_AGENT is empty"])
    assert p.symbol == "AAPL" and p.as_of == AS_OF
    assert p.last_close == p.metrics["last_close"]
    assert "beta_250" in p.metrics and "rel_ret_60d" in p.metrics       # benchmark truncated to as_of
    assert p.benchmark_metrics["last_close"] == pytest.approx(
        _bars(320, 2, end=AS_OF + timedelta(days=28))["close"].loc[pd.Timestamp(AS_OF)])
    assert max(e.date for e in p.earnings_history) <= AS_OF
    assert len(p.news) == 20 and p.news[0].time > p.news[-1].time
    assert p.warnings == ["SEC_USER_AGENT is empty"]
    assert {"bars", "metrics", "news", "filings", "insider", "earnings"} <= set(p.sources)


def test_render_is_compact_and_states_as_of_and_sources():
    text = render_pack(_full_pack())
    assert len(text) <= MAX_CHARS
    assert "as of 2026-11-27" in text
    for src in ("Alpaca market data", "Alpaca news", "SEC EDGAR", "Yahoo Finance"):
        assert src in text
    assert text.count("\n- 2026-") >= 20               # 20 news lines (and filings)
    assert "…" in text                                 # long headlines/summaries truncated
    assert "https://" not in text                      # urls cost tokens and add nothing
    assert "Next report: 2027-01-28 (62 calendar days after 2026-11-27)" in text
    assert "net -58,000 shares" in text
    assert "| Last close |" in text and "| AAPL | SPY |" in text
    assert "17 Form 4 filings, 2026-11-03 to 2026-11-19" in text


def test_render_drops_summaries_rather_than_exceed_budget():
    pack = _full_pack(news=_news(n=20, summary_len=3000, headline_len=1000))
    text = render_pack(pack)
    assert len(text) <= MAX_CHARS


def test_short_history_pack_warns_and_renders():
    p = build_pack("NEWCO", _bars(60, 5), _bars(300, 2))
    assert "sma200" not in p.metrics
    assert any("only 60 bars" in w and "sma200" in w for w in p.warnings)
    text = render_pack(p)
    assert "SMA200" in text                            # benchmark still has it; symbol column says n/a
    assert "n/a" in text and "No news items." in text
    assert not re.search(r"\bnan\b", text, re.I)


def test_benchmark_date_mismatch_warns():
    p = build_pack("AAPL", _bars(300, 1), _bars(300, 2, end=AS_OF - timedelta(days=1)))
    assert "beta_250" not in p.metrics
    assert any("relative metrics omitted" in w for w in p.warnings)


def test_unavailable_insider_data_is_not_rendered_as_zero_trades():
    from quantdesk.data.edgar import NO_UA_WARNING
    p = _full_pack(insider=InsiderSummary(window_days=90, notes=[NO_UA_WARNING]))
    text = render_pack(p)
    assert f"Not available: {NO_UA_WARNING}" in text and "open-market buys" not in text


def test_no_benchmark():
    p = build_pack("AAPL", _bars(300, 1), None)
    assert p.benchmark_metrics == {} and any("no SPY benchmark" in w for w in p.warnings)
    render_pack(p)


def test_empty_bars_rejected():
    with pytest.raises(ValueError):
        build_pack("AAPL", _bars(0, 1), None)


# ---------------------------------------------------------------- live
@pytest.mark.live
def test_live_pack_aapl(tmp_path):
    from quantdesk.data.alpaca import AlpacaData
    from quantdesk.data.earnings import earnings
    from quantdesk.data.edgar import Edgar

    api = AlpacaData.from_env(cache_dir=tmp_path)
    bars = api.daily_bars("AAPL", date(2016, 1, 1))
    spy = api.daily_bars("SPY", date(2016, 1, 1))
    ed = Edgar.from_env(cache_dir=tmp_path)
    nxt, hist = earnings("AAPL")
    pack = build_pack("AAPL", bars, spy, news=api.news("AAPL", days=14, limit=20),
                      filings=ed.recent_filings("AAPL"), insider=ed.insider_summary("AAPL"),
                      next_earnings=nxt, earnings_history=hist, warnings=ed.warnings)
    text = render_pack(pack)
    print(f"\n--- rendered pack: {len(text)} chars, {len(pack.news)} news ---\n{text}\n--- end ---")
    assert pack.as_of == bars.index[-1].date()
    assert set(pack.metrics) >= {"sma200", "beta_250", "rsi14", "atr14"}
    assert f"as of {pack.as_of}" in text
    assert len(text) <= 10_000
