"""DataPack assembly and its compact Markdown rendering for prompts."""
from __future__ import annotations

from datetime import date
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from quantdesk.data.metrics import METRIC_KEYS, compute_metrics
from quantdesk.types import DataPack, EarningsEvent, Filing, InsiderSummary, NewsItem

NY = ZoneInfo("America/New_York")
MAX_NEWS = 20
MAX_FILINGS = 12
MAX_CHARS = 10_000                  # ~2,500 tokens
SUMMARY_STEPS = (220, 120, 0)       # summary lengths tried until the pack fits MAX_CHARS
HEADLINE_LEN = 150

DEFAULT_SOURCES = {
    "bars": "Alpaca market data, daily bars, SIP feed, split+dividend adjusted",
    "metrics": "computed by quantdesk (Python) from those bars, using bars up to the as-of date only",
    "news": "Alpaca news API (publisher in brackets)",
    "filings": "SEC EDGAR submissions API",
    "insider": "SEC EDGAR Form 4 XML (open-market P/S codes only)",
    "earnings": "Yahoo Finance via yfinance",
}


def build_pack(symbol: str, bars: pd.DataFrame, bench_bars: pd.DataFrame | None,
               news: Iterable[NewsItem] = (), filings: Iterable[Filing] = (), insider: InsiderSummary | None = None,
               next_earnings: date | None = None, earnings_history: Iterable[EarningsEvent] = (), *,
               benchmark: str = "SPY", sources: dict[str, str] | None = None,
               warnings: Iterable[str] = ()) -> DataPack:
    """Snapshot everything the AI roles see for `symbol` as of its last bar.

    Benchmark bars after the as-of date are ignored, as are earnings reports after it. `warnings` (for example
    Edgar.warnings) are carried into the pack; the pack adds its own for stale benchmark data and short history.
    """
    if bars is None or bars.empty:
        raise ValueError(f"no bars for {symbol}")
    as_of = bars.index[-1].date()
    bench = bench_bars[bench_bars.index <= bars.index[-1]] if bench_bars is not None else None
    metrics = compute_metrics(bars, bench)
    bench_metrics = compute_metrics(bench) if bench is not None and not bench.empty else {}
    warns = list(dict.fromkeys(warnings))
    missing = [k for k in METRIC_KEYS if k not in metrics]
    if missing:
        warns.append(f"only {len(bars)} bars of history: omitted {', '.join(missing)}")
    if bench is None or bench.empty:
        warns.append(f"no {benchmark} benchmark bars: relative metrics omitted")
    elif bench.index[-1].date() != as_of:
        warns.append(f"{benchmark} last bar {bench.index[-1].date()} != {symbol} last bar {as_of}: "
                     "relative metrics omitted")
    hist = sorted((e for e in earnings_history if e.date <= as_of), key=lambda e: e.date)
    src = dict(DEFAULT_SOURCES) | (sources or {})
    return DataPack(
        symbol=symbol.upper(), as_of=as_of, last_close=float(bars["close"].iloc[-1]), metrics=metrics,
        benchmark=benchmark, benchmark_metrics=bench_metrics,
        news=sorted(news, key=lambda n: n.time, reverse=True)[:MAX_NEWS],
        filings=sorted(filings, key=lambda f: f.filed, reverse=True),
        insider=insider, next_earnings=next_earnings, earnings_history=hist, sources=src, warnings=warns)


# ---------------------------------------------------------------- rendering
def _pct(v: float | None, frac: bool = True, signed: bool = True) -> str:
    if v is None:
        return "n/a"
    x = v * 100 if frac else v
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


def _px(v: float | None) -> str:
    return "n/a" if v is None else f"{v:,.2f}"


def _usd(v: float | None) -> str:
    if v is None:
        return "n/a"
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"${v / div:,.1f}{suf}"
    return f"${v:,.0f}"


ROWS: list[tuple[str, str, Callable[[float], str]]] = [
    ("last_close", "Last close", _px),
    ("ret_1d", "Return 1d", _pct), ("ret_5d", "Return 5d", _pct), ("ret_20d", "Return 20d", _pct),
    ("ret_60d", "Return 60d", _pct), ("ret_250d", "Return 250d", _pct),
    ("sma20", "SMA20", _px), ("sma50", "SMA50", _px), ("sma200", "SMA200", _px),
    ("rsi14", "RSI14 (Wilder)", lambda v: f"{v:.1f}"),
    ("atr14", "ATR14 (Wilder)", _px), ("atr14_pct", "ATR14 % of close", lambda v: _pct(v, frac=False, signed=False)),
    ("vol20_ann", "Vol 20d annualized", lambda v: _pct(v, signed=False)),
    ("vol250_ann", "Vol 250d annualized", lambda v: _pct(v, signed=False)),
    ("max_dd_250", "Max drawdown 250d", _pct),
    ("high_52w", "52w high", _px), ("low_52w", "52w low", _px),
    ("adv20_usd", "Avg $ volume 20d", _usd),
]


def _trunc(s: str, n: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: max(n - 1, 0)].rstrip() + "…"


def _metrics_table(p: DataPack) -> list[str]:
    sym, bm = p.metrics, p.benchmark_metrics
    lines = [f"| Metric | {p.symbol} | {p.benchmark} |", "|---|---:|---:|"]
    for key, label, fmt in ROWS:
        if key not in sym and key not in bm:
            continue
        a = fmt(sym[key]) if key in sym else "n/a"
        b = fmt(bm[key]) if key in bm else "n/a"
        lines.append(f"| {label} | {a} | {b} |")
    c = sym.get("last_close")
    rel = [f"close vs SMA{n}: {_pct(c / sym[f'sma{n}'] - 1)}" for n in (50, 200) if c and sym.get(f"sma{n}")]
    if c and sym.get("high_52w"):
        rel.append(f"vs 52w high: {_pct(c / sym['high_52w'] - 1)}")
    if "rel_ret_60d" in sym:
        rel.append(f"60d return minus {p.benchmark}: {_pct(sym['rel_ret_60d'])}")
    if "beta_250" in sym:
        rel.append(f"beta vs {p.benchmark} (250d): {sym['beta_250']:.2f}")
    if rel:
        lines.append("")
        lines.append("Derived: " + "; ".join(rel) + ".")
    return lines


def _earnings(p: DataPack) -> list[str]:
    lines = [f"## Earnings (source: {p.sources.get('earnings', 'n/a')})"]
    if p.next_earnings:
        days = (p.next_earnings - p.as_of).days
        lines.append(f"Next report: {p.next_earnings} ({days} calendar days after {p.as_of}).")
    else:
        lines.append("Next report: unknown (no data, or an ETF).")
    if p.earnings_history:
        parts = []
        for e in reversed(p.earnings_history[-8:]):
            eps = f"EPS {e.eps_actual:.2f} vs est {e.eps_estimate:.2f}" if (
                e.eps_actual is not None and e.eps_estimate is not None) else "EPS n/a"
            sur = f" ({e.surprise_pct:+.1f}%)" if e.surprise_pct is not None else ""
            parts.append(f"{e.date} {eps}{sur}")
        lines.append("Last reports, newest first: " + "; ".join(parts) + ".")
    return lines


def _insider(p: DataPack) -> list[str]:
    ins = p.insider
    lines = [f"## Insider trades (source: {p.sources.get('insider', 'n/a')})"]
    if ins is None:
        return lines + ["Not available."]
    if not (ins.buys or ins.sells) and any("unavailable" in n for n in ins.notes):
        return lines + [f"Not available: {_trunc(n, 160)}" for n in ins.notes[:2]]
    lines.append(f"Last {ins.window_days} days to {p.as_of}: {ins.buys} Form 4 filings with open-market buys, "
                 f"{ins.sells} with open-market sells, net {ins.net_shares:+,.0f} shares.")
    lines += [f"- {_trunc(n, 160)}" for n in ins.notes[:5]]
    return lines


def _filings(p: DataPack) -> list[str]:
    lines = [f"## Recent SEC filings (source: {p.sources.get('filings', 'n/a')})"]
    if not p.filings:
        return lines + ["None found (or not available)."]
    form4 = [f for f in p.filings if f.form in ("4", "4/A")]
    other = [f for f in p.filings if f.form not in ("4", "4/A")]
    shown = other[:MAX_FILINGS]
    for f in shown:
        lines.append(f"- {f.filed} {f.form}" + (f": {_trunc(f.title, 90)}" if f.title else ""))
    if len(other) > len(shown):
        lines.append(f"- … {len(other) - len(shown)} older filings omitted")
    if form4:
        lines.append(f"- {len(form4)} Form 4 filings, {form4[-1].filed} to {form4[0].filed} "
                     "(open-market trades summarized under Insider trades)")
    return lines


def _news(p: DataPack, summary_len: int) -> list[str]:
    lines = [f"## News, newest first (source: {p.sources.get('news', 'n/a')}; times ET)"]
    if not p.news:
        return lines + ["No news items."]
    for n in p.news:
        t = n.time.astimezone(NY) if n.time.tzinfo else n.time
        head = _trunc(n.headline, HEADLINE_LEN)
        src = f" [{n.source}]" if n.source else ""
        line = f"- {t:%Y-%m-%d %H:%M}{src} {head}"
        if summary_len and n.summary and n.summary.strip() != n.headline.strip():
            line += f" — {_trunc(n.summary, summary_len)}"
        lines.append(line)
    return lines


def render_pack(pack: DataPack) -> str:
    """Compact Markdown for prompts (<= ~10,000 chars). Long news summaries are cut, then dropped, to fit."""
    p = pack
    head = [
        f"# {p.symbol} data pack, as of {p.as_of} (date of the last daily bar)",
        f"All prices and metrics are as of the close on {p.as_of}. Prices: {p.sources.get('bars', 'n/a')}. "
        f"Metrics: {p.sources.get('metrics', 'n/a')}. Returns and drawdowns are simple, in percent; "
        f"benchmark column is {p.benchmark} on the same date.",
        "",
        f"## Price and risk metrics (as of {p.as_of})",
        *_metrics_table(p),
        "",
        *_earnings(p),
        "",
        *_insider(p),
        "",
        *_filings(p),
        "",
    ]
    tail = ["", "## Data warnings", *[f"- {w}" for w in p.warnings]] if p.warnings else []
    text = ""
    for n in SUMMARY_STEPS:
        text = "\n".join(head + _news(p, n) + tail)
        if len(text) <= MAX_CHARS:
            break
    return text
