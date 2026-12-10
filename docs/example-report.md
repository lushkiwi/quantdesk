<!-- Example output of `quantdesk scan` (reports/<run>-scan.md), copied from a real PAPER run on 2026-12-04.
Trimmed for length: the 120-row screen table and two NO-GO sections (PLTR, TSLA) are cut, the account line is
rounded and the local project path is replaced. Everything else is as the desk wrote it. Not financial advice. -->

# Scan 2026-12-04 · run 20261204-164252-scan

Research and paper trading only. Not financial advice.

Account (PAPER): equity ~$10,000, 2 positions, open orders in 3 symbols. Orders sent: yes.

Screened 120 symbols; 3 candidates; 3 analysed.

| symbol | candidate | best strategy | best deflated Sharpe | AI | baseline |
|---|---|---|---|---|---|
| CRWD | yes | donchian_breakout | 0.86 | GO SMALLER | GO |
| PLTR | yes | rel_strength | 0.91 | NO-GO | NO-GO |
| TSLA | yes | rel_strength | 0.87 | NO-GO | GO |
| ... | | | | | |

*(The other 117 screened symbols, none of them candidates, are omitted here, as are the PLTR and TSLA sections.
On TSLA the AI said NO-GO while the no-AI baseline said GO: exactly the kind of disagreement `quantdesk score` measures.)*

Model spend this run: $0.2501 on the Gemini API; Claude calls on your plan (notional $0.23, not billed).

## CRWD

- AI: **GO SMALLER** · buy 2 @ 267.31 limit · stop 242.85 · T1 304.00 · T2 340.69 · risk $49 · $535 · exit by 2027-01-04
- Baseline (no AI, shadow only): **GO** · buy 3 @ 267.31 limit · stop 234.70 · T1 316.23 · T2 365.14 · risk $98 · $802 · exit by 2027-01-01
- sent 2 PAPER bracket order(s)

### Thesis (gemini-4-neon)
Direction **long**, 20 days, relies on `donchian_breakout`.

Take the fresh donchian_breakout long signal on CRWD ($267.31) for a 20-trading-day swing. The strategy beat buy-and-hold out-of-sample (1.00 vs 0.79 Sharpe, 0.86 deflated Sharpe) and triggered 1 bar ago as institutional demand drove a +23.1% 5-day surge to a 20-day high despite SPY falling below its SMA200. Confirming relative strength (+31.7% 60-day spread vs SPY), a +9.2% Q3 FY27 EPS beat, $1B+ Cloud Security ARR, and expanded AWS and NVIDIA partnerships support continuation toward the $286.99 52-week high, though elevated 79.3% 20-day volatility and the $43.9B all-stock Zscaler acquisition require disciplined systematic sizing and a firm exit.

**Edge:** The fresh donchian_breakout entry (1 bar ago) is the strongest passing signal in the screen, delivering a 1.00 OOS Sharpe versus 0.79 for buy-and-hold over the same days with a 0.86 deflated Sharpe across 14 OOS trades and a -32% max drawdown. Breakout momentum is reinforced by a passing rel_strength signal (5 bars old, +31.7% 60-day excess return over SPY) and a +9.2% Q3 FY27 EPS beat that shows buyers aggressively accumulating CRWD even after the November 23 Zscaler announcement and while SPY trades below its SMA200. Post-earnings fundamental catalysts—Cloud Security surpassing $1B ending ARR, expanded AWS and NVIDIA collaborations, Gartner and Frost leadership recognition, post-quantum encryption tailwinds, and analyst targets of $280-$290—give trend followers concrete reasons to hold rather than fade the breakout. At $267.31 with an RSI14 of 63.1, shares remain 6.9% below the $286.99 52-week high with an 88-calendar-day runway before 2027-03-02 earnings, and historical 20-bar breakout base rates show +0.27R to +0.57R mean returns when given 2.0 to 2.5 ATR of stop room.

**Other side:** Sellers include merger-arbitrage desks shorting CRWD against the $43.9B all-stock Zscaler acquisition, short-term profit-takers fading a +23.1% 5-day rally after a -1.6% pullback on 2026-12-04, valuation skeptics aligned with BMO Capital's lowered $247 price target, and corporate insiders after news reported sales of 20,000 shares by CEO George Kurtz on November 30 and 14,000 shares by Director Sameer K. Gandhi on December 1. They could be right if merger-arb supply, dilution concerns, or a broader market drawdown (SPY at $728.08 below its $732.42 SMA200 with 27.8% 20-day volatility against CRWD's 1.20 beta) triggers a sharp mean-reversion move in a stock currently exhibiting 79.3% 20-day annualized volatility.

**Invalidation:** Thesis is invalidated on a daily close below the 20-day Donchian channel low (the strategy's mechanical exit) or a decisive break below the SMA50 ($244.42) and SMA20 ($230.11, roughly 2.3 ATR below the $267.31 close), which would confirm a failed breakout; it is also invalidated by adverse regulatory or financing developments in the Zscaler acquisition or a breakdown in 60-day relative strength versus SPY.

Key risks:
- Regime-change risk from the $43.9B all-stock Zscaler acquisition announced 2026-11-23, introducing merger-arbitrage short overhang, dilution, and antitrust or integration headlines not represented in historical backtests
- Missing SEC EDGAR filings and Form 4 XML data (SEC_USER_AGENT unavailable), preventing verification of Zscaler merger terms and whether recent CEO and director share sales were pre-scheduled 10b5-1 plans
- Extreme short-term volatility and extension after a +23.1% 5-day surge, with 79.3% 20-day annualized volatility and a $16.30 (6.1%) ATR14 that can easily stop out tight entries (base rates at a 1.5 ATR stop / 1R target average only +0.05R before costs)

### Critique (sonnet)
Suggestion **GO SMALLER** (confidence 0.62).

This is a late breakout with a thin and window-dependent edge. CRWD is up 23.1% in 5 days, about 16% above its SMA20 (230.11) and 46.9% above its SMA200. The signal fired 1 bar ago and the latest bar closed -1.6%. The 52-week high of 286.99 is only 19.68 points, or about 1.2 ATR, above the close. Against a 2 ATR stop (about 32.6 points), a retest of the high pays only about 0.6R, so the trade needs a clean break to new highs. The base rates for 2 ATR stops show targets of 1.5R and 2R reached first only 28% of the time, against 33% stopped first. The backdrop is hostile: SPY is below its SMA20, SMA50 and SMA200 with RSI 44.8, and CRWD has 1.20 beta and 79.3% 20-day volatility. A $43.9B all-stock acquisition announced on 11-23 has also changed what the company and its share supply look like, and none of the backtested breakouts can be assumed to have faced anything like it. Passing on this trade is reasonable.
- flaw: The edge over buy-and-hold is narrow evidence: donchian shows OOS Sharpe 1.00 vs 0.79 on only 14 trades, with deflated Sharpe 0.86 and a -32% max drawdown. Other rows show buy-and-hold at 1.37-1.49 over their own windows, so the comparison depends heavily on which days are measured.
- flaw: rel_strength is cited as confirmation, but its OOS Sharpe of 1.07 is well below buy-and-hold's 1.49 on the same days, with a -43% max drawdown. It is marked 'passes' yet does not beat holding the stock. trend_sma (0.89 vs 1.49) and tsmom (1.15 vs 1.37) also lag.
- flaw: The base rates rest on 18 entries, are partly in-sample and are before costs. The quoted +0.27R to +0.57R range hides weak cells: 1.5 ATR/1R is only +0.05R. At 2 ATR with 1.5R or 2R targets, stops are hit first more often than targets (33% vs 28%). A sample this small cannot separate those mean R values from noise or stock drift.
- flaw: The earnings beat is used as support, but the pead strategy does not pass and is not the supporting template. The +9.2% beat is on EPS of 0.34 vs 0.31.
- flaw: 'Institutional demand drove' the surge and 'buyers aggressively accumulating' are not supported by any flow, volume-on-breakout or ownership data in the evidence.
- flaw: Entry is extended: +23.1% in 5 days, close about 2.3 ATR above the SMA20, and only about 1.2 ATR of room to the 52-week high.
- flaw: Most of the catalysts are already published and likely reflected in the 5-day move (Cloud ARR, AWS and NVIDIA partnerships, Gartner and Frost rankings, post-quantum statement). Investor conference participation is not a demonstrated catalyst.
- flaw: Analyst target support is thin: KeyBanc's 290 is about 8.5% above the close and Guggenheim's 280 about 4.7%, while BMO's 247 is about 7.6% below. The other 11-24 target changes are not quantified.
- flaw: The invalidation is muddled. The Donchian 20-day low is not given, so the mechanical exit distance and loss are unknown and could be far below the entry after this surge. 'Below the SMA50 and SMA20' mixes two levels about 14 points apart (about 1.4 vs 2.3 ATR below the close).
- data: SEC filings and Form 4 data are unavailable (SEC_USER_AGENT empty). Zscaler deal terms, exchange ratio, closing conditions, break fee and expected dilution cannot be verified.
- data: The CEO sale (20,000 shares, 11-30) and director sale (14,000 shares, 12-01) are known only from news. Whether they were 10b5-1 plans, and their size relative to holdings, is unknown.
- data: The 20-day Donchian low, the breakout level and the breakout-day volume are not in the evidence.
- data: The 5d and 20d returns are both exactly +23.1%. This is possible if the prior 15 bars netted flat, but it is worth checking against the bar data.
- data: The backtest date ranges and the reason buy-and-hold Sharpe differs so much across strategies (0.79 to 1.49) are not shown.
- data: No macro event calendar and no short-interest or merger-arbitrage positioning data. The analyst's merger-arb short overhang is a hypothesis that cannot be sized.
- unpaid risk: Zscaler acquisition ($43.9B, all-stock): regulatory, shareholder-vote, deal-term, dilution and integration headlines can gap the stock within the 20-day hold. A breakout rule is not paid for this.
- unpaid risk: The 'clean event calendar' covers only earnings (next 2027-03-02). December investor conferences, where integration, dilution or guidance commentary could move the stock, fall inside the holding period.
- unpaid risk: Market drawdown: SPY is below its SMA20, SMA50 and SMA200, with 20-day volatility of 27.8% against 15.1% over 250 days. CRWD has 1.20 beta.
- unpaid risk: Gap risk through stops: ATR is 6.1% of price and 20-day volatility is 79.3%, well above the 60.8% 250-day figure.
- unpaid risk: Further insider selling or post-earnings profit-taking after recent CEO and director sales.

### Verdict (opus)
**GO SMALLER** · p_win 0.44 · stop 1.5 ATR · T1 1.5 R · T2 3.0 R · 30 days · agrees with critic: True
- The donchian_breakout signal fired 1 bar ago. It is the only passing strategy that beats buy-and-hold over the same days out of sample (1.00 vs 0.79 Sharpe, 0.86 deflated). rel_strength passes but lags buy-and-hold (1.07 vs 1.49), so it confirms little.
- Base rate for a 1.5 ATR stop and 1.5R Target 1: target first 50%, stop first 44%, mean +0.30R before costs. Wider-stop rows reach a 1.5R target first only 28-33% of the time, which does not give a positive expected value at that target.
- p_win cut from 0.50 to 0.44 because: the base rate uses only 18 entries, partly in-sample and before costs; the entry is extended (+23.1% in 5d, about 2.3 ATR above SMA20); SPY is below its SMA20, SMA50 and SMA200 and CRWD beta is 1.20; and the all-stock Zscaler deal is a regime change the backtests never saw.
- The 52-week high of 286.99 is only about 0.8R above entry, so Target 1 near 304 needs a clean break to new highs.
- Half size because the edge is thin (about +0.10R expected before costs at p=0.44) and several inputs are missing: the Donchian 20-day low, breakout volume, the Zscaler deal terms, and SEC Form 4 data on the insider sales.
- Not counted as support: the EPS beat (the pead strategy does not pass), the claim of institutional accumulation (no flow data), and catalysts that are likely already priced into the 5-day move.
- unpaid risk: Zscaler $43.9B all-stock acquisition: regulatory, vote, dilution or deal-term headlines could gap the stock during the hold
- unpaid risk: Weak market (SPY below all major moving averages) combined with 79.3% 20d volatility and 6.1% ATR, raising the risk of gaps through the stop

### Hard rules (AI decision)

| check | result | detail |
|---|---|---|
| kill_switch | ok | no KILL file in <project dir> |
| inputs | ok | judge GO SMALLER, horizon 30d, p_win 0.44 |
| data_age | ok | last bar 2026-12-04, 0 calendar day(s) old (max 4) |
| daily_loss | ok | day P&L -0.14% (limit -2.0%) |
| open_positions | ok | 2 of 5 positions or pending entries used |
| gross_exposure | ok | gross $1,210 of cap $10,006; headroom $8,796 |
| symbol_clear | ok | no position or open order in CRWD |
| levels | ok | entry 267.31, stop 242.85 (1.5 ATR), T1 304.00 (1.5R), T2 340.69 (3.0R); ATR14 16.30 |
| reward_risk | ok | T1 is 1.50R (min 1.5R) |
| stop_distance | ok | stop is 1.50 ATR below entry (min 1.0) |
| entry_gap | ok | entry 0.00% from last close (max 3.0%) |
| earnings | ok | next earnings 2027-03-02, outside 2026-12-04..2027-01-04 |
| unpaid_risks | half | unpaid risks: Zscaler $43.9B all-stock acquisition: regulatory, vote, dilution or deal-term headlines could gap the stock during the hold; Weak market (SPY below all major moving averages) combined with 79.3% 20d volatility and 6.1% ATR, raising the risk of gaps through the stop; Zscaler acquisition ($43.9B, all-stock): regulatory, shareholder-vote, deal-term, dilution and integration headlines can gap the stock within the 20-day hold. A breakout rule is not paid for this.; The 'clean event calendar' covers only earnings (next 2027-03-02). December investor conferences, where integration, dilution or guidance commentary could move the stock, fall inside the holding period.; Market drawdown: SPY is below its SMA20, SMA50 and SMA200, with 20-day volatility of 27.8% against 15.1% over 250 days. CRWD has 1.20 beta.; Gap risk through stops: ATR is 6.1% of price and 20-day volatility is 79.3%, well above the 60.8% 250-day figure.; Further insider selling or post-earnings profit-taking after recent CEO and director sales. -> half size (applied once) |
| cooloff | ok | loss streak 0 (cool-off at 3) |
| calibration | ok | p = clamp(0.440 x scale 1.000 - margin 0.050) = 0.390 (0 resolved calls) |
| expected_value | ok | EV +0.254R = 0.390 x 2.250R - 0.610 x 1R - costs 0.013R; avg win = half at T1 + half at T2, optimistic: assumes the T2 half reaches T2 whenever T1 is hit (in practice it may stop out or time out after T1) |
| kelly | ok | 0.25 x Kelly 0.119 = 2.97% risk; above the 1.0% rule, which caps it -> risk 1.00% of equity |
| cap_risk | cap | 4.09 shares: risk $100.06 (1.00% of equity) / R 24.46 |
| cap_position | ok | 7.49 shares: position cap $2,001 (20.0% of equity) / entry 267.31 |
| cap_liquidity | ok | 109,051.47 shares: 1.0% of 20d ADV $2,915,054,970 / entry 267.31 |
| cap_gap_stress | ok | 5.26 shares: a 2 ATR gap past the stop loses 57.07/share; max 3.0% of equity = $300 |
| cap_exposure | ok | 32.90 shares: gross exposure headroom $8,796 / entry 267.31 |
| quantity | ok | floor(min caps 4.09) = 4 (cap_risk binds), halved once -> 2; risk $48.92, notional $534.62 |

### Model calls

| role | backend | model | in | out | USD | billed | s | ok |
|---|---|---|---|---|---|---|---|---|
| thesis | gemini_api | gemini-4-neon | 3,976 | 10,296 | 0.1664 | API | 51 | yes |
| critic | claude_cli | claude-sonnet-5-5 | 16,020 | 3,654 | 0.0779 | plan | 112 | yes |
| judge | claude_cli | claude-opus-5-5 | 22,524 | 920 | 0.1571 | plan | 103 | yes |

<details><summary>Evidence given to the models</summary>

# EVIDENCE

# CRWD data pack, as of 2026-12-04 (date of the last daily bar)
All prices and metrics are as of the close on 2026-12-04. Prices: Alpaca market data, daily bars, SIP feed, split+dividend adjusted. Metrics: computed by quantdesk (Python) from those bars, using bars up to the as-of date only. Returns and drawdowns are simple, in percent; benchmark column is SPY on the same date.

## Price and risk metrics (as of 2026-12-04)
| Metric | CRWD | SPY |
|---|---:|---:|
| Last close | 267.31 | 728.08 |
| Return 1d | -1.6% | -1.5% |
| Return 5d | +23.1% | -0.0% |
| Return 20d | +23.1% | -0.7% |
| Return 60d | +28.0% | -3.7% |
| Return 250d | +108.8% | +7.3% |
| SMA20 | 230.11 | 734.08 |
| SMA50 | 244.42 | 753.89 |
| SMA200 | 182.00 | 732.42 |
| RSI14 (Wilder) | 63.1 | 44.8 |
| ATR14 (Wilder) | 16.30 | 13.17 |
| ATR14 % of close | 6.1% | 1.8% |
| Vol 20d annualized | 79.3% | 27.8% |
| Vol 250d annualized | 60.8% | 15.1% |
| Max drawdown 250d | -32.6% | -11.5% |
| 52w high | 286.99 | 781.62 |
| 52w low | 85.68 | 626.11 |
| Avg $ volume 20d | $2.9B | $43.0B |

Derived: close vs SMA50: +9.4%; close vs SMA200: +46.9%; vs 52w high: -6.9%; 60d return minus SPY: +31.7%; beta vs SPY (250d): 1.20.

## Earnings (source: Yahoo Finance via yfinance)
Next report: 2027-03-02 (88 calendar days after 2026-12-04).
Last reports, newest first: 2026-11-23 EPS 0.34 vs est 0.31 (+9.2%); 2026-08-26 EPS 0.31 vs est 0.29 (+6.4%); 2026-06-03 EPS 0.28 vs est 0.27 (+3.0%); 2026-03-03 EPS 0.28 vs est 0.28 (+1.6%); 2025-12-02 EPS 0.24 vs est 0.24 (+2.0%); 2025-08-27 EPS 0.23 vs est 0.21 (+12.1%); 2025-06-03 EPS 0.18 vs est 0.16 (+10.6%); 2025-03-04 EPS 0.26 vs est 0.21 (+19.9%).

## Insider trades (source: SEC EDGAR Form 4 XML (open-market P/S codes only))
Not available.

## Recent SEC filings (source: SEC EDGAR submissions API)
None found (or not available).

## News, newest first (source: Alpaca news API (publisher in brackets); times ET)
- 2026-12-04 06:31 [fiscal.ai] KeyBanc Analyst Adjusts CrowdStrike Price Target — KeyBanc analyst Eric Heath maintained a 'Buy' rating on CrowdStrike Holdings, Inc. while increasing the price target from $265 to $290.
- 2026-12-03 11:01 [fiscal.ai] CrowdStrike Named Visionary Leader in Frost Radar: Endpoint Security 2026 — CrowdStrike has been recognized as a Visionary Leader in the Frost Radar: Endpoint Security, 2026 report, ranking highest in growth and innovation.
- 2026-12-03 07:31 [fiscal.ai] Cybersecurity Stocks Surge Following Industry-Wide Call for Post-Quantum Encryption Upgrades — CrowdStrike shares rose in premarket trading following a joint statement from major technology companies urging organizations to adopt post-quantum cryptography.
- 2026-12-03 06:31 [fiscal.ai] CrowdStrike Director Sameer K. Gandhi Sells Shares — CrowdStrike Holdings, Inc. director Sameer K. Gandhi sold 14,000 shares of Class A common stock on December 1, 2026.
- 2026-12-03 06:31 [fiscal.ai] CrowdStrike CEO George Kurtz Sells Shares — CrowdStrike Holdings, Inc. President and CEO George Kurtz sold 20,000 shares of Class A common stock on November 30, 2026.
- 2026-12-02 20:01 [fiscal.ai] NVIDIA Joins Agentic SOC Alliance to Advance AI-Driven Security Operations — NVIDIA has joined the Agentic SOC Alliance, a coalition co-founded by CrowdStrike, to help define an open architecture for AI-driven security operations.
- 2026-12-02 14:01 [fiscal.ai] CrowdStrike Named a Leader in 2026 Gartner Magic Quadrants for ISOC and SIEM — CrowdStrike has been recognized as a Leader in the inaugural 2026 Gartner Magic Quadrant for Integrated Security Operations Center Systems and the 2026 Gartner Magic Quadrant for Security Information and Event Managemen…
- 2026-12-01 09:31 [fiscal.ai] CrowdStrike and Amazon Expand Strategic Partnership — CrowdStrike and Amazon Web Services (AWS) are deepening their collaboration through mutual investments and expanded joint go-to-market efforts.
- 2026-12-01 06:31 [fiscal.ai] CrowdStrike Expands Collaboration with NVIDIA to Enhance AI Security — CrowdStrike has announced an expanded partnership with NVIDIA to integrate NVIDIA Groq 3 LPX into its Falcon Guardian platform, aiming to accelerate AI inference and improve real-time threat detection.
- 2026-11-30 09:31 [fiscal.ai] CrowdStrike Cloud Security Surpasses $1 Billion Ending ARR and Launches AI Security Innovations — CrowdStrike announced that its Cloud Security business has exceeded $1 billion in ending annual recurring revenue (ARR) and introduced new Falcon Cloud Security capabilities for AI-driven environments.
- 2026-11-26 07:31 [fiscal.ai] CrowdStrike Joins Coalition for BT's 'Cyber Prepared UK' Initiative — CrowdStrike is partnering with BT and other industry leaders to support a new nationwide cyber resilience training program for small businesses in the UK.
- 2026-11-25 11:01 [fiscal.ai] CrowdStrike Announces Participation in Upcoming Investor Conferences — CrowdStrike Holdings, Inc. announced its scheduled participation in three major investor conferences throughout December 2026.
- 2026-11-25 08:02 [fiscal.ai] BMO Capital Adjusts CrowdStrike Price Target to $247 From $295 — BMO Capital Markets has lowered its price target for CrowdStrike Holdings, Inc. from $295 to $247.
- 2026-11-24 09:32 [fiscal.ai] Multiple Analysts Adjust Price Targets for CrowdStrike Holdings — Several financial institutions, including Baird, Stifel, Bernstein, BNP Paribas, Wells Fargo, and Guggenheim, updated their price targets and ratings for CrowdStrike Holdings, Inc. on November 24, 2026.
- 2026-11-24 06:31 [fiscal.ai] Guggenheim Upgrades CrowdStrike to Buy with $280 Price Target — Guggenheim has upgraded its rating on CrowdStrike Holdings, Inc. to 'Buy' and established a price target of $280 per share.
- 2026-11-23 06:31 [fiscal.ai] CrowdStrike to Acquire Zscaler in $43.9 Billion All-Stock Transaction — CrowdStrike has entered into a definitive agreement to acquire cybersecurity firm Zscaler in an all-stock deal valued at approximately $43.9 billion.
- 2026-11-23 06:31 [fiscal.ai] CrowdStrike Reports Third Quarter Fiscal Year 2027 Financial Results — CrowdStrike announced its financial results for the third quarter of fiscal year 2027, highlighting record growth and platform consolidation.
- 2026-11-20 17:32 [fiscal.ai] CrowdStrike in Talks to Acquire Zscaler — CrowdStrike Holdings, Inc. is reportedly in negotiations to acquire cybersecurity firm Zscaler.

## Data warnings
- SEC_USER_AGENT is empty: EDGAR filings and Form 4 insider data unavailable

## Python screen (2026-12-04)
Each strategy was walk-forward tested; OOS = out-of-sample. A candidate needs a passing strategy whose position turned on in the last few bars.

| strategy | OOS Sharpe | buy-hold Sharpe (same days) | deflated Sharpe | OOS trades | max DD | position now | bars since entry | passes |
|---|---|---|---|---|---|---|---|---|
| trend_sma | 0.89 | 1.49 | 0.76 | 7 | -50% | long | 143 | no |
| tsmom | 1.15 | 1.37 | 0.88 | 9 | -46% | long | 173 | no |
| donchian_breakout | 1.00 | 0.79 | 0.86 | 14 | -32% | long | 1 | yes |
| rel_strength | 1.07 | 1.49 | 0.86 | 16 | -43% | long | 5 | yes |
| pullback_in_trend | 0.27 | 1.49 | 0.30 | 29 | -40% | flat | - | no |
| pead | 1.04 | 0.80 | 0.90 | 12 | -12% | long | 7 | no |

Strategy definitions (current parameters):
- trend_sma (fast=20, slow=200): Long while close > SMA(slow) and SMA(fast) > SMA(slow). Evidence: Faber 2007, 'A Quantitative Approach to Tactical Asset Allocation'
- tsmom (lookback=252): Long while the trailing lookback-day return is positive. Evidence: Moskowitz, Ooi & Pedersen 2012, 'Time series momentum'
- donchian_breakout (entry=20, exit=20): Enter on a close above the highest high of the prior `entry` bars; exit on a close below the lowest low of the prior `exit` bars. Evidence: Classic trend following (Donchian channel breakout)
- rel_strength (lookback=63, trend=200): Long while the lookback-day return minus the benchmark's is positive and close > SMA(trend). Evidence: Jegadeesh & Titman 1993, momentum (relative version)
- pullback_in_trend (rsi_len=2, entry_rsi=25, max_hold=10): Enter when close > SMA200 and RSI(rsi_len) < entry_rsi; exit when close > SMA5 or after max_hold bars. Evidence: Short-term reversal inside a long-term trend
- pead (min_surprise=2, hold=40): After an earnings report with surprise_pct >= min_surprise and a positive next-day return, long for `hold` bars. Zero signal without earnings data. Evidence: Bernard & Thomas 1989, post-earnings-announcement drift

Base rates after past `donchian_breakout` entries (18 entries, 20-bar window, before costs; partly in-sample):

| stop (ATR) | Target 1 (R) | T1 before stop | stop first | mean R |
|---|---|---|---|---|
| 1.5 | 1 | 50% | 44% | +0.05 |
| 1.5 | 1.5 | 50% | 44% | +0.30 |
| 1.5 | 2 | 28% | 50% | +0.27 |
| 2 | 1 | 56% | 28% | +0.27 |
| 2 | 1.5 | 28% | 33% | +0.29 |
| 2 | 2 | 28% | 33% | +0.42 |
| 2.5 | 1 | 50% | 22% | +0.33 |
| 2.5 | 1.5 | 33% | 22% | +0.46 |
| 2.5 | 2 | 22% | 22% | +0.57 |

</details>
