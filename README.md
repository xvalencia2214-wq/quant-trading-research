# Quant Trading Agency — an automated strategy research & paper-trading system

A from-scratch quantitative research platform that designs trading strategies,
tests them with academic rigor, and runs the survivors live against real market
prices in a paper (simulated-money) brokerage account. Built in Python.

**The headline isn't a magic money machine — it's the opposite, and that's the point.**
Across ~25 pre-registered strategy candidates, the system *disproved* far more than
it confirmed, exactly as honest research should. It found that simple intraday
("day-trading") edges do not survive realistic transaction costs, and it identified
one trend-following strategy that held up under strict out-of-sample testing. Every
claim in this repo is backed by a reproducible backtest and a forward paper record.

---

## Why this project is worth a look

It demonstrates, in one codebase, the full loop a quantitative analyst or data
scientist actually runs:

- **Data engineering** — a resilient market-data layer with multiple providers and local caching.
- **Simulation** — an event-driven backtester with no look-ahead bias, modeled slippage, and gap-aware stop-losses.
- **Statistics done honestly** — pre-registered pass/fail criteria, train/test **holdouts**, and explicit defenses against multiple-testing bias.
- **Live systems** — a real brokerage API integration (Alpaca) placing fractional-share orders, plus scheduled automation.
- **Intellectual honesty** — strategies are killed the moment they fail their pre-registered bar. No curve-fitting, no moving goalposts.

---

## Key results (all reproducible)

| Question | Method | Honest finding |
|---|---|---|
| Do intraday breakout / reversion / gap patterns beat costs? | ~20 candidates on minute data (ETFs + high-vol names), pre-registered profit-factor bar, sealed holdout | **No.** Long-only intraday edges arbitrage down to ~the cost of trading them. 0 survivors. |
| Do longer-horizon (swing) strategies survive out-of-sample? | 12 candidates × up to 6 markets, discovery/holdout split | **Sometimes.** 1 survivor: a triple-moving-average trend filter, robust across SPY/QQQ/GLD. |
| Can a defensive hedge lower portfolio risk? | Monthly risk-on/risk-off rotation (SPY↔TLT/GLD/cash) | Protected (−24% vs −34% for SPY) but failed independence in 2022 when bonds fell with stocks. Archived. |
| Do backtests predict live results? | Forward "proof ledger": daily paper equity vs a buy-and-hold benchmark | In progress — a walk-forward track record, because only forward results count. |

The recurring lesson — that public-price-pattern edges are competed away to the cost
line — is consistent with the academic market-efficiency literature, and the system
reached it empirically rather than by assumption.

---

## Architecture

```
data.py            Market data: yfinance → Stooq fallback → local CSV cache
backtest.py        Event-driven simulator: next-bar fills, slippage, gap-aware stops, metrics
strategies.py      Strategy library: momentum, RSI mean-reversion, breakout, triple-MA, regime filter
risk.py            Position sizing, stop levels, daily loss limit
journal.py         SQLite trade/run journal (every simulated trade, forever)
paper_trader.py    Alpaca paper-account executor (fractional market orders) — PAPER-only by design
swing_scan.py      Cross-sectional momentum over a ~105-name universe (rank, filter, rotate)
day_mode.py        Intraday backtester (opening-range, VWAP, gap strategies) on minute bars
day_interviews.py  Multi-candidate audition with discovery/holdout split
swing_interviews.py Position-strategy audition across multiple asset classes
hedge_bot.py       Defensive rotation backtester, judged on drawdown & correlation
proof.py           Forward paper-vs-benchmark "proof ledger" with pre-registered gates
config.py          The roster: which strategies trade which symbols with what capital
```

## Methodology highlights (the part quants care about)

- **No look-ahead:** every signal computed at a bar's close is only *acted on* at the
  next bar's open. Indicators are computed on full history, then windows are sliced —
  so a holdout test never leaks past data.
- **Costs are never free:** slippage is charged on every fill; commissions configurable.
  Stop-losses are gap-aware (a gap through the stop fills at the worse price).
- **Pre-registration:** each strategy's pass/fail thresholds are fixed *before* results
  are seen and recorded in a project log. Failing strategies are archived, not tuned.
- **Train/test holdout:** history is split into a discovery portion and a **sealed**
  portion; a candidate must clear the bar on data it never influenced.
- **Multiple-testing awareness:** because testing many candidates guarantees lucky
  winners, survivors must clear a *majority of markets* out-of-sample, and a standout
  effect (a gap-fill signal) was retested on entirely fresh tickers before any verdict.
- **Forward proof:** a live paper track record is treated as the only real evidence;
  backtests are explicitly regarded as a filter, not a promise.

## Tech stack

Python · pandas · NumPy · alpaca-py (brokerage REST API) · yfinance / Stooq · SQLite ·
HTML/CSS/JS (interactive monitoring dashboard) · PowerShell + Windows Task Scheduler
(unattended scheduling with wake-from-sleep).

## Running it

```bash
pip install -r requirements.txt
python main.py backtest          # backtest the roster on real data, vs buy-and-hold
python swing_interviews.py       # audition new strategies with a sealed holdout
python main.py paper             # one paper-trading pass (needs free Alpaca paper keys)
python proof.py report           # the forward paper-vs-SPY track record
```

## Honest limitations

- Free minute data (IEX) covers a fraction of volume; live fills would differ.
- Survivorship bias exists in the cross-sectional universe (today's listed names);
  the forward paper record is the bias-free test and is still accumulating.
- Capital is intentionally tiny (paper); results are about *method*, not income.

## What I'd build next

A portfolio-level allocator (risk-parity / vol-targeting across the surviving bots),
a proper corporate-actions-adjusted data source, and a transaction-cost model
calibrated to live fills — then a longer forward paper period before any real capital.

---

*Built as an independent research project. Every strategy shown was evaluated under
identical, pre-registered rules; most were rejected. The discipline is the deliverable.*
