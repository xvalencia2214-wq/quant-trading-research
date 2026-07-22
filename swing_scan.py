"""
MARKET SCOUT — the swing division stops fishing two ponds and hunts the ocean.

Cross-sectional momentum, one of the most documented edges in finance:
  * Each week, rank ~100 liquid US names by their 6-month performance.
  * Keep only names trading above their own 200-day average (the regime rule).
  * Hold the top N equal-weight; rotate weekly. Decisions use only data
    available at the time; trades pay slippage on every rotation.

Breadth is one of the few genuine advantages a small account has: instead of
asking "is SPY going up?", Scout asks "which 5 of 100 are strongest?"

HONESTY WARNING, baked in and non-negotiable: this universe is TODAY's liquid
names, so history is flattered by survivorship bias — companies that collapsed
and vanished aren't in the list to hurt the backtest. Treat these results as a
screening interview only. The REAL exam is paper trading forward, where the
bias does not exist.

Usage:
  py swing_scan.py scan        Real data (bulk download, cached; first run ~1-2 min)
  py swing_scan.py selftest    Machinery check on a synthetic panel (offline)
"""

import argparse
import math
import os
import time

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")

UNIVERSE = [
    # tech / software / semis
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "AMD", "INTC",
    "MU", "QCOM", "TXN", "ADI", "ADBE", "CRM", "ORCL", "CSCO", "IBM", "NOW",
    "SNOW", "PLTR", "UBER", "ABNB", "SHOP", "NET", "DDOG", "CRWD", "ZS", "PANW",
    "ANET", "SMCI", "DELL", "HPQ",
    # communications / media
    "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "SPOT", "RBLX",
    # consumer
    "KO", "PEP", "PG", "CL", "COST", "WMT", "TGT", "HD", "LOW", "MCD",
    "SBUX", "NKE", "LULU", "CMG", "DPZ", "EL", "K", "GIS",
    # financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "SCHW", "BLK", "V", "MA",
    "AXP", "PYPL", "COIN", "HOOD", "PGR", "AFL",
    # healthcare
    "UNH", "JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY", "AMGN", "GILD", "CVS",
    "TMO", "DHR", "ISRG", "MRNA",
    # energy / industrials / materials
    "XOM", "CVX", "COP", "SLB", "OXY", "GE", "BA", "CAT", "DE", "HON",
    "UPS", "FDX", "LMT", "RTX", "NOC", "F", "GM", "MMM", "DOW", "LIN",
    "FCX", "NEM",
    # utilities / real estate
    "NEE", "DUK", "SO", "PLD", "AMT",
]
BENCHMARK = "SPY"
TOP_N = 5
LOOKBACK_WEEKS = 26          # ~6 months of relative strength
SLIPPAGE_BPS = 5.0
YEARS = 5
CAPITAL = 50.0               # Scout's bankroll if hired


def get_universe_prices(years: int = YEARS) -> pd.DataFrame:
    """Daily closes for the whole universe + benchmark, cached per day."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"universe_{years}y_{time.strftime('%Y%m%d')}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("\nRun first:  pip install yfinance\n")
    tickers = sorted(set(UNIVERSE + [BENCHMARK]))
    print(f"  downloading {len(tickers)} tickers x {years}y of daily data (cached after this)...")
    raw = yf.download(tickers, period=f"{years}y", interval="1d",
                      auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    closes = closes.dropna(how="all")
    if closes.empty:
        raise RuntimeError("No data returned — check your internet connection.")
    closes.to_csv(cache)
    return closes


def synthetic_panel(n: int = 40, days: int = 1300, seed: int = 11) -> pd.DataFrame:
    """Fake daily closes for offline machinery checks. NOT real market data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    data = {}
    for i in range(n):
        drift = rng.normal(0.0003, 0.0004)
        rets = rng.normal(drift, 0.02, days)
        data[f"SYN{i:02d}"] = 100 * np.exp(np.cumsum(rets))
    data[BENCHMARK] = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, days)))
    return pd.DataFrame(data, index=idx)


def scout_backtest(closes: pd.DataFrame, capital: float = CAPITAL) -> None:
    # need reasonably complete histories; drop stragglers, report them
    keep = closes.columns[closes.notna().mean() > 0.9]
    dropped = sorted(set(closes.columns) - set(keep))
    closes = closes[keep]
    if dropped:
        print(f"  (excluded for incomplete history: {', '.join(dropped[:12])}"
              + (" ..." if len(dropped) > 12 else "") + ")")
    bench = closes[BENCHMARK]
    stocks = closes.drop(columns=[BENCHMARK])

    weekly = stocks.resample("W-FRI").last()
    weekly_rets = weekly.pct_change()
    momentum = weekly.pct_change(LOOKBACK_WEEKS)
    sma200 = stocks.rolling(200).mean().resample("W-FRI").last()
    eligible = weekly > sma200
    score = momentum.where(eligible)

    in_top = score.rank(axis=1, ascending=False) <= TOP_N
    weights = in_top.astype(float)
    weights = weights.where(score.notna(), 0.0)
    row_sums = weights.sum(axis=1).replace(0, np.nan)
    weights = weights.div(row_sums, axis=0).fillna(0.0)   # cash when nothing qualifies

    slip = SLIPPAGE_BPS / 10000.0
    gross = (weights.shift(1) * weekly_rets).sum(axis=1)
    costs = weights.diff().abs().sum(axis=1).shift(1).fillna(0.0) * slip
    net = (gross - costs).iloc[LOOKBACK_WEEKS + 1:]

    equity = capital * (1 + net.fillna(0)).cumprod()
    bench_w = bench.resample("W-FRI").last().pct_change().iloc[LOOKBACK_WEEKS + 1:]
    bench_eq = capital * (1 + bench_w.fillna(0)).cumprod()

    years = max((equity.index[-1] - equity.index[0]).days, 1) / 365.25
    cagr = (equity.iloc[-1] / capital) ** (1 / years) - 1 if equity.iloc[-1] > 0 else float("nan")
    b_cagr = (bench_eq.iloc[-1] / capital) ** (1 / years) - 1
    sharpe = float(net.mean() / net.std() * math.sqrt(52)) if net.std() > 0 else float("nan")
    maxdd = float((equity / equity.cummax() - 1).min())
    b_maxdd = float((bench_eq / bench_eq.cummax() - 1).min())
    avg_turnover = float(weights.diff().abs().sum(axis=1).mean()) / 2

    print(f"\n{'':<22}{'SCOUT':>12}{'SPY (hold)':>12}")
    print("-" * 46)
    print(f"{'Final $ (from $' + f'{capital:.0f})':<22}{equity.iloc[-1]:>12.2f}{bench_eq.iloc[-1]:>12.2f}")
    print(f"{'CAGR':<22}{cagr:>11.1%}{b_cagr:>12.1%}")
    print(f"{'Sharpe (weekly)':<22}{sharpe:>12.2f}{'':>12}")
    print(f"{'Max drawdown':<22}{maxdd:>11.1%}{b_maxdd:>12.1%}")
    print(f"{'Avg weekly turnover':<22}{avg_turnover:>11.1%}{'':>12}")

    last = score.iloc[-1].dropna().sort_values(ascending=False)
    picks = list(last.index[:TOP_N])
    print(f"\nScout's picks THIS week (top {TOP_N} by 6-month strength, above 200-day):")
    for p in picks:
        print(f"  {p:<6}  6-mo momentum {last[p]:+.1%}")
    print("\nHONESTY NOTE: this universe is today's survivors, so history is flattered.")
    print("Screening only. If Scout looks good here, the real exam is paper-forward.")


def latest_picks(closes: pd.DataFrame, exclude: set | None = None) -> list:
    """Scout's current top-N: strongest 6-month momentum among names above
    their 200-day average, skipping any symbols reserved by other bots."""
    exclude = exclude or set()
    keep = closes.columns[closes.notna().mean() > 0.9]
    stocks = closes[keep].drop(columns=[BENCHMARK], errors="ignore")
    weekly = stocks.resample("W-FRI").last()
    momentum = weekly.pct_change(LOOKBACK_WEEKS)
    sma200 = stocks.rolling(200).mean().resample("W-FRI").last()
    score = momentum.where(weekly > sma200).iloc[-1].dropna()
    ranked = [s for s in score.sort_values(ascending=False).index if s not in exclude]
    return ranked[:TOP_N]


def paper_rebalance() -> None:
    """Scout's live tryout: rebalance its $50 slice of the Alpaca PAPER account
    into this week's picks. House rule: symbols owned by the daily swing crew
    (config.BOTS) are reserved — Scout skips them so no two bots ever fight
    over one position. Run once a week, Friday after the close."""
    import config
    from paper_trader import get_client
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    reserved = {s for bot in config.BOTS for s in bot["symbols"]}
    print(f"Reserved for the daily crew (Scout skips): {', '.join(sorted(reserved))}")
    closes = get_universe_prices()
    picks = latest_picks(closes, exclude=reserved)
    print(f"Scout's picks this week: {', '.join(picks)}")

    client = get_client()
    universe_set = set(UNIVERSE)
    held = {p.symbol: float(p.market_value) for p in client.get_all_positions()}
    scout_held = {s: v for s, v in held.items() if s in universe_set and s not in reserved}

    per_slot = round(CAPITAL / TOP_N * 0.95, 2)
    for sym in sorted(scout_held):
        if sym not in picks:
            client.close_position(sym)
            print(f"[Scout] SELL all {sym} (~${scout_held[sym]:.2f}) — dropped from top {TOP_N}")
    for sym in picks:
        if sym not in scout_held:
            client.submit_order(MarketOrderRequest(
                symbol=sym, notional=per_slot,
                side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
            print(f"[Scout] BUY  ~${per_slot:.2f} of {sym}")
        else:
            print(f"[Scout] {sym}: keeping (still in top {TOP_N})")
    print("\nDone. Scout rebalances weekly — run this again next Friday after the close.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Market Scout — cross-sectional momentum")
    parser.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest", "paper"])
    args = parser.parse_args()
    if args.command == "scan":
        print(f"\n=== MARKET SCOUT — {len(UNIVERSE)} names, top {TOP_N}, weekly rotation ===")
        try:
            scout_backtest(get_universe_prices())
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py swing_scan.py selftest` runs offline.)")
    elif args.command == "paper":
        try:
            paper_rebalance()
        except RuntimeError as e:
            raise SystemExit(f"\n{e}")
    else:
        print("\nSELF-TEST: synthetic panel. Machinery check only — NOT real results.")
        print(f"\n=== MARKET SCOUT — synthetic, top {TOP_N}, weekly rotation ===")
        scout_backtest(synthetic_panel())


if __name__ == "__main__":
    main()
