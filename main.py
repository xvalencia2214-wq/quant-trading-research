"""
Your AI trading bot agency — command line.  (v1.2)

  py main.py backtest    Backtest every bot on REAL market data (needs internet)
  py main.py selftest    Full pipeline check on synthetic prices (works offline)
  py main.py paper       One paper-trading pass on Alpaca (needs free API keys)
  py main.py export      Dump the trade journal to trades.csv / runs.csv

v1.2: 20 years of history (2008 crash included), a 200-day market-regime
filter, and TWO scoreboards — the full period and the recent 3 years — each
judged against buy-and-hold. A bot must be good in both to keep its job.
"""

import argparse

import numpy as np
import pandas as pd

import backtest
import config
import data
import journal
import strategies


def synthetic_df(days: int = 750, seed: int = 7) -> pd.DataFrame:
    """Random-walk prices for offline pipeline testing. NOT real market data."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.012, days)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.002, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, days)))
    volume = rng.integers(1_000_000, 5_000_000, days)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def run_roster(get_df, label: str, since=None, log: bool = True) -> None:
    """Backtest every bot and print one scoreboard. `since` limits the window."""
    print(f"\n=== BOT AGENCY BACKTEST — {label} ===")
    print(f"Each bot manages ${config.STARTING_CAPITAL:.2f}, split across its symbols."
          + ("  [regime filter ON]" if getattr(config, "REGIME_FILTER", False) else ""))
    print()

    header = (f"{'Bot':<10}{'Symbol':<8}{'Final $':>9}{'B&H $':>9}{'Return':>9}{'CAGR':>8}"
              f"{'MaxDD':>8}{'Sharpe':>8}{'Trades':>8}{'Win %':>7}")
    print(header)
    print("-" * len(header))

    total_start, total_final, total_bh = 0.0, 0.0, 0.0
    for bot in config.BOTS:
        strat = strategies.STRATEGIES[bot["strategy"]]
        per_symbol = config.STARTING_CAPITAL / len(bot["symbols"])
        for symbol in bot["symbols"]:
            df_full = get_df(symbol)
            target = strat(df_full, **bot.get("params", {}))
            if getattr(config, "REGIME_FILTER", False):
                target = strategies.apply_regime_filter(df_full, target)

            if since is not None:
                df = df_full.loc[df_full.index >= since]
                target = target.loc[df.index]
            else:
                df = df_full
            if len(df) < 30:
                print(f"{bot['name']:<10}{symbol:<8}  (not enough data in this window)")
                continue

            res = backtest.run(
                df, target, per_symbol,
                stop_loss_pct=config.STOP_LOSS_PCT,
                slippage_bps=config.SLIPPAGE_BPS,
                commission=config.COMMISSION_PER_TRADE,
                max_position_pct=config.MAX_POSITION_PCT,
                symbol=symbol,
            )
            m = backtest.metrics(res)
            if log:
                journal.log_backtest(bot["name"], symbol, m, res.trades)
            # Benchmark: what the same money does if you just buy day 1 and hold.
            bh_final = per_symbol * float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0])
            total_start += per_symbol
            total_final += m["final"]
            total_bh += bh_final
            print(f"{bot['name']:<10}{symbol:<8}{m['final']:>9.2f}{bh_final:>9.2f}"
                  f"{m['total_return']:>8.1%}{m['cagr']:>8.1%}"
                  f"{m['max_drawdown']:>8.1%}{m['sharpe']:>8.2f}"
                  f"{m['trades']:>8d}{(m['win_rate'] * 100 if m['win_rate'] == m['win_rate'] else 0):>6.0f}%")

    print("-" * len(header))
    pnl = total_final - total_start
    print(f"{'AGENCY':<10}{'ALL':<8}{total_final:>9.2f}{total_bh:>9.2f}{(total_final / total_start - 1):>8.1%}"
          f"   started with ${total_start:.2f}, P&L ${pnl:+.2f}")
    if total_final > total_bh:
        print(f"VERDICT: bots ${total_final:.2f} vs buy-and-hold ${total_bh:.2f} — the bots EARNED their keep.")
    else:
        print(f"VERDICT: bots ${total_final:.2f} vs buy-and-hold ${total_bh:.2f} — doing NOTHING would have made more.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI trading bot agency")
    parser.add_argument("command", nargs="?", default="backtest",
                        choices=["backtest", "selftest", "paper", "export"])
    args = parser.parse_args()

    if args.command == "backtest":
        try:
            fetch = lambda s: data.get_daily(s, years=config.YEARS_OF_HISTORY)
            run_roster(fetch, f"FULL {config.YEARS_OF_HISTORY} YEARS (crashes included)")
            cutoff = pd.Timestamp.today() - pd.DateOffset(years=3)
            run_roster(fetch, "RECENT 3 YEARS ONLY", since=cutoff, log=False)
            print("\nWhy two tables? A bot must earn its keep in BOTH the long haul")
            print("(2008, 2020, 2022 included) and the recent market. One lucky era proves nothing.")
            print("Full trade-by-trade detail saved to journal.db  (py main.py export)")
            print("Reminder: backtests are a filter, not a promise. Paper trade before real money.")
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py main.py selftest` runs offline to check the machinery.)")
    elif args.command == "selftest":
        print("\nSELF-TEST: synthetic random-walk prices. This checks the machinery.")
        print("The numbers below are NOT real market performance.")
        run_roster(lambda s: synthetic_df(seed=sum(map(ord, s))), "SYNTHETIC, FULL")
        cutoff = pd.Timestamp.today() - pd.DateOffset(months=18)
        run_roster(lambda s: synthetic_df(seed=sum(map(ord, s))), "SYNTHETIC, RECENT", since=cutoff, log=False)
    elif args.command == "paper":
        import paper_trader
        paper_trader.run_once()
    elif args.command == "export":
        journal.export_csv()


if __name__ == "__main__":
    main()
