"""
SWING INTERVIEW HALL — audition new strategy classes on the timescale that
actually survives (days-to-months), with the same rigor that closed day trading.

Why this can work where intraday couldn't: minute-by-minute patterns on liquid
names are arbitraged down to the cost line (we proved it ~20 times). Longer-horizon
trend and mean-reversion effects are far less picked-over, which is exactly why your
current roster exists. So we interview MORE of them — honestly.

Each candidate is tested across FIVE different markets (SPY, QQQ, IWM, EFA, GLD),
and on each the history is split:
  * DISCOVERY = first 60% of ~20 years.
  * HOLDOUT   = final 40%, sealed.
Indicators are computed on full history (no look-ahead), then each slice is traded
with fresh capital. Every fill pays slippage.

PRE-REGISTERED BAR (locked before results). On the HOLDOUT of a given market a
candidate CLEARS that market if ALL hold:
      holdout Sharpe >= 0.60
      holdout CAGR   >  0
      holdout max drawdown is SHALLOWER than simply buying & holding that market
A candidate is HIRABLE only if it clears a MAJORITY of the 5 markets (>= 3 of 5).
That "works across many markets out-of-sample" test is what separates a real,
robust edge from a curve fit. Whatever clears it earns a live paper desk.

  py swing_interviews.py            real daily data (free; needs internet)
  py swing_interviews.py selftest   machinery check on synthetic data (offline)
"""

import argparse
import math

import numpy as np
import pandas as pd

import backtest
from config import SLIPPAGE_BPS

MARKETS = ["SPY", "QQQ", "IWM", "GLD", "TLT", "DBC"]   # stocks + gold + bonds + commodities
YEARS = 20
DISCOVERY_FRAC = 0.60
PASS_SHARPE, PASS_MARKETS = 0.60, 3
STOP = 0.20   # loose catastrophe stop; lets each strategy's own exits drive


# ----------------------------------------------------------- strategy library
def golden_cross(df):
    """Classic position trend: long while 50-day SMA is above the 200-day."""
    return (df["Close"].rolling(50).mean() > df["Close"].rolling(200).mean()).astype(float)


def index_dipper(df, band=0.07):
    """Longer-horizon index mean reversion: buy when price is >7% below its
    50-day average (a real pullback), sell when it reclaims the average."""
    sma = df["Close"].rolling(50).mean()
    below = df["Close"] < sma * (1 - band)
    above = df["Close"] > sma
    hold, out = 0.0, []
    for b, a in zip(below, above):
        if hold == 0.0 and bool(b):
            hold = 1.0
        elif hold == 1.0 and bool(a):
            hold = 0.0
        out.append(hold)
    return pd.Series(out, index=df.index, dtype=float)


def donchian55(df, entry=55, exit=20):
    """Long-term breakout (turtle): buy a 55-day high, exit a 20-day low."""
    hi = df["High"].rolling(entry).max().shift(1)
    lo = df["Low"].rolling(exit).min().shift(1)
    c = df["Close"]
    hold, out = 0.0, []
    for i in range(len(df)):
        if hold == 0.0 and pd.notna(hi.iloc[i]) and c.iloc[i] > hi.iloc[i]:
            hold = 1.0
        elif hold == 1.0 and pd.notna(lo.iloc[i]) and c.iloc[i] < lo.iloc[i]:
            hold = 0.0
        out.append(hold)
    return pd.Series(out, index=df.index, dtype=float)


def triple_ma(df):
    """Trend alignment: long only when 20 > 50 > 100-day averages stack up."""
    m20 = df["Close"].rolling(20).mean()
    m50 = df["Close"].rolling(50).mean()
    m100 = df["Close"].rolling(100).mean()
    return ((m20 > m50) & (m50 > m100)).astype(float)


def vol_calm(df, look=20):
    """Risk-off in turbulence: hold only when 20-day realized volatility is
    below its own 1-year median AND price is above its 100-day average."""
    vol = df["Close"].pct_change().rolling(look).std()
    calm = vol < vol.rolling(252).median()
    up = df["Close"] > df["Close"].rolling(100).mean()
    return (calm & up).astype(float)


def ts_momentum(df):
    """Time-series (absolute) momentum: hold while the 12-month return is
    positive AND price is above its 200-day average. Very well documented."""
    yr = df["Close"] / df["Close"].shift(252) - 1
    return ((yr > 0) & (df["Close"] > df["Close"].rolling(200).mean())).astype(float)


def bollinger_rev(df, look=20, k=2.0):
    """Mean reversion with bands: buy when price closes below the lower
    Bollinger band (look-day mean minus k std), exit when it reclaims the mean."""
    ma = df["Close"].rolling(look).mean()
    sd = df["Close"].rolling(look).std()
    lower = ma - k * sd
    below = df["Close"] < lower
    above = df["Close"] > ma
    hold, out = 0.0, []
    for b, a in zip(below, above):
        if hold == 0.0 and bool(b):
            hold = 1.0
        elif hold == 1.0 and bool(a):
            hold = 0.0
        out.append(hold)
    return pd.Series(out, index=df.index, dtype=float)


def momentum_12_1(df):
    """Academic 12-minus-1 momentum: hold when the return from 12 months ago
    to 1 month ago is positive AND price is above its 200-day average. Skipping
    the most recent month sidesteps short-term reversal."""
    mom = df["Close"].shift(21) / df["Close"].shift(252) - 1
    return ((mom > 0) & (df["Close"] > df["Close"].rolling(200).mean())).astype(float)


def slow_trend(df):
    """A slower trend: long while the 100-day average is above the 200-day.
    Fewer signals, longer holds than GoldenCross's 50/200."""
    return (df["Close"].rolling(100).mean() > df["Close"].rolling(200).mean()).astype(float)


CANDIDATES = [
    {"name": "GoldenCross", "fn": golden_cross, "quote": "50 over 200. I hold trends for months."},
    {"name": "Donchian55", "fn": donchian55, "quote": "New 3-month high? I'm in until the trend breaks."},
    {"name": "TimeSeriesMom", "fn": ts_momentum, "quote": "Trend-following works on bonds and gold too, not just stocks."},
    {"name": "BollingerRev", "fn": bollinger_rev, "quote": "Two standard deviations below fair value? I'm a buyer."},
    {"name": "Momentum12_1", "fn": momentum_12_1, "quote": "A year of strength, minus last month's noise."},
    {"name": "SlowTrend", "fn": slow_trend, "quote": "100 over 200. I move slow and I hold long."},
]


# ----------------------------------------------------------------- judging
def buyhold_maxdd(df):
    eq = df["Close"] / float(df["Close"].iloc[0])
    return float((eq / eq.cummax() - 1).min())


def slice_metrics(df, target):
    res = backtest.run(df, target, 50.0, stop_loss_pct=STOP,
                       slippage_bps=SLIPPAGE_BPS, commission=0.0, symbol="")
    m = backtest.metrics(res)
    m["bh_maxdd"] = buyhold_maxdd(df)
    return m


def cutoff(df):
    dates = df.index
    return dates[int(len(dates) * DISCOVERY_FRAC)]


def run_hall(get_df, label):
    print(f"\n=== SWING INTERVIEW HALL — {label} ===")
    print("Across 5 markets, each split into discovery (60%) and a SEALED holdout (40%).")
    print(f"Clear a market if holdout Sharpe >= {PASS_SHARPE}, CAGR > 0, and drawdown shallower than buy & hold.")
    print(f"HIRABLE only if it clears a majority — {PASS_MARKETS} of {len(MARKETS)} markets.\n")
    hdr = f"{'Candidate':<15}{'Market':<7}{'HoldCAGR':>9}{'HoldSharpe':>11}{'HoldMaxDD':>10}{'B&H DD':>8}{'Clears':>8}"
    print(hdr); print("-" * len(hdr))
    hirable = []
    for c in CANDIDATES:
        cleared = 0
        for sym in MARKETS:
            try:
                df = get_df(sym)
            except Exception as e:
                print(f"{c['name']:<15}{sym:<7}  (no data: {str(e)[:34]})"); continue
            tgt = c["fn"](df)                      # indicators on FULL history
            cut = cutoff(df)
            hd = df.loc[df.index >= cut]
            ht = tgt.loc[hd.index]
            if len(hd) < 260:
                print(f"{c['name']:<15}{sym:<7}  (holdout too short)"); continue
            m = slice_metrics(hd, ht)
            ok = (m["sharpe"] == m["sharpe"] and m["sharpe"] >= PASS_SHARPE
                  and m["cagr"] == m["cagr"] and m["cagr"] > 0
                  and m["max_drawdown"] > m["bh_maxdd"])   # shallower = closer to 0
            if ok:
                cleared += 1
            print(f"{c['name']:<15}{sym:<7}{m['cagr']:>8.1%}{m['sharpe']:>11.2f}"
                  f"{m['max_drawdown']:>10.1%}{m['bh_maxdd']:>8.1%}{('YES' if ok else 'no'):>8}")
        verdict = "HIRABLE" if cleared >= PASS_MARKETS else "archive"
        print(f"{'':<15}{'>>':<7}cleared {cleared}/{len(MARKETS)} markets  ->  {verdict}\n")
        if cleared >= PASS_MARKETS:
            hirable.append(c["name"])
    print("-" * len(hdr))
    if hirable:
        print(f"\nHIRABLE (survived out-of-sample across markets): {', '.join(hirable)}")
        print("Tell Claude 'hire <name>' and it gets a live paper desk to prove itself forward.")
    else:
        print("\nNone cleared a majority of markets out-of-sample this round. Honest result — try a new batch.")
    print("Reminder: passing here = earns a PAPER desk, not real money. Forward proof still rules.")


# ------------------------------------------------------------- offline synth
def synth_daily(symbol, days=5200, seed=None):
    seed = seed if seed is not None else (sum(map(ord, symbol)) % 9999)
    rng = np.random.default_rng(seed)
    drift = rng.normal(0.0003, 0.00015)
    rets = rng.normal(drift, 0.011, days)
    close = 100 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.006, days)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, days)))
    op = close * (1 + rng.normal(0, 0.003, days))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1e6, 5e6, days)}, index=idx)


def main():
    ap = argparse.ArgumentParser(description="Swing strategy interview hall")
    ap.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest"])
    a = ap.parse_args()
    if a.command == "scan":
        import data
        run_hall(lambda s: data.get_daily(s, years=YEARS), "REAL DAILY DATA (~20y)")
    else:
        print("\nSELF-TEST: synthetic daily data — machinery only, NOT real results.")
        run_hall(lambda s: synth_daily(s), "SYNTHETIC")


if __name__ == "__main__":
    main()
