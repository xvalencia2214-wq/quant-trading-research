"""
THE SHIELD — a defensive hedge bot, judged as a hedge, not a return-chaser.

Every other bot in the office is, underneath, the same bet: US stocks go up.
They win together and they will LOSE together in a real bear market. This bot's
job is the opposite — to be strong exactly when they are weak, so the whole
office survives the year it would otherwise not.

Rule (a classic defensive rotation, parameters chosen a priori — no tuning):
  * Rebalance monthly (last trading day).
  * If SPY is above its 200-day average  -> hold SPY (join the good times).
  * If SPY is below it (danger)           -> rotate to whichever of TLT (bonds)
        or GLD (gold) has the stronger last-3-month return, but only if that
        return is positive; otherwise sit in CASH.
So it is in stocks during bull markets and in bonds/gold/cash during downturns.

It is judged the way a hedge must be judged (bar locked BEFORE results). On the
sealed HOLDOUT it is HIRED only if ALL hold:
  * CAGR > 0                              (it doesn't cost you money to hold it)
  * max drawdown shallower than -18%      (it actually protects)
  * drawdown >= 8 points shallower than just holding SPY over the same window
  * correlation to SPY (monthly) < 0.60   (it's genuinely independent, not a clone)
Miss any one -> archived. A hedge that isn't calm, protective, and independent
is not a hedge.

  py hedge_bot.py            real daily data (free; needs internet)
  py hedge_bot.py selftest   machinery check on synthetic data (offline)
"""

import argparse
import math

import numpy as np
import pandas as pd

from config import SLIPPAGE_BPS

RISK_ON = "SPY"
DEFENSE = ["TLT", "GLD"]
SMA_LEN, MOM_LEN = 200, 63
DISCOVERY_FRAC = 0.60
# pre-registered holdout bar
PASS_MAXDD, PASS_GAP_VS_SPY, PASS_CORR = -0.18, 0.08, 0.60


def _load_real():
    import data
    closes = {}
    for sym in [RISK_ON] + DEFENSE:
        closes[sym] = data.get_daily(sym, years=20)["Close"]
    df = pd.DataFrame(closes).dropna()
    if len(df) < 1000:
        raise RuntimeError("not enough overlapping history for SPY/TLT/GLD")
    return df


def _synth():
    rng = np.random.default_rng(5)
    n = 5000
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    # a 'stock' with two crashes, a steady 'bond', a choppy 'gold'
    r = rng.normal(0.0004, 0.011, n)
    r[1500:1600] -= 0.006
    r[3200:3320] -= 0.005
    spy = 100 * np.exp(np.cumsum(r))
    tlt = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, n)))
    gld = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n)))
    return pd.DataFrame({"SPY": spy, "TLT": tlt, "GLD": gld}, index=idx)


def backtest(df, capital=50.0):
    slip = SLIPPAGE_BPS / 10000.0
    rets = df.pct_change()
    sma = df[RISK_ON].rolling(SMA_LEN).mean()
    period = df.index.to_period("M")
    month_end = [g.index[-1] for _, g in df.groupby(period)]

    decisions = {}
    for d in month_end:
        i = df.index.get_loc(d)
        if pd.isna(sma.loc[d]) or i < MOM_LEN:
            decisions[d] = "CASH"; continue
        if df[RISK_ON].loc[d] > sma.loc[d]:
            decisions[d] = RISK_ON
        else:
            best, bestr = "CASH", 0.0
            for a in DEFENSE:
                r = df[a].iloc[i] / df[a].iloc[i - MOM_LEN] - 1
                if r > bestr:
                    best, bestr = a, r
            decisions[d] = best

    dser = pd.Series(decisions).sort_index()
    hold = dser.reindex(df.index, method="ffill").shift(1)   # act the day AFTER the decision

    port = pd.Series(0.0, index=df.index)
    for a in [RISK_ON] + DEFENSE:
        port[hold == a] = rets[a][hold == a]
    port = port.fillna(0.0)
    # slippage whenever the held asset changes
    switch = hold != hold.shift(1)
    port[switch] -= slip

    return hold, port


def metrics(port, spy_rets, capital=50.0):
    eq = capital * (1 + port).cumprod()
    days = max((eq.index[-1] - eq.index[0]).days, 1)
    yrs = days / 365.25
    cagr = (eq.iloc[-1] / capital) ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else float("nan")
    sharpe = float(port.mean() / port.std() * math.sqrt(252)) if port.std() > 0 else float("nan")
    maxdd = float((eq / eq.cummax() - 1).min())
    spy_eq = capital * (1 + spy_rets).cumprod()
    spy_dd = float((spy_eq / spy_eq.cummax() - 1).min())
    spy_cagr = (spy_eq.iloc[-1] / capital) ** (1 / yrs) - 1
    pm = port.index.to_period("M")
    m_port = (1 + port).groupby(pm).prod() - 1
    m_spy = (1 + spy_rets).groupby(spy_rets.index.to_period("M")).prod() - 1
    corr = float(m_port.corr(m_spy))
    return {"cagr": cagr, "sharpe": sharpe, "maxdd": maxdd, "spy_dd": spy_dd,
            "spy_cagr": spy_cagr, "corr": corr}


def run(get_df, label):
    print(f"\n=== THE SHIELD (defensive hedge) — {label} ===")
    print("Judged as a hedge: calm, protective, and independent of stocks.\n")
    df = get_df()
    hold, port = backtest(df)
    rets = df.pct_change()
    cut = df.index[int(len(df) * DISCOVERY_FRAC)]

    for name, mask in [("DISCOVERY (first 60%)", df.index < cut), ("HOLDOUT (sealed 40%)", df.index >= cut)]:
        m = metrics(port[mask].iloc[1:], rets[RISK_ON][mask].iloc[1:])
        print(f"{name}")
        print(f"   hedge CAGR {m['cagr']:>6.1%}   Sharpe {m['sharpe']:>4.2f}   maxDD {m['maxdd']:>6.1%}"
              f"   (SPY same window: CAGR {m['spy_cagr']:>5.1%}, maxDD {m['spy_dd']:>6.1%})")
        print(f"   correlation to SPY (monthly): {m['corr']:>5.2f}")
        if "HOLDOUT" in name:
            hold_m = m
    print()
    # time spent defensive (in the holdout) — shows it actually shields
    h = hold[df.index >= cut]
    defensive = float((h.isin(DEFENSE + ["CASH"])).mean())
    print(f"In the holdout it stood defensively (bonds/gold/cash) {defensive:.0%} of the time.")

    ok_cagr = hold_m["cagr"] == hold_m["cagr"] and hold_m["cagr"] > 0
    ok_dd = hold_m["maxdd"] > PASS_MAXDD
    ok_gap = hold_m["maxdd"] - hold_m["spy_dd"] >= PASS_GAP_VS_SPY
    ok_corr = hold_m["corr"] == hold_m["corr"] and hold_m["corr"] < PASS_CORR
    print("\nHedge report card (holdout):")
    print(f"   makes money on its own (CAGR>0) .......... {'PASS' if ok_cagr else 'fail'}")
    print(f"   calm (maxDD shallower than -18%) ......... {'PASS' if ok_dd else 'fail'}")
    print(f"   protective (>= 8pts shallower than SPY) .. {'PASS' if ok_gap else 'fail'}")
    print(f"   independent (corr to SPY < 0.60) ......... {'PASS' if ok_corr else 'fail'}")
    if ok_cagr and ok_dd and ok_gap and ok_corr:
        print("\nVERDICT: HIRED. This is a real shield — it earns a desk and guards the office.")
        print("Tell Claude 'wire up the Shield' and it joins the paper account as the 6th bot.")
    else:
        print("\nVERDICT: archived. It isn't calm/protective/independent enough to earn the shield's job.")
        print("No bar-lowering. A hedge that only half-protects is worse than none — it just costs return.")


def main():
    ap = argparse.ArgumentParser(description="The Shield — defensive hedge bot")
    ap.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest"])
    a = ap.parse_args()
    if a.command == "scan":
        try:
            run(_load_real, "REAL DAILY DATA (~20y, SPY/TLT/GLD)")
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py hedge_bot.py selftest` runs offline.)")
    else:
        print("\nSELF-TEST: synthetic data — machinery only, NOT real results.")
        run(_synth, "SYNTHETIC")


if __name__ == "__main__":
    main()
