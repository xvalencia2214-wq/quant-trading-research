"""
DAY INTERVIEWS v3 — new candidate classes, judged with a LOCKED HOLDOUT.

Why this file exists: interviewing many bots invites a trap. Test enough
candidates and one will look brilliant on the data by pure chance. The defense
is a train/test split:

  * DISCOVERY = the first 60% of history. A candidate may look good here by luck.
  * HOLDOUT   = the final 40%, sealed. Luck does not survive unseen data.

A candidate is only worth paper trading if it clears the bar on BOTH:
      discovery PF >= 1.30   AND   holdout PF >= 1.20   AND   holdout trades >= 20
Anything else is archived, no matter how pretty one half looks.

Three genuinely new classes (not reruns of the seven archived long-only ORB/VWAP bots):
  PowerHour  — last-hour momentum. If the day is green and above VWAP at 3:00pm ET,
               ride the close. Documented "power hour" effect. Flat by 15:55.
  VolBreak   — breakout, but ONLY on days the opening range is already wide
               (volatility present). Directly attacks our finding that costs beat
               movement on quiet days — so only fish when fish are biting.
  GapGuard   — selective gap-fill. Only real gap-downs (1-5%) that held their first
               15 minutes; target a PARTIAL fill. Few trades = little toll paid.

Universe: higher-volatility names where intraday ranges can clear costs.
This is a HYPOTHESIS TEST. Most trading ideas fail; expect archives. The value
is the honest verdict, not hope.

  py day_interviews.py            real minute data via your Alpaca keys
  py day_interviews.py selftest   machinery check on synthetic bars (offline)
"""

import argparse
import datetime

import numpy as np
import pandas as pd

from config import DAY_CAPITAL
from day_mode import (SLIPPAGE_BPS, get_minute_bars, synthetic_minutes,
                      _size, _exit_walk, _trade, run_intraday)

UNIVERSE = ["AMD", "NVDA", "COIN", "PLTR"]
DISCOVERY_FRAC = 0.60
PASS_DISC, PASS_HOLD, MIN_HOLD_TRADES = 1.30, 1.20, 20


# ---------------------------------------------------------------- strategies
def powerhour(session, equity, p, prior_close):
    slip = SLIPPAGE_BPS / 10000.0
    s = session.between_time("09:30", "15:55")
    if len(s) < 60:
        return None
    tp = (s["high"] + s["low"] + s["close"]) / 3.0
    vwap = (tp * s["volume"]).cumsum() / s["volume"].cumsum().replace(0, np.nan)
    day_open = float(s["open"].iloc[0])
    after = s.between_time("15:00", "15:55")
    if len(after) < 4:
        return None
    first_ts = after.index[0]
    vw = float(vwap.loc[first_ts]) if np.isfinite(vwap.loc[first_ts]) else day_open
    first = after.iloc[0]
    if not (float(first["close"]) > vw and float(first["close"]) > day_open):
        return None
    rows = list(after.itertuples())
    if len(rows) < 2:
        return None
    entry = rows[1].open * (1 + slip)
    stop = entry * (1 - float(p.get("max_stop_pct", 0.01)))
    shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
    if shares <= 0:
        return None
    xp, reason = _exit_walk(rows, 2, entry, stop, None, p.get("breakeven_at_R"))
    return _trade(entry, xp, shares, "ph_" + reason)


def volbreak(session, equity, p, prior_close):
    slip = SLIPPAGE_BPS / 10000.0
    rng_min = int(p.get("range_minutes", 30))
    end = (pd.Timestamp("09:30") + pd.Timedelta(minutes=rng_min)).time()
    orb = session.between_time("09:30", end)
    after = session.between_time(end, "15:55")
    if len(orb) < 5 or len(after) < 10:
        return None
    hi, lo = float(orb["high"].max()), float(orb["low"].min())
    op = float(orb["open"].iloc[0])
    if op <= 0 or (hi - lo) / op < float(p.get("min_range", 0.012)):
        return None                                   # only volatile mornings
    trigger = hi * (1 + float(p.get("buffer_pct", 0.0005)))
    rows = list(after.itertuples())
    for i, bar in enumerate(rows):
        if bar.close > trigger and i + 1 < len(rows):
            entry = rows[i + 1].open * (1 + slip)
            stop = max(lo, entry * (1 - float(p.get("max_stop_pct", 0.02))))
            shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
            if shares <= 0:
                return None
            target = entry + float(p.get("reward_R", 1.5)) * (entry - stop)
            xp, reason = _exit_walk(rows, i + 1, entry, stop, target, p.get("breakeven_at_R"))
            return _trade(entry, xp, shares, "vb_" + reason)
    return None


def gapguard(session, equity, p, prior_close):
    if prior_close is None or prior_close <= 0:
        return None
    slip = SLIPPAGE_BPS / 10000.0
    op = float(session["open"].iloc[0])
    gap = op / prior_close - 1.0
    if gap > -float(p.get("min_gap", 0.01)) or gap < -float(p.get("max_gap", 0.05)):
        return None                                   # need a real, non-catastrophic gap DOWN
    first15 = session.between_time("09:30", "09:45")
    after = session.between_time("09:45", "15:55")
    if len(first15) < 5 or len(after) < 10:
        return None
    lo15 = float(first15["low"].min())
    rows = list(after.itertuples())
    entry = rows[0].open * (1 + slip)
    if entry <= lo15:
        return None                                   # already broke down — skip
    stop = min(entry * (1 - 0.002), max(lo15 * (1 - 0.001), entry * (1 - float(p.get("max_stop_pct", 0.015)))))
    shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
    if shares <= 0:
        return None
    target = entry + float(p.get("fill_frac", 0.5)) * (prior_close - entry)
    if target <= entry:
        return None
    xp, reason = _exit_walk(rows, 1, entry, stop, target, p.get("breakeven_at_R"))
    return _trade(entry, xp, shares, "gg_" + reason)


CANDIDATES = [
    {"name": "PowerHour", "fn": powerhour,
     "params": {"max_stop_pct": 0.012, "risk_pct": 0.01, "breakeven_at_R": 1.0}},
    {"name": "VolBreak", "fn": volbreak,
     "params": {"range_minutes": 30, "min_range": 0.012, "reward_R": 1.5,
                "buffer_pct": 0.0005, "max_stop_pct": 0.02, "risk_pct": 0.01, "breakeven_at_R": 1.0}},
    {"name": "GapGuard", "fn": gapguard,
     "params": {"min_gap": 0.01, "max_gap": 0.05, "fill_frac": 0.5,
                "max_stop_pct": 0.015, "risk_pct": 0.01, "breakeven_at_R": 1.0}},
]


# ---------------------------------------------------------------- judging
def pf(trades):
    w = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    l = -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
    if l <= 0:
        return float("inf") if w > 0 else float("nan")
    return w / l


def cutoff_date(df):
    dates = sorted(set(df.index.date))
    return dates[int(len(dates) * DISCOVERY_FRAC)] if len(dates) > 3 else (dates[-1] if dates else None)


def run_interviews(get_df, label):
    print(f"\n=== DAY INTERVIEWS v3 — {label} ===")
    print("Two scores per candidate. DISCOVERY (first 60%) can lie; HOLDOUT (sealed 40%) can't.")
    print(f"Bar to earn paper trading:  discovery PF >= {PASS_DISC}  AND  holdout PF >= {PASS_HOLD}  AND  holdout trades >= {MIN_HOLD_TRADES}\n")
    header = (f"{'Bot':<11}{'Symbol':<7}{'DiscPF':>8}{'DiscN':>7}{'HoldPF':>8}{'HoldN':>7}{'Verdict':>16}")
    print(header); print("-" * len(header))
    passes = 0
    for c in CANDIDATES:
        for sym in UNIVERSE:
            try:
                df = get_df(sym)
            except Exception as e:
                print(f"{c['name']:<11}{sym:<7}  (no data: {str(e)[:40]})"); continue
            cut = cutoff_date(df)
            trades, _ = run_intraday(df, DAY_CAPITAL, c["params"], c["fn"], None)
            disc = [t for t in trades if datetime.date.fromisoformat(t["day"]) < cut]
            hold = [t for t in trades if datetime.date.fromisoformat(t["day"]) >= cut]
            pfd, pfh = pf(disc), pf(hold)
            if len(hold) < MIN_HOLD_TRADES:
                verdict = "too few trades"
            elif pfd >= PASS_DISC and pfh >= PASS_HOLD:
                verdict = "PASS -> paper"; passes += 1
            else:
                verdict = "archive"
            fmt = lambda v: (f"{v:6.2f}" if v == v and v != float("inf") else ("  inf" if v == float("inf") else "   nan"))
            print(f"{c['name']:<11}{sym:<7}{fmt(pfd):>8}{len(disc):>7}{fmt(pfh):>8}{len(hold):>7}{verdict:>16}")
    print("-" * len(header))
    print(f"\n{len(CANDIDATES)} classes x {len(UNIVERSE)} names = {len(CANDIDATES)*len(UNIVERSE)} interviews.")
    print("With this many tests, ~1 will look good on DISCOVERY by chance alone —")
    print("which is exactly why only the HOLDOUT column can earn a job.")
    if passes == 0:
        print("\nResult: no candidate cleared both gates. The honest, expected outcome — archived.")
    else:
        print(f"\nResult: {passes} candidate(s) cleared BOTH gates. Worth a live paper runner — tell Claude to wire it up.")


def main():
    ap = argparse.ArgumentParser(description="Day interviews v3 with locked holdout")
    ap.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest"])
    a = ap.parse_args()
    if a.command == "scan":
        try:
            run_interviews(lambda s: get_minute_bars(s), "REAL MINUTE DATA (IEX)")
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py day_interviews.py selftest` runs offline.)")
    else:
        print("\nSELF-TEST: synthetic minute bars. Machinery check only — NOT real results.")
        run_interviews(lambda s: synthetic_minutes(days=45, seed=sum(map(ord, s))), "SYNTHETIC")


if __name__ == "__main__":
    main()
