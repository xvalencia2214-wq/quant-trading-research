"""
POND SCANNER — before hiring another day trader, check whether the pond has fish.

For each symbol this measures, with no strategy and no cherry-picking:
  * AvgDay  — the average open(9:35) -> close(15:55) return. This is the pond's
              natural CURRENT: what "buy the open, sell the close" earns per day.
              Long-only day bots need current (or must be smarter than it).
  * Win%    — how often that simple day was positive.
  * Regime  — the same average, counting only days the 200-day trend agreed
              (yesterday's close above its 200-day average).
  * Range   — average (high-low)/open per day: the FISH SIZE. Big ranges give
              nimble strategies room even when net current is zero.
  * Toll    — the round-trip slippage cost. A day bot pays this EVERY day it
              trades. Single stocks really cost more than this estimate
              (wider spreads), so judge them extra harshly.

Reading the water: if AvgDay and Regime are both smaller than the Toll, no
long-only day bot gets paid there systematically — the current can't cover the
boat fuel. If a pond shows real current or huge range, THAT's where the next
candidate should interview. This is a map, not a promise: even a live pond
still requires a strategy that passes the pre-registered exam (PF >= 1.3).

Usage:
  py day_scan.py scan        Real minute data via your Alpaca keys (slow first run)
  py day_scan.py selftest    Machinery check on synthetic bars (offline)
"""

import argparse

import numpy as np
import pandas as pd

from day_mode import SLIPPAGE_BPS, get_minute_bars, regime_ok_by_day, synthetic_minutes

# The ponds: calm indexes, a small-cap index, and the wild single names.
SCAN_SYMBOLS = ["SPY", "QQQ", "IWM", "NVDA", "TSLA", "AMD", "COIN", "PLTR"]
SCAN_DAYS = 120


def audit(df: pd.DataFrame, regime_map=None) -> pd.DataFrame:
    rows = []
    for day, day_df in df.groupby(df.index.date):
        session = day_df.between_time("09:35", "15:55")
        if len(session) < 100:
            continue
        o = float(session["open"].iloc[0])
        c = float(session["close"].iloc[-1])
        hi = float(session["high"].max())
        lo = float(session["low"].min())
        if o <= 0:
            continue
        rows.append({
            "ret": c / o - 1.0,
            "rng": (hi - lo) / o,
            "regime_ok": True if regime_map is None else bool(regime_map.get(day, False)),
        })
    return pd.DataFrame(rows)


def run_scan(symbols, get_df, use_regime: bool, label: str) -> None:
    toll = 2 * SLIPPAGE_BPS / 10000.0
    print(f"\n=== POND SCANNER — {label} ===")
    print(f"Round-trip cost toll ~{toll:.3%}/day (single names truly cost more).\n")
    header = (f"{'Symbol':<8}{'Days':>6}{'AvgDay':>9}{'Win %':>7}{'Regime':>9}"
              f"{'RegDays':>8}{'Range':>8}{'Verdict':>18}")
    print(header)
    print("-" * len(header))
    for sym in symbols:
        try:
            df = get_df(sym)
        except Exception as e:
            print(f"{sym:<8}  (no data: {str(e)[:60]})")
            continue
        regime_map = regime_ok_by_day(sym) if use_regime else None
        t = audit(df, regime_map)
        if t.empty:
            print(f"{sym:<8}  (no usable sessions)")
            continue
        avg = float(t["ret"].mean())
        win = float((t["ret"] > 0).mean())
        reg = t[t["regime_ok"]]
        reg_avg = float(reg["ret"].mean()) if len(reg) else float("nan")
        rng = float(t["rng"].mean())
        best = max(avg, reg_avg if reg_avg == reg_avg else avg)
        if best > 2 * toll:
            verdict = "FISH — interview"
        elif best > toll:
            verdict = "ripples — maybe"
        else:
            verdict = "barren"
        reg_s = f"{reg_avg:>8.3%}" if reg_avg == reg_avg else "     n/a"
        print(f"{sym:<8}{len(t):>6d}{avg:>9.3%}{win * 100:>6.0f}%{reg_s}"
              f"{len(reg):>8d}{rng:>8.2%}{verdict:>18}")
    print("-" * len(header))
    print("AvgDay/Regime = the pond's natural current for a long-only day bot.")
    print("Range = fish size (room for nimble strategies even without current).")
    print("A live pond is a place to INTERVIEW next — never a promise of profit.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pond scanner: intraday edge audit")
    parser.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest"])
    args = parser.parse_args()
    if args.command == "scan":
        print("Scanning 8 ponds — first run downloads a lot of minute data; give it a few minutes.")
        try:
            run_scan(SCAN_SYMBOLS, lambda s: get_minute_bars(s, days=SCAN_DAYS),
                     use_regime=True, label=f"REAL MINUTE DATA (~{SCAN_DAYS} days)")
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py day_scan.py selftest` runs offline.)")
    else:
        print("\nSELF-TEST: synthetic bars. Machinery check only — NOT real market readings.")
        run_scan(["SYNA", "SYNB", "SYNC"],
                 lambda s: synthetic_minutes(days=20, seed=sum(map(ord, s))),
                 use_regime=False, label="SYNTHETIC")


if __name__ == "__main__":
    main()
