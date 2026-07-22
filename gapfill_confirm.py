"""
GAP-FILL CONFIRMATION — the pre-registered, no-tuning, out-of-sample verdict.

Gap-fill (GapGuard / GapSnap) has flickered near the pass line three times.
This is its ONE clean confirmation. The rule below was locked BEFORE any result
exists. Nothing here is tuned; the strategy and its parameters are copied
verbatim from the v3 interview.

  STRATEGY : GapGuard, exact v3 parameters (imported, not re-tuned)
  NAMES    : 6 gappy tickers it has NEVER been tested on
             MARA, RIOT, AFRM, UPST, SOFI, DKNG
  PER NAME : must clear BOTH  discovery PF >= 1.30  AND  holdout PF >= 1.20
             AND holdout trades >= 20
  VERDICT  : CONFIRMED only if >= 4 of the 6 names clear BOTH gates.
             Fewer than 4 -> gap-fill is real but cost-sized, and the intraday
             division closes for good. No goalpost-moving. No "one more test."

Data is split/dividend adjusted so a stock split can't masquerade as a gap.

  py gapfill_confirm.py            real minute data via your Alpaca keys
  py gapfill_confirm.py selftest   machinery check on synthetic bars (offline)
"""

import argparse
import datetime
import os
import time

import pandas as pd

from config import DAY_CAPITAL
from day_mode import run_intraday, synthetic_minutes
from day_interviews import gapguard, pf, cutoff_date
from paper_trader import _keys_from_file

FRESH = ["MARA", "RIOT", "AFRM", "UPST", "SOFI", "DKNG"]
# EXACT v3 GapGuard parameters — copied, not tuned.
GAP_PARAMS = {"min_gap": 0.01, "max_gap": 0.05, "fill_frac": 0.5,
              "max_stop_pct": 0.015, "risk_pct": 0.01, "breakeven_at_R": 1.0}
PASS_DISC, PASS_HOLD, MIN_HOLD = 1.30, 1.20, 20
CONFIRM_THRESHOLD = 4          # of 6 names must clear BOTH gates

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")


def fetch(sym, days=300):
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"{sym}_confirm{days}_{time.strftime('%Y%m%d')}.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
        return df
    key = os.getenv("ALPACA_API_KEY"); sec = os.getenv("ALPACA_SECRET_KEY")
    if not key or not sec:
        key, sec = _keys_from_file()
    if not key or not sec:
        raise SystemExit("\nNeeds Alpaca keys (same keys.txt the bots use).\n")
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed, Adjustment
    from datetime import datetime as dt, timedelta, timezone
    client = StockHistoricalDataClient(key, sec)
    end = dt.now(timezone.utc) - timedelta(minutes=16)
    start = end - timedelta(days=days)
    print(f"  downloading {sym} (split-adjusted, first time is slow)...")
    req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute,
                           start=start, end=end, feed=DataFeed.IEX, adjustment=Adjustment.ALL)
    bars = client.get_stock_bars(req).df
    if bars is None or len(bars) == 0:
        raise RuntimeError(f"no data for {sym}")
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.droplevel(0)
    bars = bars.tz_convert("America/New_York")[["open", "high", "low", "close", "volume"]]
    bars.to_csv(cache)
    return bars


def run(get_df, label):
    print(f"\n=== GAP-FILL CONFIRMATION — {label} ===")
    print("Pre-registered. No tuning. Names never tested before.")
    print(f"Each name must clear BOTH: discovery PF>={PASS_DISC} AND holdout PF>={PASS_HOLD} AND holdout>={MIN_HOLD} trades.")
    print(f"CONFIRMED only if >= {CONFIRM_THRESHOLD} of {len(FRESH)} names pass both gates.\n")
    header = f"{'Symbol':<8}{'DiscPF':>8}{'DiscN':>7}{'HoldPF':>8}{'HoldN':>7}{'Both gates':>14}"
    print(header); print("-" * len(header))
    passed = 0
    for sym in FRESH:
        try:
            df = get_df(sym)
        except Exception as e:
            print(f"{sym:<8}  (no data: {str(e)[:40]})")
            continue
        cut = cutoff_date(df)
        trades, _ = run_intraday(df, DAY_CAPITAL, GAP_PARAMS, gapguard, None)
        disc = [t for t in trades if datetime.date.fromisoformat(t["day"]) < cut]
        hold = [t for t in trades if datetime.date.fromisoformat(t["day"]) >= cut]
        pfd, pfh = pf(disc), pf(hold)
        ok = (pfd == pfd and pfd >= PASS_DISC) and (pfh == pfh and pfh >= PASS_HOLD) and len(hold) >= MIN_HOLD
        if ok:
            passed += 1
        fmt = lambda v: (f"{v:6.2f}" if v == v and v != float("inf") else ("  inf" if v == float("inf") else "   nan"))
        print(f"{sym:<8}{fmt(pfd):>8}{len(disc):>7}{fmt(pfh):>8}{len(hold):>7}{('YES' if ok else 'no'):>14}")
    print("-" * len(header))
    print(f"\n{passed} of {len(FRESH)} names cleared BOTH gates (need >= {CONFIRM_THRESHOLD}).")
    if passed >= CONFIRM_THRESHOLD:
        print("\nVERDICT: CONFIRMED. Gap-fill survived clean, no-tuning, out-of-sample testing.")
        print("It has earned a live paper runner. Tell Claude 'wire up GapGuard' and it joins")
        print("the paper account to start collecting forward proof like the swing crew.")
    else:
        print("\nVERDICT: NOT CONFIRMED. Gap-fill is a real market effect, but it does not clear")
        print("the bar on fresh names — it is arbitraged down to the cost of trading it. Per the")
        print("pre-registered rule, the intraday division closes for good. ~20 honest interviews,")
        print("0 hires, $0 real risked. That is a finding most traders pay years to learn.")


def main():
    ap = argparse.ArgumentParser(description="Pre-registered gap-fill confirmation")
    ap.add_argument("command", nargs="?", default="scan", choices=["scan", "selftest"])
    a = ap.parse_args()
    if a.command == "scan":
        try:
            run(lambda s: fetch(s), "REAL MINUTE DATA (split-adjusted, IEX)")
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py gapfill_confirm.py selftest` runs offline.)")
    else:
        print("\nSELF-TEST: synthetic bars — machinery only, NOT real results.")
        run(lambda s: synthetic_minutes(days=45, seed=sum(map(ord, s))), "SYNTHETIC")


if __name__ == "__main__":
    main()
