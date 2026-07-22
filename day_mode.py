"""
DAY MODE — the day-trading division's interview room.  (v2: the hiring slate)

Every candidate obeys the house rules:
  * Long only, one trade per symbol per day, risk-based sizing (`risk_pct` of bankroll).
  * NO OVERNIGHT RISK: everything is force-sold by 15:55 ET, every day.
  * Signals act on the NEXT minute bar; every fill pays slippage; if a bar touches
    both stop and target, the STOP is assumed to hit first (conservative).
  * A daily regime gate (yesterday's close above its 200-day average) must agree.
  * The standard is pre-registered: PF < 1 over the long window -> archived.
    PF 1.3+ over many days -> earns a live intraday paper runner.

The candidates (see config.DAY_BOTS):
  fadebreak   FadeBreak  — sellers break the opening-range low, FAIL, and price
              reclaims the range. Buys the reclaim. This is the mirror image of
              the failed breakouts that killed RangeRider — long-only so a $50
              fractional account can actually trade it (true shorting needs
              whole shares + margin; this tests the same thesis without either).
  vwap_dipper VWAPDipper — price stretched well below VWAP (the day's volume-
              weighted average, the intraday "fair value magnet") gets bought,
              sold on the snap back to VWAP.
  gapsnap     GapSnap    — the market opens meaningfully BELOW yesterday's close
              (a gap down) and the bot buys the open, betting the gap "fills"
              back toward yesterday's close. Few, selective trades = less paid
              to the slippage tollbooth.
  orb         (archived RangeRider's engine — kept for the record)

Usage:
  py day_mode.py backtest    Real minute data via your Alpaca keys (~config.DAY_HISTORY_DAYS days)
  py day_mode.py selftest    Machinery check on synthetic minute bars (offline)
"""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config
from paper_trader import _keys_from_file

SLIPPAGE_BPS = 3.0
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")


# ---------------------------------------------------------------- data layer
def get_minute_bars(symbol: str, days: int | None = None) -> pd.DataFrame:
    """Minute bars from Alpaca's free IEX feed, NY-time index, cached daily."""
    days = days or getattr(config, "DAY_HISTORY_DAYS", 45)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{symbol}_min{days}_{time.strftime('%Y%m%d')}.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
        return df

    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        key, secret = _keys_from_file()
    if not key or not secret:
        raise SystemExit("\nDay mode needs your Alpaca keys (same keys.txt the paper trader uses).\n")
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from alpaca.data.enums import DataFeed
    except ImportError:
        raise SystemExit("\nRun first:  pip install alpaca-py\n")

    print(f"  downloading ~{days} days of minute data for {symbol} (cached after the first time)...")
    client = StockHistoricalDataClient(key, secret)
    end = datetime.now(timezone.utc) - timedelta(minutes=16)
    start = end - timedelta(days=days)
    req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Minute,
                           start=start, end=end, feed=DataFeed.IEX)
    bars = client.get_stock_bars(req).df
    if bars is None or len(bars) == 0:
        raise RuntimeError(f"No minute data returned for {symbol}.")
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.droplevel(0)
    bars = bars.tz_convert("America/New_York")
    bars = bars[["open", "high", "low", "close", "volume"]]
    bars.to_csv(cache)
    return bars


def regime_ok_by_day(symbol: str):
    """date -> was yesterday's daily close above its 200-day average?
    None means daily data unavailable (then all days are allowed)."""
    try:
        import data as swing_data
        d = swing_data.get_daily(symbol, years=2)
        ok = (d["Close"] > d["Close"].rolling(200).mean()).shift(1).fillna(False)
        return {ts.date(): bool(v) for ts, v in ok.items()}
    except Exception as e:
        print(f"  (regime data unavailable for {symbol} — trading all days: {e})")
        return None


def synthetic_minutes(days: int = 15, seed: int = 3) -> pd.DataFrame:
    """Fake minute bars for offline machinery checks. NOT real market data."""
    rng = np.random.default_rng(seed)
    frames, base = [], 100.0
    day0 = pd.Timestamp("2026-06-01 09:30", tz="America/New_York")
    for d in range(days):
        idx = pd.date_range(day0 + pd.Timedelta(days=d), periods=390, freq="1min")
        rets = rng.normal(0, 0.0006, 390)
        close = base * np.exp(np.cumsum(rets))
        open_ = np.concatenate(([base], close[:-1]))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0004, 390)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0004, 390)))
        vol = rng.integers(1_000, 9_000, 390)
        frames.append(pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx))
        base = float(close[-1]) * (1 + rng.normal(0, 0.004))
    return pd.concat(frames)


# ------------------------------------------------------------ shared engine
def _size(equity: float, entry: float, stop: float, risk_pct: float) -> float:
    per_share_risk = entry - stop
    if per_share_risk <= 0 or entry <= 0:
        return 0.0
    shares = (equity * risk_pct) / per_share_risk
    return min(shares, (equity * 0.95) / entry)


def _exit_walk(rows, start_i, entry, stop, target, breakeven_at_R=None,
               dynamic_target=None, target_reason="target"):
    """Walk bars until an exit. Returns (exit_price, reason). Conservative:
    stop is checked (with the OLD stop) before anything else each bar;
    breakeven only arms for FUTURE bars after a bar is survived."""
    slip = SLIPPAGE_BPS / 10000.0
    risk = entry - stop
    be_done = False
    for j in range(start_i, len(rows)):
        bar = rows[j]
        if bar.low <= stop:
            reason = "breakeven" if (be_done and stop >= entry) else "stop"
            return min(bar.open, stop) * (1 - slip), reason
        tgt = dynamic_target(j, bar) if dynamic_target else target
        if tgt is not None and bar.high >= tgt:
            return tgt * (1 - slip), target_reason
        if j == len(rows) - 1:
            return bar.close * (1 - slip), "close_flat"
        if (not be_done and breakeven_at_R is not None
                and bar.high >= entry + float(breakeven_at_R) * risk):
            stop = max(stop, entry)
            be_done = True
    return rows[-1].close * (1 - slip), "close_flat"


def _trade(entry, exit_price, shares, reason):
    return {"entry": round(entry, 4), "exit": round(exit_price, 4),
            "shares": round(shares, 4), "pnl": round(shares * (exit_price - entry), 4),
            "reason": reason}


# ----------------------------------------------------------- the candidates
def day_orb(session, equity, p, prior_close):
    """RangeRider's engine (ARCHIVED) — opening-range breakout. Kept for the record."""
    slip = SLIPPAGE_BPS / 10000.0
    range_end = (pd.Timestamp("09:30") + pd.Timedelta(minutes=int(p.get("range_minutes", 30)))).time()
    orb = session.between_time("09:30", range_end)
    after = session.between_time(range_end, "15:55")
    if len(orb) < 5 or len(after) < 10:
        return None
    trigger = float(orb["high"].max()) * (1 + float(p.get("buffer_pct", 0.0)))
    rng_lo = float(orb["low"].min())
    rows = list(after.itertuples())
    for i, bar in enumerate(rows):
        if bar.close > trigger and i + 1 < len(rows):
            entry = rows[i + 1].open * (1 + slip)
            stop = max(rng_lo, entry * (1 - float(p.get("max_stop_pct", 0.015))))
            shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
            if shares <= 0:
                return None
            target = entry + float(p.get("reward_R", 2.0)) * (entry - stop)
            exit_price, reason = _exit_walk(rows, i + 1, entry, stop, target,
                                            p.get("breakeven_at_R"))
            return _trade(entry, exit_price, shares, reason)
    return None


def day_fadebreak(session, equity, p, prior_close):
    """FadeBreak — buys FAILED breakdowns. Sellers push price below the opening
    range low; if they can't hold it and price reclaims the range, buy the
    reclaim with a stop under the day's low. Trades against the exact fake-out
    pattern that killed RangeRider."""
    slip = SLIPPAGE_BPS / 10000.0
    range_end = (pd.Timestamp("09:30") + pd.Timedelta(minutes=int(p.get("range_minutes", 30)))).time()
    orb = session.between_time("09:30", range_end)
    after = session.between_time(range_end, "15:55")
    if len(orb) < 5 or len(after) < 10:
        return None
    rng_lo = float(orb["low"].min())
    break_level = rng_lo * (1 - float(p.get("buffer_pct", 0.0005)))
    rows = list(after.itertuples())
    broke_down, day_low = False, rng_lo
    for i, bar in enumerate(rows):
        day_low = min(day_low, float(bar.low))
        if not broke_down:
            if bar.close < break_level:
                broke_down = True
            continue
        if bar.close > rng_lo and i + 1 < len(rows):   # the reclaim
            entry = rows[i + 1].open * (1 + slip)
            stop = max(day_low, entry * (1 - float(p.get("max_stop_pct", 0.015))))
            shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
            if shares <= 0:
                return None
            target = entry + float(p.get("reward_R", 2.0)) * (entry - stop)
            exit_price, reason = _exit_walk(rows, i + 1, entry, stop, target,
                                            p.get("breakeven_at_R"))
            return _trade(entry, exit_price, shares, reason)
    return None


def day_vwap_dipper(session, equity, p, prior_close):
    """VWAPDipper — buys a stretched dip below VWAP (the day's volume-weighted
    average price, the intraday 'fair value' magnet) and sells the snap back
    to VWAP. Mean reversion: profits from panic, not momentum."""
    slip = SLIPPAGE_BPS / 10000.0
    s = session.copy()
    tp = (s["high"] + s["low"] + s["close"]) / 3.0
    s["vwap"] = (tp * s["volume"]).cumsum() / s["volume"].cumsum().replace(0, np.nan)
    after = s.between_time("09:45", "15:55")           # let VWAP stabilize first
    if len(after) < 10:
        return None
    rows = list(after.itertuples())
    dip = float(p.get("dip_pct", 0.002))
    for i, bar in enumerate(rows):
        if not np.isfinite(bar.vwap):
            continue
        if bar.close <= bar.vwap * (1 - dip) and i + 1 < len(rows):
            entry = rows[i + 1].open * (1 + slip)
            stop = entry * (1 - float(p.get("max_stop_pct", 0.01)))
            shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
            if shares <= 0:
                return None
            exit_price, reason = _exit_walk(
                rows, i + 1, entry, stop, None, p.get("breakeven_at_R"),
                dynamic_target=lambda j, b: b.vwap if np.isfinite(b.vwap) else None,
                target_reason="vwap_touch")
            return _trade(entry, exit_price, shares, reason)
    return None


def day_gapsnap(session, equity, p, prior_close):
    """GapSnap — the market opens meaningfully BELOW yesterday's close (gap
    down). Buys after a 5-minute confirmation window, betting the gap 'fills'
    back toward yesterday's close. Selective: most days it does nothing."""
    if prior_close is None or len(session) < 100:
        return None
    slip = SLIPPAGE_BPS / 10000.0
    open_px = float(session["open"].iloc[0])
    gap = open_px / prior_close - 1.0
    if gap > -float(p.get("min_gap_pct", 0.003)):      # need a real gap DOWN
        return None
    rows = list(session.between_time("09:35", "15:55").itertuples())
    if len(rows) < 10:
        return None
    entry = rows[0].open * (1 + slip)
    if prior_close <= entry:                           # gap already filled
        return None
    stop = entry * (1 - float(p.get("max_stop_pct", 0.01)))
    shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
    if shares <= 0:
        return None
    exit_price, reason = _exit_walk(rows, 1, entry, stop, prior_close,
                                    p.get("breakeven_at_R"), target_reason="gap_fill")
    return _trade(entry, exit_price, shares, reason)


def day_driftride(session, equity, p, prior_close):
    """DriftRider — the purest harvest of a pond's current: buy shortly after
    the open, hold with a stop, sell at the close. No pattern, no timing —
    it earns exactly the intraday drift the scanner measured, minus costs."""
    slip = SLIPPAGE_BPS / 10000.0
    rows = list(session.between_time("09:35", "15:55").itertuples())
    if len(rows) < 10:
        return None
    entry = rows[0].open * (1 + slip)
    stop = entry * (1 - float(p.get("max_stop_pct", 0.02)))
    shares = _size(equity, entry, stop, float(p.get("risk_pct", 0.01)))
    if shares <= 0:
        return None
    exit_price, reason = _exit_walk(rows, 1, entry, stop, None, p.get("breakeven_at_R"))
    return _trade(entry, exit_price, shares, reason)


DAY_STRATEGIES = {
    "orb": day_orb,                    # RangeRider's engine
    "fadebreak": day_fadebreak,
    "vwap_dipper": day_vwap_dipper,
    "gapsnap": day_gapsnap,
    "driftride": day_driftride,
}


# ------------------------------------------------------------- the day loop
def run_intraday(df, capital, params, day_fn, regime_map=None):
    equity, trades, daily_equity, skipped = float(capital), [], [], 0
    prior_close = None
    for day, day_df in df.groupby(df.index.date):
        session = day_df.between_time("09:30", "16:00")
        ctx_prior_close = prior_close
        if len(session):
            prior_close = float(session["close"].iloc[-1])
        if regime_map is not None and not regime_map.get(day, False):
            skipped += 1
            daily_equity.append((day, equity))
            continue
        if len(session) < 100:
            daily_equity.append((day, equity))
            continue
        t = day_fn(session, equity, params, ctx_prior_close)
        if t is not None:
            equity += t["pnl"]
            t["day"] = str(day)
            trades.append(t)
        daily_equity.append((day, equity))

    eq = pd.Series([e for _, e in daily_equity], dtype=float)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in losses)
    metrics = {
        "final": equity, "pnl": equity - capital, "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else float("nan"),
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else float("inf") if gross_win > 0 else float("nan"),
        "best_day": max((t["pnl"] for t in trades), default=0.0),
        "worst_day": min((t["pnl"] for t in trades), default=0.0),
        "max_dd": float((eq / eq.cummax() - 1.0).min()) if len(eq) else float("nan"),
        "days": len(daily_equity), "skipped_regime": skipped,
    }
    return trades, metrics


# ---------------------------------------------------------------- reporting
def run_division(get_df, label: str, use_regime: bool = True) -> None:
    print(f"\n=== DAY MODE INTERVIEWS — {label} ===")
    print("House rules: long only, flat by 15:55 ET, one trade/symbol/day, regime gate,")
    print("risk-based sizing, slippage on every fill. Standard: PF < 1 -> archived.\n")
    header = (f"{'Bot':<12}{'Symbol':<8}{'Final $':>9}{'P&L $':>8}{'Trades':>8}{'Win %':>7}"
              f"{'PF':>6}{'Best':>8}{'Worst':>8}{'MaxDD':>8}")
    print(header)
    print("-" * len(header))
    total_pnl, m = 0.0, None
    for bot in config.DAY_BOTS:
        day_fn = DAY_STRATEGIES[bot["strategy"]]
        per_symbol = config.DAY_CAPITAL / len(bot["symbols"])
        for symbol in bot["symbols"]:
            df = get_df(symbol)
            bot_regime = use_regime and bot.get("use_regime", True)
            regime_map = regime_ok_by_day(symbol) if bot_regime else None
            trades, m = run_intraday(df, per_symbol, bot.get("params", {}), day_fn, regime_map)
            total_pnl += m["pnl"]
            wr = m["win_rate"] * 100 if m["win_rate"] == m["win_rate"] else 0
            pf = m["profit_factor"]
            pf_s = f"{pf:5.2f}" if pf == pf and pf != float("inf") else "  inf"
            print(f"{bot['name']:<12}{symbol:<8}{m['final']:>9.2f}{m['pnl']:>+8.2f}{m['trades']:>8d}"
                  f"{wr:>6.0f}%{pf_s:>6}{m['best_day']:>+8.2f}{m['worst_day']:>+8.2f}{m['max_dd']:>8.1%}")
    print("-" * len(header))
    if m is not None:
        print(f"Slate P&L: ${total_pnl:+.2f} over ~{m['days']} trading days, ${config.DAY_CAPITAL:.2f} per bot.")
    print("\nPF = dollars won per dollar lost. Below 1.0 = bleeding. 1.3+ over many")
    print("days and many trades = the candidate earns a live intraday paper runner.")
    print("Small trade counts (GapSnap especially) mean wide error bars — judge gently.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day-trading division interviews")
    parser.add_argument("command", nargs="?", default="backtest", choices=["backtest", "selftest"])
    args = parser.parse_args()
    if args.command == "backtest":
        try:
            run_division(lambda s: get_minute_bars(s),
                         f"REAL MINUTE DATA (IEX, ~{getattr(config, 'DAY_HISTORY_DAYS', 45)} days)",
                         use_regime=True)
        except RuntimeError as e:
            raise SystemExit(f"\n{e}\n(Tip: `py day_mode.py selftest` runs offline.)")
    else:
        print("\nSELF-TEST: synthetic minute bars. Machinery check only — NOT real results.")
        run_division(lambda s: synthetic_minutes(seed=sum(map(ord, s))), "SYNTHETIC", use_regime=False)


if __name__ == "__main__":
    main()
