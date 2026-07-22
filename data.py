"""
Market data layer.

Tries, in order:
  1. yfinance  (free daily data from Yahoo)   -> pip install yfinance
  2. Stooq     (free CSV endpoint, no key needed)
  3. Any CSV already saved in data_cache/

Downloads are cached (one file per symbol per day) so repeat runs are instant
and you are not hammering free data providers.
"""

import glob
import io
import os
import time

import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def get_daily(symbol: str, years: int = 5) -> pd.DataFrame:
    """Return a daily OHLCV DataFrame for `symbol`, newest data included."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{symbol}_{years}y_{time.strftime('%Y%m%d')}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    df = _from_yfinance(symbol, years)
    if df is None:
        df = _from_stooq(symbol, years)
    if df is None:
        df = _from_any_cache(symbol)
    if df is None or df.empty:
        raise RuntimeError(
            f"Could not download data for {symbol}. "
            "Check your internet connection and run: pip install yfinance"
        )

    df = df[COLUMNS].dropna()
    df.to_csv(cache)
    return df


def _from_yfinance(symbol, years):
    try:
        import yfinance as yf

        df = yf.download(
            symbol, period=f"{years}y", interval="1d",
            auto_adjust=True, progress=False,
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception:
        return None


def _from_stooq(symbol, years):
    try:
        import requests

        url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
        r = requests.get(url, timeout=15)
        if r.status_code != 200 or "Date" not in r.text[:100]:
            return None
        df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date")
        df = df.sort_index()
        cutoff = pd.Timestamp.today() - pd.DateOffset(years=years)
        return df[df.index >= cutoff]
    except Exception:
        return None


def _from_any_cache(symbol):
    """Fall back to the newest cached file for this symbol, even if stale."""
    files = sorted(glob.glob(os.path.join(CACHE_DIR, f"{symbol}_*.csv")))
    if not files:
        return None
    print(f"  (warning: using stale cached data for {symbol})")
    return pd.read_csv(files[-1], index_col=0, parse_dates=True)
