"""
The strategy library — each bot's "brain".

A strategy is a function that takes a daily OHLCV DataFrame and returns a
target position Series: 1.0 means "be invested", 0.0 means "be in cash".
The backtester and paper trader both promise to only ACT on a signal the
NEXT day at the open, so strategies can safely use the full day's data.

Add your own strategy: write a function, register it in STRATEGIES at the
bottom, then reference it from a bot in config.py.
"""

import pandas as pd


def sma_momentum(df: pd.DataFrame, fast: int = 10, slow: int = 50, **_) -> pd.Series:
    """Trend following. Invested while the fast average is above the slow one.

    Classic, boring, and hard to beat: rides trends up, steps aside in downtrends.
    """
    fast_ma = df["Close"].rolling(fast).mean()
    slow_ma = df["Close"].rolling(slow).mean()
    return (fast_ma > slow_ma).astype(float)


def rsi(series: pd.Series, length: int = 2) -> pd.Series:
    """Relative Strength Index (Wilder smoothing). 0-100; low = oversold."""
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = up / down.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def rsi_reversion(
    df: pd.DataFrame, rsi_len: int = 2, buy_below: float = 10, sell_above: float = 70, **_
) -> pd.Series:
    """Mean reversion. Buys panic dips (very low RSI), sells the bounce."""
    r = rsi(df["Close"], rsi_len)
    holding, out = 0.0, []
    for value in r:
        if holding == 0.0 and value < buy_below:
            holding = 1.0
        elif holding == 1.0 and value > sell_above:
            holding = 0.0
        out.append(holding)
    return pd.Series(out, index=df.index, dtype=float)


def breakout(
    df: pd.DataFrame, lookback: int = 20, exit_lookback: int = 10, **_
) -> pd.Series:
    """Breakout (turtle-style). Buys a close above the prior `lookback`-day high,
    exits on a close below the prior `exit_lookback`-day low."""
    entry_level = df["High"].rolling(lookback).max().shift(1)
    exit_level = df["Low"].rolling(exit_lookback).min().shift(1)
    close = df["Close"]
    holding, out = 0.0, []
    for i in range(len(df)):
        if holding == 0.0 and pd.notna(entry_level.iloc[i]) and close.iloc[i] > entry_level.iloc[i]:
            holding = 1.0
        elif holding == 1.0 and pd.notna(exit_level.iloc[i]) and close.iloc[i] < exit_level.iloc[i]:
            holding = 0.0
        out.append(holding)
    return pd.Series(out, index=df.index, dtype=float)


def apply_regime_filter(df: pd.DataFrame, target: pd.Series, length: int = 200) -> pd.Series:
    """A permission slip from the big trend: positions are only allowed while
    the close is above its `length`-day average. This is the classic defense
    against whipsaw — bots stand aside in confirmed downtrends."""
    regime = (df["Close"] > df["Close"].rolling(length).mean()).astype(float)
    return (target * regime).fillna(0.0)


def triple_ma(df: pd.DataFrame, fast: int = 20, mid: int = 50, slow: int = 100, **_) -> pd.Series:
    """Trend alignment: long only when the 20-, 50- and 100-day averages stack
    up (fast > mid > slow). HIRED Jul 20, 2026 — first bot to clear the swing
    interview hall's sealed holdout across a majority of markets (SPY, QQQ, GLD).
    Its edge is a smoother ride: gives up a little upside to sidestep the worst
    of downturns (on SPY it roughly halved buy-and-hold's drawdown)."""
    m_fast = df["Close"].rolling(fast).mean()
    m_mid = df["Close"].rolling(mid).mean()
    m_slow = df["Close"].rolling(slow).mean()
    return ((m_fast > m_mid) & (m_mid > m_slow)).astype(float)


STRATEGIES = {
    "sma_momentum": sma_momentum,
    "rsi_reversion": rsi_reversion,
    "breakout": breakout,
    "triple_ma": triple_ma,
}
