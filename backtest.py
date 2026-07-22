"""
Backtesting engine.

Honesty rules baked in (these are what separate a real backtest from a fantasy):
  * A signal computed at today's close is only acted on at TOMORROW's open
    (no look-ahead bias).
  * Every fill pays slippage; commissions are configurable.
  * Stop-losses are checked against each day's Low and are gap-aware: if the
    market opens below your stop, you get the (worse) opening price.

Even a clean backtest is only a rough guide — markets change, and a strategy
tuned until the backtest looks great is usually just memorizing the past
(overfitting). Judge strategies on out-of-sample and paper results.
"""

import math
from dataclasses import dataclass, field

import pandas as pd

from risk import shares_for, stop_price


@dataclass
class Trade:
    symbol: str
    entry_date: str
    entry_price: float
    shares: float
    exit_date: str = ""
    exit_price: float = 0.0
    pnl: float = 0.0
    reason: str = ""


@dataclass
class Result:
    symbol: str
    start_capital: float
    equity: pd.Series
    trades: list = field(default_factory=list)

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1])


def run(
    df: pd.DataFrame,
    target: pd.Series,
    capital: float,
    stop_loss_pct: float = 0.05,
    slippage_bps: float = 5.0,
    commission: float = 0.0,
    max_position_pct: float = 0.95,
    symbol: str = "",
) -> Result:
    """Simulate trading one symbol with `capital` dollars following `target`."""
    slip = slippage_bps / 10000.0
    cash, shares, stop = float(capital), 0.0, None
    open_trade = None
    trades, equity_values = [], []
    idx = df.index

    for i in range(len(df)):
        o = float(df["Open"].iloc[i])
        low = float(df["Low"].iloc[i])
        close = float(df["Close"].iloc[i])
        want = float(target.iloc[i - 1]) if i > 0 else 0.0  # yesterday's signal

        # 1) planned exit at the open
        if shares > 0 and want == 0.0:
            fill = o * (1 - slip)
            cash += shares * fill - commission
            open_trade.exit_date = str(idx[i].date())
            open_trade.exit_price = fill
            open_trade.pnl = shares * (fill - open_trade.entry_price)
            open_trade.reason = "signal"
            trades.append(open_trade)
            open_trade, shares, stop = None, 0.0, None

        # 2) planned entry at the open
        elif shares == 0.0 and want > 0.0 and cash > 1.0:
            fill = o * (1 + slip)
            qty = shares_for(cash - commission, fill, max_position_pct)
            if qty > 0:
                cash -= qty * fill + commission
                shares = qty
                stop = stop_price(fill, stop_loss_pct)
                open_trade = Trade(
                    symbol=symbol, entry_date=str(idx[i].date()),
                    entry_price=fill, shares=qty,
                )

        # 3) stop-loss check against the day's low (gap-aware)
        if shares > 0 and stop is not None and low <= stop:
            fill = min(o, stop) * (1 - slip)
            cash += shares * fill - commission
            open_trade.exit_date = str(idx[i].date())
            open_trade.exit_price = fill
            open_trade.pnl = shares * (fill - open_trade.entry_price)
            open_trade.reason = "stop_loss"
            trades.append(open_trade)
            open_trade, shares, stop = None, 0.0, None

        equity_values.append(cash + shares * close)

    equity = pd.Series(equity_values, index=idx, dtype=float)
    return Result(symbol=symbol, start_capital=capital, equity=equity, trades=trades)


def metrics(res: Result) -> dict:
    """Honest scorecard for one backtest."""
    eq, cap = res.equity, res.start_capital
    total_return = res.final_equity / cap - 1.0

    days = max((eq.index[-1] - eq.index[0]).days, 1)
    years = days / 365.25
    cagr = (res.final_equity / cap) ** (1 / years) - 1 if res.final_equity > 0 and years > 0.1 else float("nan")

    running_max = eq.cummax()
    max_drawdown = float((eq / running_max - 1.0).min())

    rets = eq.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * math.sqrt(252)) if len(rets) > 1 and float(rets.std()) > 0 else float("nan")

    wins = [t for t in res.trades if t.pnl > 0]
    win_rate = len(wins) / len(res.trades) if res.trades else float("nan")

    return {
        "final": res.final_equity,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "trades": len(res.trades),
        "win_rate": win_rate,
    }