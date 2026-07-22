"""
Risk rules shared by the backtester and the paper trader.

This file is the "adult in the room": no matter what a strategy wants,
these rules decide how big a position may be and when it must be cut.
"""


def shares_for(cash: float, price: float, max_position_pct: float) -> float:
    """How many (fractional) shares a bot may buy with its cash."""
    if price <= 0:
        return 0.0
    budget = cash * max_position_pct
    return budget / price


def stop_price(entry_price: float, stop_loss_pct: float) -> float:
    """The price at which a position must be sold, no questions asked."""
    return entry_price * (1.0 - stop_loss_pct)


def hit_daily_loss_limit(start_equity: float, current_equity: float, max_daily_loss_pct: float) -> bool:
    """True when a bot has lost enough today that it should stop trading."""
    return current_equity <= start_equity * (1.0 - max_daily_loss_pct)
