"""
Central config for your bot agency.

Each bot is one "employee": a strategy + the symbols it watches + its bankroll.
Edit this file to hire/fire bots or change budgets. Nothing else needs changing.
"""

# --- Money -----------------------------------------------------------------
STARTING_CAPITAL = 50.0      # dollars given to EACH bot (split across its symbols)
COMMISSION_PER_TRADE = 0.0   # Alpaca stock trades are $0 commission
SLIPPAGE_BPS = 5.0           # assume 0.05% of the price is lost on every fill

# --- Risk rules every bot must obey -----------------------------------------
MAX_POSITION_PCT = 0.95      # a bot may put at most 95% of its cash into a position
STOP_LOSS_PCT = 0.05         # sell automatically if a position drops 5% below entry
MAX_DAILY_LOSS_PCT = 0.03    # the paper trader stands down for the day at -3%

# --- History & filters (v1.2) ------------------------------------------------
YEARS_OF_HISTORY = 20        # how far back the backtest looks (includes 2008!)
REGIME_FILTER = True         # bots may only buy while price > its 200-day average

# --- Day-trading division (day mode) ------------------------------------------
DAY_CAPITAL = 50.0           # dollars for each day-trading bot
DAY_HISTORY_DAYS = 300       # ~10 months of minute data for the backtest exam

# RangeRider (opening-range breakout, SPY/QQQ) — ARCHIVED Jul 16, 2026.
# Second interview verdict: PF 0.77 (SPY) / 0.91 (QQQ) across ~205 trading days
# and 246 trades = still bleeding after costs. The standard was pre-registered
# (PF < 1 on the long window -> archived), so it stands.

# The hiring slate of Jul 16, 2026 — ALL THREE ARCHIVED same day, per the
# pre-registered standard (PF < 1 over ~205 trading days -> archived):
#   FadeBreak   PF 0.46 (SPY) / 0.64 (QQQ) — fake-outs fake out both directions
#   VWAPDipper  PF 0.34 (SPY) / 0.49 (QQQ) — high win rate, tiny wins, big stops
#   GapSnap     PF 0.98 (SPY) / 0.63 (QQQ) — closest to breakeven; costs still won
# Division finding after 4 candidates / ~800 trades: simple long-only intraday
# patterns on SPY/QQQ have no exploitable edge after costs.

# Second slate (AMD/COIN, the ponds the scanner flagged) — ALL ARCHIVED
# Jul 16, 2026, per the pre-registered standard (PF < 1 over ~205 days):
#   DriftRider  AMD  PF 0.96 (205 trades) — the scan's +0.307%/day current was
#                    recency: one hot quarter diluted into 14 real months.
#   RangeRider2 AMD  PF 0.64 (118 trades) — breakouts fail even in moving water.
#   GapSnapII   AMD  PF 0.99 / COIN PF 0.90 — the gap-fill effect is real and
#                    exactly cost-sized. Three ponds, three near-misses at ~1.0.
#
# DIVISION CONCLUSION (7 candidates, ~1,300 trades, 2 ponds, ~$25 paper):
# simple long-only intraday patterns do not clear retail costs, anywhere we
# looked — including the best water we could find. The day division stands
# down. This roster reopens only for a fundamentally different class of edge,
# not an eighth pattern. The agency's profitable path is the swing roster.
DAY_BOTS = []

# --- The roster --------------------------------------------------------------
# strategy names must exist in strategies.STRATEGIES
BOTS = [
    {
        "name": "Momo",                      # trend follower: buys strength
        "strategy": "sma_momentum",
        "symbols": ["SPY", "QQQ"],
        "params": {"fast": 10, "slow": 50},
    },
    {
        "name": "DipBuyer",                  # mean reversion: buys sharp dips
        "strategy": "rsi_reversion",
        "symbols": ["AAPL", "MSFT"],
        "params": {"rsi_len": 2, "buy_below": 10, "sell_above": 70},
    },
    {
        "name": "Breaker",                   # breakout: buys new 20-day highs
        "strategy": "breakout",
        "symbols": ["NVDA"],
        "params": {"lookback": 20, "exit_lookback": 10},
    },
    {
        "name": "TripleMA",                  # HIRED Jul 20 2026 — passed the swing holdout (SPY/QQQ/GLD)
        "strategy": "triple_ma",             # posted to the gold desk (uncontested, its strongest market)
        "symbols": ["GLD"],
        "params": {},
    },
]
