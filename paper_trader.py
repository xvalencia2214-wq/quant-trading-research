"""
Paper trading runner — trades FAKE money against REAL live prices on Alpaca.

This is the proving ground. Every bot must earn its way out of paper trading
before a single real dollar is at risk. This file is hard-wired to paper=True;
going live would be a deliberate, manual change you should not make until you
have months of profitable paper results.

Setup (one time):
  1. Create a free account at https://alpaca.markets
  2. In the dashboard, open your PAPER account and generate API keys
  3. Set environment variables before running:
       Windows (PowerShell):  $env:ALPACA_API_KEY="..." ; $env:ALPACA_SECRET_KEY="..."
       Mac/Linux:             export ALPACA_API_KEY=... ALPACA_SECRET_KEY=...
  4. Run once per day after the close, or schedule it:
       py main.py paper
"""

import os

import config
import data
import strategies


def _keys_from_file():
    """Optional: read PAPER keys from keys.txt next to this file.
    Line 1 = API key, line 2 = secret. Paper keys only — never real-money keys."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.txt")
    if os.path.isdir(path):
        raise SystemExit(
            "\nkeys.txt here is a FOLDER, but it needs to be a text file.\n"
            "Delete the folder, then open Notepad: line 1 = your API key,\n"
            "line 2 = your secret, and save it into this folder as keys.txt.\n"
        )
    if not os.path.isfile(path):
        return None, None
    try:
        with open(path) as fh:
            lines = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    except OSError as e:
        raise SystemExit(
            f"\nWindows would not let me read keys.txt ({e}).\n"
            "Close it in any other program. If OneDrive shows a cloud icon on it,\n"
            "right-click it > 'Always keep on this device', then run this again.\n"
        )
    if any(ln.startswith("PASTE-YOUR") for ln in lines):
        raise SystemExit(
            "\nkeys.txt still contains the placeholder text. Open keys.txt in\n"
            "Notepad, replace the two placeholder lines with your real Alpaca\n"
            "PAPER keys, save (Ctrl+S), then double-click run_paper.bat again.\n"
        )
    if len(lines) >= 2:
        return lines[0], lines[1]
    raise SystemExit(
        "\nkeys.txt needs two lines: line 1 = API Key ID, line 2 = Secret Key.\n"
        "Open it in Notepad, fix it, save, and run again.\n"
    )


def get_client():
    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        key, secret = _keys_from_file()
    if not key or not secret:
        raise SystemExit(
            "\nMissing Alpaca keys. Sign up free at https://alpaca.markets, generate\n"
            "PAPER account API keys, then EITHER create a file called keys.txt in\n"
            "this folder (line 1 = API key, line 2 = secret key), OR set the\n"
            "environment variables ALPACA_API_KEY and ALPACA_SECRET_KEY.\n"
        )
    try:
        from alpaca.trading.client import TradingClient
    except ImportError:
        raise SystemExit("\nRun first:  pip install alpaca-py\n")
    return TradingClient(key, secret, paper=True)  # PAPER ONLY. Do not change casually.


def current_position_value(client, symbol: str) -> float:
    try:
        pos = client.get_open_position(symbol)
        return float(pos.market_value)
    except Exception:
        return 0.0


def run_once() -> None:
    """One daily pass: recompute each bot's signal and rebalance with
    fractional-share market orders sized to the bot's bankroll."""
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    client = get_client()
    acct = client.get_account()
    print(f"Paper account equity: ${float(acct.equity):,.2f}")
    print("NOTE: market orders only fill while the market is open (9:30-16:00 ET, Mon-Fri).\n")

    for bot in config.BOTS:
        strat = strategies.STRATEGIES[bot["strategy"]]
        per_symbol = config.STARTING_CAPITAL / len(bot["symbols"])
        for symbol in bot["symbols"]:
            df = data.get_daily(symbol)
            want = float(strat(df, **bot.get("params", {})).iloc[-1])
            held = current_position_value(client, symbol)

            if want > 0 and held < 1.0:
                notional = round(per_symbol * config.MAX_POSITION_PCT, 2)
                client.submit_order(MarketOrderRequest(
                    symbol=symbol, notional=notional,
                    side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                ))
                print(f"[{bot['name']}] BUY  ~${notional:.2f} of {symbol}")
            elif want == 0 and held >= 1.0:
                client.close_position(symbol)
                print(f"[{bot['name']}] SELL all {symbol} (~${held:.2f})")
            else:
                state = "holding" if held >= 1.0 else "in cash"
                print(f"[{bot['name']}] {symbol}: no change ({state})")

    print("\nDone. Check positions at https://app.alpaca.markets (paper account).")
