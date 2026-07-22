"""
THE PROOF LEDGER — collects the forward evidence no backtest can fake.

A backtest is a claim. THIS is proof: dated snapshots of the live paper
account, written as they happen, compared against the same money just
sitting in SPY. Nobody — including Claude, including you — can argue with
this file. It only grows forward.

  py proof.py            take today's snapshot (needs Alpaca keys, runs in seconds)
  py proof.py report     the verdict so far, and progress toward the gates

THE GATES (pre-registered Jul 16, 2026 — they do not move):
  GATE 1 · 30 trading days   agency followed every rule, zero manual overrides,
                             and its P&L is explainable by its strategies.
                             Proves: the machine works live.
  GATE 2 · 90 trading days   positive P&L after costs AND ahead of or near SPY
                             on the same dollars. Proves: an edge, out of sample.
  GATE 3 · only after Gate 2 AND income is stable: smallest real money ($50-100
                             of genuinely spare cash), 90 more days live.
  GATE 4 · scale stepwise, doubling only after each proven interval.
"""

import csv
import os
import sys
import time

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof_log.csv")
DEPLOYED = 250.0   # combined bankroll: $150 daily crew + $50 Scout + $50 TripleMA (GLD)


def snapshot() -> None:
    from paper_trader import get_client
    client = get_client()
    equity = float(client.get_account().equity)

    spy = None
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest
        import os as _os
        key = _os.getenv("ALPACA_API_KEY"); sec = _os.getenv("ALPACA_SECRET_KEY")
        if not key or not sec:
            from paper_trader import _keys_from_file
            key, sec = _keys_from_file()
        data_client = StockHistoricalDataClient(key, sec)
        trade = data_client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols="SPY"))
        spy = float(trade["SPY"].price)
    except Exception:
        pass  # benchmark is nice-to-have; the equity record is the proof

    today = time.strftime("%Y-%m-%d")
    rows = _read()
    if rows and rows[-1]["date"] == today:
        print(f"Already recorded today ({today}). Equity ${equity:,.2f}. The ledger stays honest: one row per day.")
        return
    new_file = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["date", "equity", "spy"])
        w.writerow([today, f"{equity:.2f}", f"{spy:.2f}" if spy else ""])
    print(f"Recorded: {today}  equity ${equity:,.2f}" + (f"  SPY {spy:.2f}" if spy else ""))
    print(f"Proof rows so far: {len(rows) + 1}. Run `py proof.py report` for the verdict.")


def _read():
    if not os.path.exists(LOG):
        return []
    with open(LOG) as fh:
        return list(csv.DictReader(fh))


def report() -> None:
    rows = _read()
    if len(rows) < 1:
        print("\nNo proof collected yet. Run `py proof.py` once the paper account is live.")
        print("Proof only accumulates forward — that is exactly what makes it proof.\n")
        return
    e0 = float(rows[0]["equity"]); e1 = float(rows[-1]["equity"])
    pnl = e1 - e0
    bots_value = DEPLOYED + pnl
    line = "=" * 62
    print(f"\n{line}\nTHE PROOF LEDGER — {rows[0]['date']} → {rows[-1]['date']}  ({len(rows)} trading days recorded)\n{line}")
    print(f"{'Bots P&L (real forward, paper $)':<42}{pnl:>+10.2f}")
    print(f"{'Bots — value of the $200 deployed':<42}{bots_value:>10.2f}")
    spy0 = rows[0].get("spy"); spy1 = rows[-1].get("spy")
    if spy0 and spy1 and float(spy0) > 0:
        bench = DEPLOYED * float(spy1) / float(spy0)
        print(f"{'SPY — same $200, just held':<42}{bench:>10.2f}")
        lead = bots_value - bench
        print(f"{'Agency vs SPY':<42}{lead:>+10.2f}  {'AHEAD' if lead >= 0 else 'BEHIND'}")
    g1, g2 = 30, 90
    print(f"\nGATE 1 progress: {min(len(rows), g1)}/{g1} trading days")
    print(f"GATE 2 progress: {min(len(rows), g2)}/{g2} trading days")
    print("Gates do not move. Verdicts belong to this file, not to feelings.")
    print("Recent rows:")
    for r in rows[-5:]:
        print(f"  {r['date']}  equity {float(r['equity']):>12,.2f}" + (f"  SPY {r['spy']}" if r.get("spy") else ""))
    print(line + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        snapshot()
