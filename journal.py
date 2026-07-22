"""
Trade journal (SQLite).

Your memory of every trade each bot makes and every backtest you run — the
thing human traders are told to keep and rarely do. Bots have no excuse.

  journal.db   created next to this file
  export_csv() dumps trades.csv and runs.csv for Excel
"""

import os
import sqlite3
import time

import pandas as pd

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "journal.db")

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS runs (
        ts TEXT, bot TEXT, symbol TEXT, final REAL, total_return REAL,
        cagr REAL, max_drawdown REAL, sharpe REAL, trades INTEGER, win_rate REAL
    )""",
    """CREATE TABLE IF NOT EXISTS trades (
        ts TEXT, bot TEXT, symbol TEXT, entry_date TEXT, entry_price REAL,
        exit_date TEXT, exit_price REAL, shares REAL, pnl REAL, reason TEXT
    )""",
]


def _conn():
    con = sqlite3.connect(DB)
    for stmt in _SCHEMA:
        con.execute(stmt)
    return con


def log_backtest(bot: str, symbol: str, m: dict, trades: list) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    con = _conn()
    con.execute(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
        (ts, bot, symbol, m["final"], m["total_return"], m["cagr"],
         m["max_drawdown"], m["sharpe"], m["trades"], m["win_rate"]),
    )
    con.executemany(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(ts, bot, symbol, t.entry_date, t.entry_price, t.exit_date,
          t.exit_price, t.shares, t.pnl, t.reason) for t in trades],
    )
    con.commit()
    con.close()


def export_csv(out_dir: str = ".") -> None:
    con = _conn()
    for table in ("runs", "trades"):
        df = pd.read_sql(f"SELECT * FROM {table}", con)
        path = os.path.join(out_dir, f"{table}.csv")
        df.to_csv(path, index=False)
        print(f"  wrote {path} ({len(df)} rows)")
    con.close()
