"""
Trade Journal
=============
Persistent record of every trade, survives restarts.
Stores to CSV and provides rich querying and reporting.

Usage
-----
    from utils.journal import journal
    journal.record_open(symbol, side, price, qty, sl, tp, signal, confidence)
    journal.record_close(trade_id, exit_price, reason)
    journal.summary()
"""

from __future__ import annotations

import uuid
import csv
from pathlib import Path
from datetime import datetime, date
from typing import Optional

import pandas as pd

from config.settings import BASE_DIR
from utils.logger import get_logger

log = get_logger(__name__)

JOURNAL_PATH = BASE_DIR / "logs" / "trade_journal.csv"

COLUMNS = [
    "trade_id", "symbol", "side", "signal", "confidence",
    "entry_price", "qty", "stop_loss", "take_profit",
    "opened_at", "exit_price", "closed_at", "pnl",
    "exit_reason", "duration_minutes", "status",
]


class TradeJournal:
    """Append-only CSV trade journal with query helpers."""

    def __init__(self, path: Path = JOURNAL_PATH):
        self.path = path
        self._ensure_file()

    def _ensure_file(self):
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
            log.info("Trade journal created at %s", self.path)

    # ── Writing ───────────────────────────────────────────────────────────────

    def record_open(
        self,
        symbol:     str,
        side:       str,
        price:      float,
        qty:        float,
        stop_loss:  float,
        take_profit: float,
        signal:     str = "",
        confidence: float = 0.0,
    ) -> str:
        """Log a newly opened trade. Returns the trade_id."""
        trade_id = str(uuid.uuid4())[:8]
        row = {
            "trade_id":    trade_id,
            "symbol":      symbol,
            "side":        side,
            "signal":      signal,
            "confidence":  round(confidence, 4),
            "entry_price": round(price, 6),
            "qty":         round(qty, 8),
            "stop_loss":   round(stop_loss, 6),
            "take_profit": round(take_profit, 6),
            "opened_at":   datetime.now().isoformat(),
            "exit_price":  "",
            "closed_at":   "",
            "pnl":         "",
            "exit_reason": "",
            "duration_minutes": "",
            "status":      "open",
        }
        self._append(row)
        log.debug("Journal: trade %s OPENED %s @ %.4f", trade_id, symbol, price)
        return trade_id

    def record_close(
        self,
        trade_id:   str,
        exit_price: float,
        reason:     str = "signal",
    ):
        """Update an existing open trade row with exit data."""
        df = self.load()
        mask = df["trade_id"] == trade_id
        if not mask.any():
            log.warning("Journal: trade_id %s not found", trade_id)
            return

        row = df[mask].iloc[0]
        entry      = float(row["entry_price"])
        qty        = float(row["qty"])
        opened_at  = datetime.fromisoformat(str(row["opened_at"]))
        duration   = round((datetime.now() - opened_at).total_seconds() / 60, 1)

        if row["side"] == "long":
            pnl = (exit_price - entry) * qty
        else:
            pnl = (entry - exit_price) * qty

        idx = df.index[mask][0]
        df = df.astype(object)   # avoid pandas 2.x strict dtype enforcement
        df.at[idx, "exit_price"]       = round(exit_price, 6)
        df.at[idx, "closed_at"]        = datetime.now().isoformat()
        df.at[idx, "pnl"]              = round(pnl, 6)
        df.at[idx, "exit_reason"]      = reason
        df.at[idx, "duration_minutes"] = duration
        df.at[idx, "status"]           = "closed"

        df.to_csv(self.path, index=False)
        log.debug("Journal: trade %s CLOSED @ %.4f | PnL: %.4f", trade_id, exit_price, pnl)

    # ── Reading ───────────────────────────────────────────────────────────────

    def load(self) -> pd.DataFrame:
        """Load the full journal as a DataFrame."""
        try:
            df = pd.read_csv(self.path)
            return df
        except Exception:
            return pd.DataFrame(columns=COLUMNS)

    def open_trades(self) -> pd.DataFrame:
        return self.load().query("status == 'open'")

    def closed_trades(self) -> pd.DataFrame:
        df = self.load().query("status == 'closed'").copy()
        if not df.empty:
            df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
        return df

    def today_trades(self) -> pd.DataFrame:
        df = self.closed_trades()
        if df.empty:
            return df
        df["closed_at"] = pd.to_datetime(df["closed_at"])
        return df[df["closed_at"].dt.date == date.today()]

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        closed = self.closed_trades()
        if closed.empty:
            return {
                "total_trades": 0, "open_trades": len(self.open_trades()),
                "win_rate": 0, "total_pnl": 0,
                "avg_duration_min": 0, "best_trade": 0, "worst_trade": 0,
                "profit_factor": 0, "today_pnl": 0, "avg_pnl": 0,
            }

        pnl   = closed["pnl"].dropna().astype(float)
        wins  = pnl[pnl > 0]
        losses= pnl[pnl <= 0]

        return {
            "total_trades":      len(closed),
            "open_trades":       len(self.open_trades()),
            "win_rate":          round(len(wins) / max(len(pnl), 1) * 100, 1),
            "total_pnl":         round(float(pnl.sum()), 4),
            "avg_pnl":           round(float(pnl.mean()), 4),
            "best_trade":        round(float(pnl.max()), 4),
            "worst_trade":       round(float(pnl.min()), 4),
            "profit_factor":     round(abs(wins.sum() / losses.sum()), 3) if losses.sum() != 0 else 999,
            "avg_duration_min":  round(
                pd.to_numeric(closed["duration_minutes"], errors="coerce").mean(), 1
            ),
            "today_pnl":         round(float(self.today_trades()["pnl"].sum()), 4)
                                  if not self.today_trades().empty else 0.0,
        }

    def by_symbol(self) -> pd.DataFrame:
        """Aggregate performance broken down by trading pair."""
        closed = self.closed_trades()
        if closed.empty:
            return pd.DataFrame()
        return (
            closed.groupby("symbol")["pnl"]
            .agg(trades="count", total_pnl="sum", avg_pnl="mean", win_rate=lambda x: (x > 0).mean() * 100)
            .round(3)
            .reset_index()
            .sort_values("total_pnl", ascending=False)
        )

    def _append(self, row: dict):
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writerow(row)


# Singleton
journal = TradeJournal()
