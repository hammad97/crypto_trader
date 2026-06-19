"""
Execution Engine
================
Handles order placement with built-in risk management.

Supports:
  - Paper trading (simulated, no real money)
  - Live trading via ccxt
  - Stop-loss and take-profit tracking
  - Position sizing based on account balance
"""

from __future__ import annotations

import uuid
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

try:
    import ccxt as _ccxt
    _CCXT_AVAILABLE = True
except ImportError:
    _ccxt = None
    _CCXT_AVAILABLE = False

from config import settings
from data.fetcher import _make_exchange, fetch_ticker
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Position:
    id: str
    symbol: str
    side: str              # 'long' or 'short'
    entry_price: float
    qty: float
    stop_loss: float
    take_profit: float
    opened_at: datetime = field(default_factory=datetime.now)
    closed_at: Optional[datetime] = None
    close_price: Optional[float] = None
    pnl: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.closed_at is None

    def check_exit(self, current_price: float) -> Optional[str]:
        """Return 'stop_loss', 'take_profit', or None."""
        if self.side == "long":
            if current_price <= self.stop_loss:
                return "stop_loss"
            if current_price >= self.take_profit:
                return "take_profit"
        elif self.side == "short":
            if current_price >= self.stop_loss:
                return "stop_loss"
            if current_price <= self.take_profit:
                return "take_profit"
        return None

    def close(self, price: float, reason: str = "signal"):
        self.close_price = price
        self.closed_at   = datetime.now()
        if self.side == "long":
            self.pnl = (price - self.entry_price) * self.qty
        else:
            self.pnl = (self.entry_price - price) * self.qty
        log.info("Position closed [%s] @ %.4f | PnL: %.4f USDT | Reason: %s",
                 self.id[:8], price, self.pnl, reason)


class PaperTrader:
    """
    Simulated trading engine.
    No real orders placed — safe for strategy testing.
    """

    def __init__(self, starting_balance: float = 1000.0):
        self.balance:   float              = starting_balance
        self.positions: list[Position]     = []
        self.history:   list[Position]     = []
        self.trade_log: list[dict]         = []

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.is_open]

    @property
    def total_pnl(self) -> float:
        return sum(p.pnl or 0 for p in self.history)

    def open_long(self, symbol: str, price: float) -> Optional[Position]:
        if len(self.open_positions) >= settings.MAX_OPEN_TRADES:
            log.warning("Max open trades (%d) reached — skipping", settings.MAX_OPEN_TRADES)
            return None

        size = min(settings.MAX_POSITION_SIZE, self.balance * 0.95)
        if size <= 0:
            log.warning("Insufficient balance (%.2f USDT)", self.balance)
            return None

        qty         = size / price
        stop_loss   = price * (1 - settings.STOP_LOSS_PCT)
        take_profit = price * (1 + settings.TAKE_PROFIT_PCT)

        pos = Position(
            id=str(uuid.uuid4()),
            symbol=symbol, side="long",
            entry_price=price, qty=qty,
            stop_loss=stop_loss, take_profit=take_profit,
        )
        self.balance  -= size
        self.positions.append(pos)
        log.info("[PAPER] LONG opened @ %.4f | SL: %.4f | TP: %.4f | Qty: %.6f",
                 price, stop_loss, take_profit, qty)
        self._log_trade("OPEN_LONG", price, qty, symbol)
        return pos

    def close_position(self, pos: Position, price: float, reason: str = "signal"):
        if not pos.is_open:
            return
        pos.close(price, reason)
        proceeds       = pos.qty * price
        self.balance  += proceeds
        self.history.append(pos)
        self.positions.remove(pos)
        self._log_trade("CLOSE", price, pos.qty, pos.symbol, pnl=pos.pnl)

    def check_exits(self, current_price: float):
        """Called on every tick — closes positions that hit SL or TP."""
        for pos in list(self.open_positions):
            reason = pos.check_exit(current_price)
            if reason:
                self.close_position(pos, current_price, reason)

    def _log_trade(self, action, price, qty, symbol, pnl=None):
        self.trade_log.append({
            "time": datetime.now().isoformat(),
            "action": action, "symbol": symbol,
            "price": price, "qty": qty, "pnl": pnl,
            "balance": self.balance,
        })

    def summary(self) -> dict:
        wins   = [p for p in self.history if (p.pnl or 0) > 0]
        losses = [p for p in self.history if (p.pnl or 0) <= 0]
        return {
            "balance":       round(self.balance, 2),
            "total_pnl":     round(self.total_pnl, 2),
            "total_trades":  len(self.history),
            "win_rate":      round(len(wins) / max(len(self.history), 1) * 100, 1),
            "avg_win":       round(sum(p.pnl for p in wins)   / max(len(wins), 1), 2),
            "avg_loss":      round(sum(p.pnl for p in losses) / max(len(losses), 1), 2),
            "open_positions": len(self.open_positions),
        }


class LiveTrader:
    """
    Live execution engine via ccxt.
    USE WITH CAUTION — this places real orders!
    Ensure PAPER_TRADING=false and correct API keys in .env
    """

    def __init__(self, exchange_id: str = settings.DEFAULT_EXCHANGE):
        if not _CCXT_AVAILABLE:
            raise ImportError("ccxt is required for live trading: pip install ccxt")
        self.exchange = _make_exchange(exchange_id)
        log.warning("LiveTrader initialised on %s. Real orders will be placed!", exchange_id)

    def open_long(self, symbol: str, usdt_amount: float) -> dict:
        ticker   = self.exchange.fetch_ticker(symbol)
        price    = ticker["last"]
        qty      = usdt_amount / price
        qty      = self.exchange.amount_to_precision(symbol, qty)

        log.info("[LIVE] Placing market BUY %s qty=%s @ ~%.4f", symbol, qty, price)
        order = self.exchange.create_market_buy_order(symbol, qty)
        log.info("Order placed: %s", order.get("id"))
        return order

    def close_position(self, symbol: str, qty: float) -> dict:
        qty   = self.exchange.amount_to_precision(symbol, qty)
        log.info("[LIVE] Placing market SELL %s qty=%s", symbol, qty)
        order = self.exchange.create_market_sell_order(symbol, qty)
        log.info("Order placed: %s", order.get("id"))
        return order

    def get_balance(self) -> dict:
        balance = self.exchange.fetch_balance()
        return {k: v for k, v in balance["total"].items() if v and v > 0}


def get_trader():
    """Factory — returns PaperTrader or LiveTrader based on .env setting."""
    if settings.PAPER_TRADING:
        log.info("Running in PAPER TRADING mode")
        return PaperTrader()
    else:
        log.warning("Running in LIVE TRADING mode — real money at risk!")
        return LiveTrader()
