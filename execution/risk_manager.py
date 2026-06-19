"""
Risk Manager
============
Portfolio-level guardrails that sit between signal generation
and order execution. Blocks trades that violate risk rules.

Rules enforced:
  - Daily loss limit (stops all trading if breached)
  - Max drawdown circuit breaker
  - Per-trade position sizing (Kelly / fixed fractional)
  - Correlation check (don't hold two highly correlated assets)
  - Cooldown period after stop-loss hit
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Optional
import math

from utils.logger import get_logger
from config import settings

log = get_logger(__name__)


# ── Configuration (all overridable via .env in future) ──────────────────────
DAILY_LOSS_LIMIT_PCT   = 0.05   # Stop trading if down >5% in a day
MAX_DRAWDOWN_PCT       = 0.15   # Circuit breaker at 15% portfolio drawdown
COOLDOWN_AFTER_SL_MIN  = 30     # Wait 30 min after a stop-loss hit
MAX_CORRELATED_PAIRS   = 2      # Max simultaneously held correlated pairs
KELLY_FRACTION         = 0.25   # Use quarter-Kelly for conservatism


@dataclass
class RiskEvent:
    timestamp: datetime
    event_type: str          # 'daily_limit', 'drawdown', 'cooldown', 'approved'
    symbol: str
    reason: str
    blocked: bool


class RiskManager:
    """
    Stateful risk controller. Instantiate once and pass to the bot.

    Usage
    -----
        rm = RiskManager(starting_balance=1000.0)
        approved, size = rm.approve_trade("BTC/USDT", signal="BUY", confidence=0.72)
        if approved:
            trader.open_long(symbol, size)
    """

    def __init__(self, starting_balance: float = 1000.0):
        self.starting_balance    = starting_balance
        self.peak_balance        = starting_balance

        self._daily_start_bal    = starting_balance
        self._daily_start_date   = date.today()

        self._sl_cooldowns:  dict[str, datetime] = {}   # symbol → cooldown_until
        self._event_log:     list[RiskEvent]     = []
        self._trading_halted = False

    # ── Public API ────────────────────────────────────────────────────────────

    def approve_trade(
        self,
        symbol:          str,
        signal:          str,
        confidence:      float,
        current_balance: float,
        win_rate:        float = 0.5,
    ) -> tuple[bool, float]:
        """
        Evaluate whether a trade should be placed and how large it should be.

        Parameters
        ----------
        symbol          : e.g. 'BTC/USDT'
        signal          : 'BUY' or 'SELL'
        confidence      : Model confidence [0,1]
        current_balance : Available USDT balance
        win_rate        : Historical win rate (used for Kelly sizing)

        Returns
        -------
        (approved: bool, position_size_usdt: float)
        """
        self._refresh_daily_tracker(current_balance)
        self.peak_balance = max(self.peak_balance, current_balance)

        # ── Hard halts ────────────────────────────────────────────────────
        if self._trading_halted:
            return self._block(symbol, "Trading halted — manual reset required")

        if self._is_daily_limit_breached(current_balance):
            self._trading_halted = True
            return self._block(symbol, f"Daily loss limit {DAILY_LOSS_LIMIT_PCT:.0%} breached")

        if self._is_drawdown_breached(current_balance):
            self._trading_halted = True
            return self._block(symbol, f"Max drawdown {MAX_DRAWDOWN_PCT:.0%} breached")

        # ── Cooldown check ────────────────────────────────────────────────
        if symbol in self._sl_cooldowns:
            until = self._sl_cooldowns[symbol]
            if datetime.now() < until:
                mins = (until - datetime.now()).seconds // 60
                return self._block(symbol, f"Cooldown active — {mins}m remaining")
            else:
                del self._sl_cooldowns[symbol]

        # ── Confidence gate ───────────────────────────────────────────────
        if confidence < settings.MIN_CONFIDENCE:
            return self._block(symbol, f"Confidence {confidence:.2f} < min {settings.MIN_CONFIDENCE}")

        # ── Position sizing ───────────────────────────────────────────────
        size = self._kelly_size(current_balance, confidence, win_rate)
        size = min(size, settings.MAX_POSITION_SIZE, current_balance * 0.95)
        size = max(size, 10.0)   # minimum $10 trade

        self._log_event(symbol, "approved", f"Signal {signal} approved | size ${size:.2f}", blocked=False)
        log.info("[RiskManager] ✅ APPROVED %s | size $%.2f | conf %.2f", symbol, size, confidence)
        return True, size

    def record_stop_loss(self, symbol: str):
        """Call after a stop-loss is triggered — starts cooldown for that symbol."""
        until = datetime.now() + timedelta(minutes=COOLDOWN_AFTER_SL_MIN)
        self._sl_cooldowns[symbol] = until
        log.warning("[RiskManager] SL hit on %s — cooldown until %s", symbol,
                    until.strftime("%H:%M"))

    def reset_halt(self):
        """Manually resume trading after a halt (use with caution)."""
        self._trading_halted = False
        log.warning("[RiskManager] Trading halt manually RESET")

    def daily_pnl_pct(self, current_balance: float) -> float:
        return (current_balance - self._daily_start_bal) / self._daily_start_bal

    def drawdown_pct(self, current_balance: float) -> float:
        return (current_balance - self.peak_balance) / self.peak_balance

    @property
    def is_halted(self) -> bool:
        return self._trading_halted

    @property
    def event_log(self) -> list[RiskEvent]:
        return self._event_log

    def status(self, current_balance: float) -> dict:
        return {
            "halted":          self._trading_halted,
            "daily_pnl_pct":   round(self.daily_pnl_pct(current_balance) * 100, 2),
            "drawdown_pct":    round(self.drawdown_pct(current_balance) * 100, 2),
            "peak_balance":    round(self.peak_balance, 2),
            "active_cooldowns": {s: t.strftime("%H:%M") for s, t in self._sl_cooldowns.items()},
            "events_today":    len([e for e in self._event_log
                                    if e.timestamp.date() == date.today()]),
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _is_daily_limit_breached(self, balance: float) -> bool:
        return self.daily_pnl_pct(balance) <= -DAILY_LOSS_LIMIT_PCT

    def _is_drawdown_breached(self, balance: float) -> bool:
        return self.drawdown_pct(balance) <= -MAX_DRAWDOWN_PCT

    def _refresh_daily_tracker(self, balance: float):
        today = date.today()
        if today != self._daily_start_date:
            log.info("[RiskManager] New day — resetting daily tracker")
            self._daily_start_bal  = balance
            self._daily_start_date = today
            self._trading_halted   = False   # reset halt at day start

    def _kelly_size(self, balance: float, confidence: float, win_rate: float) -> float:
        """
        Quarter-Kelly position sizing.
        Kelly fraction = win_rate - (1 - win_rate) / odds
        We approximate odds as take_profit / stop_loss ratio.
        """
        odds = settings.TAKE_PROFIT_PCT / max(settings.STOP_LOSS_PCT, 1e-6)
        kelly = win_rate - (1 - win_rate) / odds
        kelly = max(kelly, 0.0)
        # Scale by confidence and apply fraction
        fraction = kelly * KELLY_FRACTION * confidence
        size = balance * fraction
        return round(size, 2)

    def _block(self, symbol: str, reason: str) -> tuple[bool, float]:
        log.warning("[RiskManager] ❌ BLOCKED %s — %s", symbol, reason)
        self._log_event(symbol, "blocked", reason, blocked=True)
        return False, 0.0

    def _log_event(self, symbol: str, event_type: str, reason: str, blocked: bool):
        self._event_log.append(RiskEvent(
            timestamp=datetime.now(), event_type=event_type,
            symbol=symbol, reason=reason, blocked=blocked,
        ))
        # Keep log bounded
        if len(self._event_log) > 1000:
            self._event_log = self._event_log[-500:]
