"""
Trading Bot Core
================
Orchestrates the full trading loop:
  1. Fetch latest candles
  2. Engineer features
  3. Model predicts signal
  4. Execution engine acts on signal
  5. Check existing position exits
  6. Repeat on schedule
"""

from __future__ import annotations

import time
from datetime import datetime

try:
    from apscheduler.schedulers.blocking import BlockingScheduler
except ImportError:
    raise ImportError(
        "apscheduler is required: run  pip install apscheduler  (see requirements.txt)"
    )

from config import settings
from data.fetcher import fetch_ohlcv
from data.features import add_indicators, make_labels, get_feature_columns
from models.ensemble import EnsembleModel
from execution.trader import PaperTrader, get_trader
from execution.risk_manager import RiskManager
from utils.notifier import notifier
from utils.journal import journal
from utils.logger import get_logger

log = get_logger(__name__)


class TradingBot:
    """
    Main bot controller.

    Usage
    -----
        bot = TradingBot()
        bot.train()          # Initial model training
        bot.start()          # Begin live loop (blocking)

        # Or step manually:
        bot.tick()
    """

    def __init__(
        self,
        symbol:      str = settings.TRADE_PAIR,
        timeframe:   str = settings.TIMEFRAME,
        exchange_id: str = settings.DEFAULT_EXCHANGE,
    ):
        self.symbol      = symbol
        self.timeframe   = timeframe
        self.exchange_id = exchange_id

        self.model       = EnsembleModel()
        self.trader      = get_trader()   # PaperTrader or LiveTrader
        self.risk_mgr    = RiskManager(starting_balance=1000.0)

        self._last_retrain: datetime | None = None
        self._tick_count  = 0
        self._scheduler   = BlockingScheduler()

        log.info("TradingBot initialised | %s | %s | %s | paper=%s",
                 exchange_id, symbol, timeframe, settings.PAPER_TRADING)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self) -> dict:
        """Fetch history, engineer features, and train the model."""
        log.info("Starting model training…")

        df      = fetch_ohlcv(self.symbol, self.timeframe,
                               settings.LOOKBACK_CANDLES, self.exchange_id)
        df_feat = add_indicators(df)
        labels  = make_labels(df_feat)
        feat_cols = get_feature_columns(df_feat)

        metrics = self.model.train(df_feat[feat_cols], labels)
        self.model.save()
        self._last_retrain = datetime.now()

        imp = self.model.feature_importance(5)
        log.info("Top 5 features:\n%s", imp.to_string(index=False))
        log.info("Training metrics: %s", metrics)
        notifier.model_retrained(metrics["cv_accuracy"], metrics["n_samples"])
        return metrics

    def load_or_train(self):
        """Load a saved model if available, otherwise train from scratch."""
        existing = EnsembleModel.load_latest()
        if existing:
            self.model = existing
            log.info("Loaded existing model trained at %s", self.model.trained_at)
        else:
            log.info("No saved model found — training from scratch")
            self.train()

    # ── Tick (single iteration) ───────────────────────────────────────────────

    def tick(self):
        """Execute one trading iteration."""
        self._tick_count += 1
        log.info("── Tick #%d ─────────────────────────────────", self._tick_count)

        try:
            # 1. Fetch latest candles
            df      = fetch_ohlcv(self.symbol, self.timeframe,
                                   settings.LOOKBACK_CANDLES, self.exchange_id,
                                   cache_ttl_minutes=1)

            # 2. Engineer features
            df_feat = add_indicators(df)
            feat_cols = get_feature_columns(df_feat)

            # 3. Get model prediction
            signal, confidence, probs = self.model.predict_with_gate(df_feat[feat_cols])
            current_price = df_feat["close"].iloc[-1]
            log.info("Price: %.4f | Signal: %s | Conf: %.2f | Probs: %s",
                     current_price, signal, confidence, probs)

            # 4. Check existing position exits
            if isinstance(self.trader, PaperTrader):
                prev_open = len(self.trader.open_positions)
                self.trader.check_exits(current_price)
                # Detect SL hits and register cooldown
                closed = prev_open - len(self.trader.open_positions)
                if closed > 0:
                    self.risk_mgr.record_stop_loss(self.symbol)

            # 5. Risk-gated trade execution
            if signal == "BUY":
                summary  = self.trader.summary() if isinstance(self.trader, PaperTrader) else {"win_rate": 50}
                approved, size = self.risk_mgr.approve_trade(
                    self.symbol, signal, confidence,
                    self.trader.balance if isinstance(self.trader, PaperTrader) else settings.MAX_POSITION_SIZE,
                    win_rate=summary.get("win_rate", 50) / 100,
                )
                if approved:
                    pos = self.trader.open_long(self.symbol, current_price)
                    if pos:
                        trade_id = journal.record_open(
                            self.symbol, "long", current_price, pos.qty,
                            pos.stop_loss, pos.take_profit, signal, confidence,
                        )
                        pos._journal_id = trade_id
                        notifier.trade_opened(self.symbol, "long", current_price,
                                              pos.qty, pos.stop_loss, pos.take_profit, confidence)

            elif signal == "SELL" and isinstance(self.trader, PaperTrader):
                for pos in self.trader.open_positions:
                    if pos.symbol == self.symbol:
                        self.trader.close_position(pos, current_price, "signal")
                        if hasattr(pos, "_journal_id"):
                            journal.record_close(pos._journal_id, current_price, "signal")
                        notifier.trade_closed(self.symbol, pos.entry_price,
                                              current_price, pos.pnl or 0, "signal")

            # 5b. Check if risk manager halted trading
            if self.risk_mgr.is_halted:
                notifier.trading_halted("Risk limit reached",
                    self.risk_mgr.daily_pnl_pct(
                        self.trader.balance if isinstance(self.trader, PaperTrader) else 0
                    ) * 100)

            # 6. Log portfolio state
            if isinstance(self.trader, PaperTrader):
                summary = self.trader.summary()
                log.info("Portfolio: balance=%.2f USDT | PnL=%.2f | Trades=%d | WR=%.1f%%",
                         summary["balance"], summary["total_pnl"],
                         summary["total_trades"], summary["win_rate"])

            # 7. Retrain if due
            self._maybe_retrain()

        except Exception as e:
            log.error("Tick error: %s", e, exc_info=True)

    def _maybe_retrain(self):
        """Trigger model retraining if RETRAIN_HOURS have elapsed."""
        if self._last_retrain is None:
            return
        hours_elapsed = (datetime.now() - self._last_retrain).total_seconds() / 3600
        if hours_elapsed >= settings.MODEL_RETRAIN_HOURS:
            log.info("Retraining model (%.1fh elapsed)…", hours_elapsed)
            self.train()

    # ── Scheduler ─────────────────────────────────────────────────────────────

    def start(self, interval_seconds: int | None = None):
        """
        Start the bot on a schedule.

        interval_seconds : Override tick interval (default: derived from timeframe)
        """
        if interval_seconds is None:
            interval_seconds = _timeframe_to_seconds(self.timeframe)

        log.info("Bot starting. Tick interval: %ds", interval_seconds)
        self.load_or_train()
        self.tick()   # Run immediately once

        self._scheduler.add_job(self.tick, "interval", seconds=interval_seconds)
        try:
            self._scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            log.info("Bot stopped by user")


def _timeframe_to_seconds(tf: str) -> int:
    units = {"m": 60, "h": 3600, "d": 86400}
    for suffix, mult in units.items():
        if tf.endswith(suffix):
            return int(tf[:-1]) * mult
    return 3600   # default to 1h
