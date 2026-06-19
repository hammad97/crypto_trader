"""
Multi-Pair Coordinator
======================
Runs the full trading pipeline across multiple symbols simultaneously.
Each pair gets its own model, but they share the risk manager and
notification system so portfolio-level limits are enforced globally.

Usage
-----
    coordinator = MultiPairCoordinator(
        symbols=["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    )
    coordinator.train_all()
    coordinator.tick_all()        # call this on a schedule
"""

from __future__ import annotations

import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from config import settings
from data.fetcher import fetch_ohlcv
from data.features import add_indicators, make_labels, get_feature_columns
from models.ensemble import EnsembleModel
from execution.trader import PaperTrader
from execution.risk_manager import RiskManager
from utils.notifier import notifier
from utils.logger import get_logger

log = get_logger(__name__)


# Pairs that are considered correlated (won't hold all at once)
CORRELATED_GROUPS = [
    {"BTC/USDT", "ETH/USDT"},   # tend to move together
    {"SOL/USDT", "AVAX/USDT"},
]


class PairState:
    """Holds per-pair model and last prediction."""

    def __init__(self, symbol: str):
        self.symbol    = symbol
        self.model     = EnsembleModel()
        self.trained   = False
        self.last_signal:     str   = "HOLD"
        self.last_confidence: float = 0.0
        self.last_tick:       Optional[datetime] = None
        self.error_count:     int   = 0


class MultiPairCoordinator:
    """
    Orchestrates training and trading for a list of symbols.

    Parameters
    ----------
    symbols      : List of trading pairs, e.g. ['BTC/USDT', 'ETH/USDT']
    exchange_id  : ccxt exchange to use for all pairs
    timeframe    : Candle interval for all pairs
    max_workers  : Thread pool size for parallel data fetching
    """

    def __init__(
        self,
        symbols:     list[str] = None,
        exchange_id: str       = settings.DEFAULT_EXCHANGE,
        timeframe:   str       = settings.TIMEFRAME,
        max_workers: int       = 3,
    ):
        self.symbols     = symbols or [settings.TRADE_PAIR]
        self.exchange_id = exchange_id
        self.timeframe   = timeframe
        self.max_workers = max_workers

        self.pairs:   dict[str, PairState] = {s: PairState(s) for s in self.symbols}
        self.trader   = PaperTrader(starting_balance=1000.0)
        self.risk_mgr = RiskManager(starting_balance=1000.0)

        log.info("MultiPairCoordinator initialised | pairs: %s | exchange: %s",
                 self.symbols, exchange_id)

    # ── Training ──────────────────────────────────────────────────────────────

    def train_all(self, parallel: bool = True):
        """Train models for all pairs. Parallel by default."""
        log.info("Training models for %d pairs…", len(self.symbols))
        if parallel:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {pool.submit(self._train_pair, s): s for s in self.symbols}
                for fut in as_completed(futures):
                    sym = futures[fut]
                    try:
                        metrics = fut.result()
                        log.info("%s training done: %s", sym, metrics)
                    except Exception as e:
                        log.error("Training failed for %s: %s", sym, e)
        else:
            for sym in self.symbols:
                self._train_pair(sym)

    def _train_pair(self, symbol: str) -> dict:
        state  = self.pairs[symbol]
        df     = fetch_ohlcv(symbol, self.timeframe, settings.LOOKBACK_CANDLES, self.exchange_id)
        df_f   = add_indicators(df)
        labels = make_labels(df_f)
        feat_c = get_feature_columns(df_f)

        metrics = state.model.train(df_f[feat_c], labels)
        state.model.save(settings.MODEL_DIR / f"ensemble_{symbol.replace('/', '_')}_latest.pkl")
        state.trained = True
        return metrics

    def load_or_train_all(self):
        """Try to load saved models; train from scratch where unavailable."""
        for sym, state in self.pairs.items():
            path = settings.MODEL_DIR / f"ensemble_{sym.replace('/', '_')}_latest.pkl"
            if path.exists():
                state.model   = EnsembleModel.load(path)
                state.trained = True
                log.info("Loaded saved model for %s", sym)
            else:
                log.info("No saved model for %s — training", sym)
                self._train_pair(sym)

    # ── Tick ──────────────────────────────────────────────────────────────────

    def tick_all(self):
        """Run one full tick for every pair. Called on schedule."""
        log.info("── MultiPair Tick ────────────────────────────────────")

        if self.risk_mgr.is_halted:
            log.warning("Risk manager halted — skipping all ticks")
            return

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._tick_pair, s): s for s in self.symbols}
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    log.error("Tick error for %s: %s", sym, e, exc_info=True)
                    notifier.error_alert(str(e), context=f"tick {sym}")
                    self.pairs[sym].error_count += 1

        self._log_portfolio_state()

    def _tick_pair(self, symbol: str):
        state = self.pairs[symbol]
        if not state.trained:
            log.warning("%s model not trained — skipping tick", symbol)
            return

        # Fetch + features
        df     = fetch_ohlcv(symbol, self.timeframe, settings.LOOKBACK_CANDLES,
                              self.exchange_id, cache_ttl_minutes=1)
        df_f   = add_indicators(df)
        feat_c = get_feature_columns(df_f)
        price  = df_f["close"].iloc[-1]

        # Predict
        signal, conf, probs = state.model.predict_with_gate(df_f[feat_c])
        state.last_signal     = signal
        state.last_confidence = conf
        state.last_tick       = datetime.now()

        log.info("%s | price=%.4f | signal=%s | conf=%.2f | probs=%s",
                 symbol, price, signal, conf, probs)

        # Check exits
        self.trader.check_exits(price)

        # Approve with risk manager
        summary  = self.trader.summary()
        win_rate = summary["win_rate"] / 100

        if signal == "BUY":
            approved, size = self.risk_mgr.approve_trade(
                symbol, signal, conf, self.trader.balance, win_rate
            )
            if approved:
                pos = self.trader.open_long(symbol, price)
                if pos:
                    notifier.trade_opened(symbol, "long", price, pos.qty,
                                          pos.stop_loss, pos.take_profit, conf)

        elif signal == "SELL":
            for pos in self.trader.open_positions:
                if pos.symbol == symbol:
                    self.trader.close_position(pos, price, "signal")
                    notifier.trade_closed(symbol, pos.entry_price, price,
                                          pos.pnl or 0, "signal")

    # ── Portfolio monitoring ──────────────────────────────────────────────────

    def _log_portfolio_state(self):
        summary = self.trader.summary()
        status  = self.risk_mgr.status(self.trader.balance)
        log.info(
            "Portfolio: $%.2f | PnL: $%+.2f | Trades: %d | WR: %.1f%% | "
            "Daily: %+.2f%% | DD: %.2f%%",
            summary["balance"], summary["total_pnl"],
            summary["total_trades"], summary["win_rate"],
            status["daily_pnl_pct"], status["drawdown_pct"],
        )

    def signals_snapshot(self) -> list[dict]:
        """Return current signal state for all pairs — used by dashboard."""
        return [
            {
                "symbol":     sym,
                "signal":     state.last_signal,
                "confidence": state.last_confidence,
                "trained":    state.trained,
                "errors":     state.error_count,
                "last_tick":  state.last_tick.isoformat() if state.last_tick else None,
            }
            for sym, state in self.pairs.items()
        ]
