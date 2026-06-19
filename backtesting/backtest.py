"""
Backtester
==========
Simulates the full trading strategy on historical data
to evaluate performance before risking real capital.

Uses the same feature engineering + model pipeline as the live trader.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class BacktestResult:
    trades:           pd.DataFrame
    equity_curve:     pd.Series
    starting_balance: float
    final_balance:    float

    @property
    def total_return_pct(self) -> float:
        return (self.final_balance / self.starting_balance - 1) * 100

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return (self.trades["pnl"] > 0).mean() * 100

    @property
    def max_drawdown(self) -> float:
        equity = self.equity_curve
        roll_max = equity.cummax()
        dd = (equity - roll_max) / roll_max
        return float(dd.min() * 100)

    @property
    def sharpe_ratio(self) -> float:
        returns = self.equity_curve.pct_change().dropna()
        if returns.std() == 0:
            return 0.0
        return float(returns.mean() / returns.std() * np.sqrt(252))

    def summary(self) -> dict:
        return {
            "starting_balance":  round(self.starting_balance, 2),
            "final_balance":     round(self.final_balance, 2),
            "total_return_pct":  round(self.total_return_pct, 2),
            "total_trades":      self.total_trades,
            "win_rate_pct":      round(self.win_rate, 1),
            "max_drawdown_pct":  round(self.max_drawdown, 2),
            "sharpe_ratio":      round(self.sharpe_ratio, 3),
            "avg_pnl_per_trade": round(self.trades["pnl"].mean(), 4) if self.total_trades > 0 else 0,
        }

    def print_summary(self):
        s = self.summary()
        print("\n" + "=" * 50)
        print("  BACKTEST RESULTS")
        print("=" * 50)
        for k, v in s.items():
            label = k.replace("_", " ").title()
            print(f"  {label:<28} {v}")
        print("=" * 50 + "\n")


def run_backtest(
    df: pd.DataFrame,
    predictions: pd.Series,
    confidences: pd.Series,
    starting_balance: float = 1000.0,
    fee_pct: float = 0.001,
) -> BacktestResult:
    """
    Simulate trading on historical data given per-candle predictions.

    Parameters
    ----------
    df               : Feature DataFrame with 'close' column
    predictions      : Series of signals ('BUY', 'HOLD', 'SELL') per timestamp
    confidences      : Series of confidence scores per timestamp
    starting_balance : Starting USDT balance
    fee_pct          : Trading fee as fraction (0.001 = 0.1%)

    Returns
    -------
    BacktestResult with trades, equity curve, and performance metrics
    """
    balance    = starting_balance
    position   = None      # (entry_price, qty, stop_loss, take_profit)
    trades     = []
    equity     = []

    common_idx = df.index.intersection(predictions.index)
    df_bt      = df.loc[common_idx]

    for i, (ts, row) in enumerate(df_bt.iterrows()):
        price  = row["close"]
        signal = predictions.get(ts, "HOLD")
        conf   = confidences.get(ts, 0.0)

        # ── Check stop-loss / take-profit ─────────────────────────────────
        if position:
            entry, qty, sl, tp = position
            if price <= sl or price >= tp:
                reason    = "stop_loss" if price <= sl else "take_profit"
                proceeds  = qty * price * (1 - fee_pct)
                pnl       = proceeds - (entry * qty)
                balance  += proceeds
                trades.append({
                    "entry_price": entry, "exit_price": price,
                    "qty": qty, "pnl": pnl,
                    "exit_reason": reason, "timestamp": ts,
                })
                position = None

        # ── Entry logic ───────────────────────────────────────────────────
        if position is None and signal == "BUY" and conf >= settings.MIN_CONFIDENCE:
            size   = min(settings.MAX_POSITION_SIZE, balance * 0.95)
            cost   = size * (1 + fee_pct)
            if cost <= balance:
                qty      = size / price
                sl       = price * (1 - settings.STOP_LOSS_PCT)
                tp       = price * (1 + settings.TAKE_PROFIT_PCT)
                balance -= cost
                position = (price, qty, sl, tp)

        # ── Exit on SELL signal ───────────────────────────────────────────
        elif position and signal == "SELL":
            entry, qty, sl, tp = position
            proceeds  = qty * price * (1 - fee_pct)
            pnl       = proceeds - (entry * qty)
            balance  += proceeds
            trades.append({
                "entry_price": entry, "exit_price": price,
                "qty": qty, "pnl": pnl,
                "exit_reason": "signal", "timestamp": ts,
            })
            position = None

        # ── Mark-to-market equity ─────────────────────────────────────────
        open_value = (position[1] * price) if position else 0
        equity.append({"timestamp": ts, "equity": balance + open_value})

    # Close any remaining open position at last price
    if position:
        entry, qty, sl, tp = position
        price    = df_bt["close"].iloc[-1]
        proceeds = qty * price * (1 - fee_pct)
        pnl      = proceeds - (entry * qty)
        balance += proceeds
        trades.append({
            "entry_price": entry, "exit_price": price,
            "qty": qty, "pnl": pnl,
            "exit_reason": "end_of_data", "timestamp": df_bt.index[-1],
        })

    trades_df    = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_price", "exit_price", "qty", "pnl", "exit_reason", "timestamp"])
    equity_curve = pd.DataFrame(equity).set_index("timestamp")["equity"] if equity else pd.Series()

    return BacktestResult(
        trades=trades_df,
        equity_curve=equity_curve,
        starting_balance=starting_balance,
        final_balance=balance,
    )


def generate_predictions_from_model(model, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Run the trained model over all rows in df to get per-candle predictions.
    Used to feed into run_backtest().

    Returns (predictions Series, confidences Series)
    """
    from sklearn.preprocessing import StandardScaler

    X        = df[model.feature_cols]
    X_scaled = model.scaler.transform(X)
    proba    = model.model.predict_proba(X_scaled)
    labels_enc = proba.argmax(axis=1) - 1    # back to -1,0,1
    confs    = proba.max(axis=1)

    label_map  = {-1: "SELL", 0: "HOLD", 1: "BUY"}
    signals    = pd.Series([label_map[l] for l in labels_enc], index=df.index)
    confidences= pd.Series(confs, index=df.index)
    return signals, confidences
