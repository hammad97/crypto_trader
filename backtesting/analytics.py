"""
Performance Analytics
=====================
Detailed statistics on trading performance.
Can analyse both paper trader history and backtest results.

Metrics computed:
  - Return, CAGR, Sharpe, Sortino, Calmar ratios
  - Max drawdown + drawdown duration
  - Trade-level stats: win rate, profit factor, avg R
  - Monthly returns heatmap data
  - Streak analysis (win/loss runs)
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from utils.logger import get_logger

log = get_logger(__name__)

RISK_FREE_RATE = 0.045   # ~4.5% US T-bill (annualised)


def analyse(
    trades_df:       pd.DataFrame,
    equity_curve:    pd.Series,
    starting_balance: float = 1000.0,
) -> dict:
    """
    Full performance analysis.

    Parameters
    ----------
    trades_df        : DataFrame with columns [entry_price, exit_price, qty, pnl, timestamp]
    equity_curve     : Series of portfolio value indexed by timestamp
    starting_balance : Initial capital

    Returns
    -------
    dict of performance metrics
    """
    if trades_df.empty or equity_curve.empty:
        return {"error": "No trades or equity data"}

    results = {}

    # ── Return metrics ────────────────────────────────────────────────────────
    final_balance = float(equity_curve.iloc[-1])
    total_return  = (final_balance / starting_balance - 1) * 100

    days_held = max((equity_curve.index[-1] - equity_curve.index[0]).days, 1)
    cagr      = ((final_balance / starting_balance) ** (365 / days_held) - 1) * 100

    results.update({
        "starting_balance": round(starting_balance, 2),
        "final_balance":    round(final_balance, 2),
        "total_return_pct": round(total_return, 2),
        "cagr_pct":         round(cagr, 2),
        "days_traded":      days_held,
    })

    # ── Risk-adjusted ratios ──────────────────────────────────────────────────
    daily_returns = equity_curve.pct_change().dropna()
    ann_factor    = 365   # crypto trades 24/7

    if daily_returns.std() > 0:
        sharpe = (daily_returns.mean() * ann_factor - RISK_FREE_RATE) / \
                 (daily_returns.std() * math.sqrt(ann_factor))
    else:
        sharpe = 0.0

    downside = daily_returns[daily_returns < 0]
    if len(downside) > 0 and downside.std() > 0:
        sortino = (daily_returns.mean() * ann_factor - RISK_FREE_RATE) / \
                  (downside.std() * math.sqrt(ann_factor))
    else:
        sortino = 0.0

    results.update({
        "sharpe_ratio":  round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
    })

    # ── Drawdown analysis ─────────────────────────────────────────────────────
    roll_max = equity_curve.cummax()
    dd_series = (equity_curve - roll_max) / roll_max * 100
    max_dd    = float(dd_series.min())

    # Drawdown duration
    in_dd, max_duration, current_duration = False, 0, 0
    for val in dd_series:
        if val < 0:
            in_dd = True
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            in_dd = False
            current_duration = 0

    calmar = abs(cagr / max_dd) if max_dd != 0 else 0.0

    results.update({
        "max_drawdown_pct":      round(max_dd, 2),
        "max_drawdown_duration": max_duration,
        "calmar_ratio":          round(calmar, 3),
    })

    # ── Trade-level stats ─────────────────────────────────────────────────────
    pnl       = trades_df["pnl"]
    wins      = pnl[pnl > 0]
    losses    = pnl[pnl <= 0]

    win_rate      = len(wins) / max(len(pnl), 1) * 100
    avg_win       = float(wins.mean()) if len(wins) else 0.0
    avg_loss      = float(losses.mean()) if len(losses) else 0.0
    profit_factor = abs(wins.sum() / losses.sum()) if losses.sum() != 0 else float("inf")
    expectancy    = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)

    # Avg R (reward-to-risk per trade)
    if "entry_price" in trades_df.columns:
        trades_df = trades_df.copy()
        trades_df["r_multiple"] = trades_df["pnl"] / (
            trades_df["entry_price"] * trades_df["qty"] * 0.03
        )
        avg_r = float(trades_df["r_multiple"].mean())
    else:
        avg_r = 0.0

    results.update({
        "total_trades":   len(pnl),
        "win_rate_pct":   round(win_rate, 1),
        "avg_win_usdt":   round(avg_win, 4),
        "avg_loss_usdt":  round(avg_loss, 4),
        "profit_factor":  round(profit_factor, 3),
        "expectancy":     round(expectancy, 4),
        "avg_r_multiple": round(avg_r, 3),
        "total_pnl":      round(float(pnl.sum()), 4),
        "best_trade":     round(float(pnl.max()), 4),
        "worst_trade":    round(float(pnl.min()), 4),
    })

    # ── Streak analysis ───────────────────────────────────────────────────────
    streaks     = []
    current_s   = 0
    current_type = None
    max_win_streak  = 0
    max_loss_streak = 0

    for p in pnl:
        t = "win" if p > 0 else "loss"
        if t == current_type:
            current_s += 1
        else:
            if current_type == "win":
                max_win_streak = max(max_win_streak, current_s)
            elif current_type == "loss":
                max_loss_streak = max(max_loss_streak, current_s)
            current_type = t
            current_s    = 1

    results.update({
        "max_win_streak":  max_win_streak,
        "max_loss_streak": max_loss_streak,
    })

    # ── Monthly returns ───────────────────────────────────────────────────────
    monthly = equity_curve.resample("ME").last().pct_change().dropna() * 100
    results["monthly_returns"] = {
        str(k)[:7]: round(v, 2) for k, v in monthly.items()
    }

    return results


def print_report(metrics: dict):
    """Pretty-print the analytics report to console."""
    width = 52
    print("\n" + "=" * width)
    print("  PERFORMANCE REPORT")
    print("=" * width)

    sections = {
        "Returns": ["starting_balance", "final_balance", "total_return_pct", "cagr_pct", "days_traded"],
        "Risk Ratios": ["sharpe_ratio", "sortino_ratio", "calmar_ratio"],
        "Drawdown": ["max_drawdown_pct", "max_drawdown_duration"],
        "Trades": ["total_trades", "win_rate_pct", "profit_factor", "expectancy",
                   "avg_win_usdt", "avg_loss_usdt", "best_trade", "worst_trade"],
        "Streaks": ["max_win_streak", "max_loss_streak"],
    }

    for section, keys in sections.items():
        print(f"\n  ── {section}")
        for key in keys:
            if key in metrics:
                label = key.replace("_", " ").title()
                val   = metrics[key]
                if "pct" in key:
                    val = f"{val:+.2f}%"
                elif isinstance(val, float):
                    val = f"{val:.3f}"
                print(f"    {label:<32} {val}")

    if "monthly_returns" in metrics and metrics["monthly_returns"]:
        print("\n  ── Monthly Returns")
        for month, ret in list(metrics["monthly_returns"].items())[-12:]:
            bar  = "█" * int(abs(ret) / 2)
            sign = "+" if ret >= 0 else ""
            print(f"    {month}  {sign}{ret:.2f}%  {bar}")

    print("=" * width + "\n")
