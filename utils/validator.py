"""
Config Validator
================
Runs at startup to catch misconfigured settings before they cause
cryptic runtime errors. Prints a clear summary of what's OK and what needs fixing.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Check:
    name:    str
    passed:  bool
    message: str
    critical: bool = False


def validate() -> bool:
    """
    Run all validation checks.
    Returns True if OK to proceed, False if critical checks failed.
    Prints a formatted report either way.
    """
    from config import settings

    checks: list[Check] = []

    # ── API Keys ──────────────────────────────────────────────────────────────
    exchange = settings.DEFAULT_EXCHANGE
    cfg      = settings.EXCHANGE_CONFIGS.get(exchange, {})
    has_key  = bool(cfg.get("apiKey") and cfg["apiKey"] != f"your_{exchange}_api_key_here")
    has_sec  = bool(cfg.get("secret") and cfg["secret"] != f"your_{exchange}_api_secret_here")

    if settings.PAPER_TRADING:
        checks.append(Check(
            "API Keys (paper mode — keys optional)",
            True,
            "Paper trading active — real API keys not required",
        ))
    else:
        checks.append(Check(
            f"{exchange.upper()} API Key",
            has_key, "Set BINANCE_API_KEY / COINBASE_API_KEY in .env", critical=True
        ))
        checks.append(Check(
            f"{exchange.upper()} API Secret",
            has_sec, "Set BINANCE_API_SECRET / COINBASE_API_SECRET in .env", critical=True
        ))

    # ── Risk parameters ───────────────────────────────────────────────────────
    checks.append(Check(
        "Stop loss > 0",
        settings.STOP_LOSS_PCT > 0,
        f"STOP_LOSS_PCT={settings.STOP_LOSS_PCT}",
        critical=True,
    ))
    checks.append(Check(
        "Take profit > stop loss",
        settings.TAKE_PROFIT_PCT > settings.STOP_LOSS_PCT,
        f"TP={settings.TAKE_PROFIT_PCT} SL={settings.STOP_LOSS_PCT}",
    ))
    checks.append(Check(
        "Reward:Risk ≥ 1.5",
        settings.TAKE_PROFIT_PCT / max(settings.STOP_LOSS_PCT, 1e-9) >= 1.5,
        f"R:R = {settings.TAKE_PROFIT_PCT/settings.STOP_LOSS_PCT:.1f}x "
        f"(recommended ≥ 1.5x)",
    ))
    checks.append(Check(
        "Position size > $0",
        settings.MAX_POSITION_SIZE > 0,
        f"MAX_POSITION_SIZE={settings.MAX_POSITION_SIZE}",
        critical=True,
    ))
    checks.append(Check(
        "Min confidence in range",
        0.5 <= settings.MIN_CONFIDENCE <= 0.99,
        f"MIN_CONFIDENCE={settings.MIN_CONFIDENCE} (recommended: 0.6–0.80)",
    ))

    # ── Trading pair format ───────────────────────────────────────────────────
    pair = settings.TRADE_PAIR
    checks.append(Check(
        "Trade pair format (e.g. BTC/USDT)",
        "/" in pair and len(pair.split("/")) == 2,
        f"TRADE_PAIR='{pair}'",
        critical=True,
    ))

    # ── Timeframe ─────────────────────────────────────────────────────────────
    valid_tf = {"1m","3m","5m","15m","30m","1h","2h","4h","6h","12h","1d"}
    checks.append(Check(
        "Timeframe valid",
        settings.TIMEFRAME in valid_tf,
        f"TIMEFRAME='{settings.TIMEFRAME}' | valid: {', '.join(sorted(valid_tf))}",
    ))

    # ── Directories writable ──────────────────────────────────────────────────
    for dname, path in [("Model dir", settings.MODEL_DIR),
                         ("Log dir",   settings.LOG_DIR),
                         ("Cache dir", settings.DATA_CACHE_DIR)]:
        checks.append(Check(
            f"{dname} writable",
            os.access(path, os.W_OK),
            str(path),
        ))

    # ── Notifications (optional) ──────────────────────────────────────────────
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat  = os.getenv("TELEGRAM_CHAT_ID", "")
    checks.append(Check(
        "Telegram configured (optional)",
        bool(tg_token and tg_chat),
        "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env to enable alerts",
    ))

    # ── Print report ──────────────────────────────────────────────────────────
    width = 60
    print("\n" + "=" * width)
    print("  STARTUP VALIDATION")
    print("=" * width)
    print(f"  Exchange:      {exchange.upper()}")
    print(f"  Pair:          {settings.TRADE_PAIR}")
    print(f"  Timeframe:     {settings.TIMEFRAME}")
    print(f"  Paper Trading: {'YES ✅' if settings.PAPER_TRADING else 'NO ⚠️  LIVE MODE'}")
    print("-" * width)

    any_failed  = False
    any_critical = False
    for c in checks:
        icon = "✅" if c.passed else ("❌" if c.critical else "⚠️ ")
        crit = " [CRITICAL]" if (not c.passed and c.critical) else ""
        print(f"  {icon}  {c.name}{crit}")
        if not c.passed:
            print(f"      → {c.message}")
            any_failed = True
            if c.critical:
                any_critical = True

    print("=" * width)
    if any_critical:
        print("  ❌ CRITICAL ISSUES FOUND — fix before running the bot\n")
    elif any_failed:
        print("  ⚠️  Some warnings found — review above before going live\n")
    else:
        print("  ✅ All checks passed — ready to trade\n")

    return not any_critical


def validate_or_exit():
    """Validate and sys.exit(1) if critical checks fail."""
    if not validate():
        sys.exit(1)
