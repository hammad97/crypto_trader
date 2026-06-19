"""
Central configuration loader.
Reads from .env file and provides typed settings to the rest of the app.
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")


def _get(key: str, default=None, required=False):
    val = os.getenv(key, default)
    if required and val is None:
        raise EnvironmentError(f"Missing required environment variable: {key}")
    return val


def _bool(key: str, default: bool = False) -> bool:
    return _get(key, str(default)).lower() in ("true", "1", "yes")


def _float(key: str, default: float = 0.0) -> float:
    return float(_get(key, default))


def _int(key: str, default: int = 0) -> int:
    return int(_get(key, default))


# ── Exchange credentials ──────────────────────────────────────────────────────
EXCHANGE_CONFIGS = {
    "binance": {
        "apiKey": _get("BINANCE_API_KEY", ""),
        "secret": _get("BINANCE_API_SECRET", ""),
        "sandbox": _bool("BINANCE_SANDBOX", True),
    },
    "coinbase": {
        "apiKey": _get("COINBASE_API_KEY", ""),
        "secret": _get("COINBASE_API_SECRET", ""),
        "sandbox": _bool("COINBASE_SANDBOX", True),
    },
}

# ── Trading parameters ────────────────────────────────────────────────────────
DEFAULT_EXCHANGE   = _get("DEFAULT_EXCHANGE", "binance")
TRADE_PAIR         = _get("TRADE_PAIR", "BTC/USDT")
TIMEFRAME          = _get("TIMEFRAME", "1h")
MAX_POSITION_SIZE  = _float("MAX_POSITION_SIZE", 100.0)   # USDT
STOP_LOSS_PCT      = _float("STOP_LOSS_PCT", 0.03)
TAKE_PROFIT_PCT    = _float("TAKE_PROFIT_PCT", 0.06)
MAX_OPEN_TRADES    = _int("MAX_OPEN_TRADES", 3)

# ── Model parameters ──────────────────────────────────────────────────────────
MODEL_RETRAIN_HOURS = _int("MODEL_RETRAIN_HOURS", 24)
LOOKBACK_CANDLES    = _int("LOOKBACK_CANDLES", 500)
MIN_CONFIDENCE      = _float("MIN_CONFIDENCE", 0.65)

# ── App settings ──────────────────────────────────────────────────────────────
LOG_LEVEL      = _get("LOG_LEVEL", "INFO")
PAPER_TRADING  = _bool("PAPER_TRADING", True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent.parent
MODEL_DIR     = BASE_DIR / "models" / "saved"
LOG_DIR       = BASE_DIR / "logs"
DATA_CACHE_DIR = BASE_DIR / "data" / "cache"

for _dir in (MODEL_DIR, LOG_DIR, DATA_CACHE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
