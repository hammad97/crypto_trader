"""
Data Fetcher
============
Pulls historical OHLCV candles from any ccxt-supported exchange
and caches them locally so you don't hammer the API on every run.
"""

import time
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

try:
    import ccxt as _ccxt
    _CCXT_AVAILABLE = True
except ImportError:
    _ccxt = None
    _CCXT_AVAILABLE = False
import pandas as pd

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)


def _make_exchange(exchange_id: str, for_trading: bool = False) -> "_ccxt.Exchange":
    """
    Instantiate a ccxt exchange object.

    Sandbox mode is only applied when for_trading=True (order placement).
    For public data fetching (OHLCV, ticker) sandbox is NOT used — it has
    limited/no public data and will cause fetch errors.
    """
    if not _CCXT_AVAILABLE:
        raise ImportError("ccxt is required: pip install ccxt")
    cfg = settings.EXCHANGE_CONFIGS.get(exchange_id, {})
    exchange_class = getattr(_ccxt, exchange_id)
    exchange = exchange_class({
        "apiKey":  cfg.get("apiKey", ""),
        "secret":  cfg.get("secret", ""),
        "enableRateLimit": True,
    })
    if for_trading and cfg.get("sandbox"):
        exchange.set_sandbox_mode(True)
        log.info("Sandbox mode ON for %s (trading)", exchange_id)
    return exchange


def fetch_ohlcv(
    symbol: str = settings.TRADE_PAIR,
    timeframe: str = settings.TIMEFRAME,
    limit: int = settings.LOOKBACK_CANDLES,
    exchange_id: str = settings.DEFAULT_EXCHANGE,
    use_cache: bool = True,
    cache_ttl_minutes: int = 5,
) -> pd.DataFrame:
    """
    Fetch OHLCV candle data and return as a clean DataFrame.

    Parameters
    ----------
    symbol          : Trading pair, e.g. 'BTC/USDT'
    timeframe       : Candle interval, e.g. '1h'
    limit           : Number of candles to fetch
    exchange_id     : ccxt exchange name
    use_cache       : Read from disk cache if fresh
    cache_ttl_minutes : Max age of cached data in minutes

    Returns
    -------
    pd.DataFrame with columns: timestamp, open, high, low, close, volume
    """
    cache_key  = hashlib.md5(f"{exchange_id}{symbol}{timeframe}{limit}".encode()).hexdigest()[:12]
    cache_file = settings.DATA_CACHE_DIR / f"{cache_key}.parquet"

    # ── Try cache ─────────────────────────────────────────────────────────────
    if use_cache and cache_file.exists():
        age_minutes = (time.time() - cache_file.stat().st_mtime) / 60
        if age_minutes < cache_ttl_minutes:
            log.debug("Returning cached OHLCV (%.1f min old)", age_minutes)
            return pd.read_parquet(cache_file)

    # ── Fetch from exchange ───────────────────────────────────────────────────
    log.info("Fetching %d %s candles for %s from %s…", limit, timeframe, symbol, exchange_id)
    exchange = _make_exchange(exchange_id)

    if not exchange.has["fetchOHLCV"]:
        raise RuntimeError(f"{exchange_id} does not support OHLCV fetching")

    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df  = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df.astype(float)

    # ── Save to cache ─────────────────────────────────────────────────────────
    df.to_parquet(cache_file)
    log.info("Fetched %d candles. Latest close: %.2f", len(df), df["close"].iloc[-1])
    return df


def fetch_ticker(
    symbol: str = settings.TRADE_PAIR,
    exchange_id: str = settings.DEFAULT_EXCHANGE,
) -> dict:
    """Return the current ticker (bid, ask, last price, volume)."""
    exchange = _make_exchange(exchange_id)
    ticker   = exchange.fetch_ticker(symbol)
    log.debug("Ticker %s — last: %.4f", symbol, ticker["last"])
    return ticker


def fetch_balance(exchange_id: str = settings.DEFAULT_EXCHANGE) -> dict:
    """Return account balances. Requires valid API keys."""
    exchange = _make_exchange(exchange_id)
    balance  = exchange.fetch_balance()
    # Return only non-zero balances for readability
    return {k: v for k, v in balance["total"].items() if v and v > 0}
