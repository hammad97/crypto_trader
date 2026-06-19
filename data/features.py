"""
Feature Engineering
===================
Takes raw OHLCV data and adds technical analysis indicators
that the ML model uses as input signals.
"""

import pandas as pd
import numpy as np

try:
    from ta import trend, momentum, volatility, volume as vol_ind
    _HAS_TA = True
except ImportError:
    _HAS_TA = False

from utils.logger import get_logger

log = get_logger(__name__)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a rich set of technical indicators to an OHLCV DataFrame.
    Falls back to manual numpy calculations if the `ta` library isn't installed.

    Input columns required : open, high, low, close, volume
    Returns                : Original df + indicator columns, NaN rows dropped
    """
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    if _HAS_TA:
        df = _add_with_ta(df, c, h, l, v)
    else:
        log.warning("`ta` library not found — using basic numpy indicators")
        df = _add_manual(df, c, h, l, v)

    # ── Price-derived features ─────────────────────────────────────────────
    df["returns"]       = c.pct_change()
    df["log_returns"]   = np.log(c / c.shift(1))
    df["hl_ratio"]      = (h - l) / c          # candle range relative to price
    df["oc_ratio"]      = (c - df["open"]) / c  # body direction

    # ── Lag features (past N candle returns) ──────────────────────────────
    for lag in [1, 2, 3, 5, 10]:
        df[f"ret_lag_{lag}"] = df["returns"].shift(lag)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    log.debug("Feature engineering complete. Shape: %s", df.shape)
    return df


def _add_with_ta(df, c, h, l, v):
    """Use the `ta` library for indicator calculation."""

    # Trend
    df["ema_9"]    = trend.EMAIndicator(c, 9).ema_indicator()
    df["ema_21"]   = trend.EMAIndicator(c, 21).ema_indicator()
    df["ema_50"]   = trend.EMAIndicator(c, 50).ema_indicator()
    df["sma_200"]  = trend.SMAIndicator(c, 200).sma_indicator()
    macd           = trend.MACD(c)
    df["macd"]     = macd.macd()
    df["macd_sig"] = macd.macd_signal()
    df["macd_diff"]= macd.macd_diff()
    adx            = trend.ADXIndicator(h, l, c)
    df["adx"]      = adx.adx()
    df["adx_pos"]  = adx.adx_pos()
    df["adx_neg"]  = adx.adx_neg()

    # Momentum
    df["rsi"]      = momentum.RSIIndicator(c, 14).rsi()
    stoch          = momentum.StochasticOscillator(h, l, c)
    df["stoch_k"]  = stoch.stoch()
    df["stoch_d"]  = stoch.stoch_signal()
    df["cci"]      = trend.CCIIndicator(h, l, c).cci()

    # Volatility
    bb             = volatility.BollingerBands(c, 20, 2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_pct"]   = bb.bollinger_pband()   # 0=lower, 1=upper
    df["bb_width"] = bb.bollinger_wband()
    df["atr"]      = volatility.AverageTrueRange(h, l, c, 14).average_true_range()

    # Volume
    df["obv"]      = vol_ind.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    df["vwap_approx"] = (v * (h + l + c) / 3).cumsum() / v.cumsum()

    return df


def _add_manual(df, c, h, l, v):
    """Numpy fallback for key indicators if `ta` is unavailable."""

    def ema(series, span):
        return series.ewm(span=span, adjust=False).mean()

    def rsi(series, period=14):
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs    = gain / loss
        return 100 - (100 / (1 + rs))

    df["ema_9"]    = ema(c, 9)
    df["ema_21"]   = ema(c, 21)
    df["ema_50"]   = ema(c, 50)
    df["sma_200"]  = c.rolling(200).mean()
    df["rsi"]      = rsi(c)
    df["atr"]      = (h - l).rolling(14).mean()

    # Simple Bollinger Bands
    mid            = c.rolling(20).mean()
    std            = c.rolling(20).std()
    df["bb_upper"] = mid + 2 * std
    df["bb_lower"] = mid - 2 * std
    df["bb_mid"]   = mid
    df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    return df


def make_labels(df: pd.DataFrame, lookahead: int = 3, threshold: float = 0.01) -> pd.Series:
    """
    Create classification labels for supervised learning.

    Logic:
        Look `lookahead` candles ahead. If price rises by > threshold → BUY (1)
        If price falls by > threshold → SELL (-1), else HOLD (0)

    Parameters
    ----------
    df        : Feature-engineered DataFrame
    lookahead : Candles ahead to measure price change
    threshold : Min return to trigger a BUY or SELL label

    Returns
    -------
    pd.Series of labels (-1, 0, 1)
    """
    future_return = df["close"].shift(-lookahead) / df["close"] - 1
    labels = pd.cut(
        future_return,
        bins=[-np.inf, -threshold, threshold, np.inf],
        labels=[-1, 0, 1],
    ).astype(float)
    return labels.dropna()


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return only the feature columns (exclude OHLCV raw columns and labels)."""
    exclude = {"open", "high", "low", "close", "volume", "label"}
    return [c for c in df.columns if c not in exclude]
