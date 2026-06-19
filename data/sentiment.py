"""
Sentiment Module
================
Fetches external market sentiment signals to supplement technical analysis.

Sources:
  1. Fear & Greed Index (alternative.me) — free, no key needed
  2. CoinGecko trending coins — free, no key needed
  3. Basic news headline scraping via CoinGecko

These signals become additional features for the ML model,
or can be used as a pre-filter (e.g. don't go long when Fear=10).
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Optional

import requests
import pandas as pd

from utils.logger import get_logger

log = get_logger(__name__)

_CACHE: dict[str, tuple[datetime, object]] = {}
_CACHE_TTL_MINUTES = 60


def _cached(key: str, fetch_fn, ttl_minutes: int = _CACHE_TTL_MINUTES):
    """Simple in-memory cache wrapper."""
    if key in _CACHE:
        cached_at, data = _CACHE[key]
        if datetime.now() - cached_at < timedelta(minutes=ttl_minutes):
            return data
    data = fetch_fn()
    _CACHE[key] = (datetime.now(), data)
    return data


# ── Fear & Greed Index ────────────────────────────────────────────────────────

def get_fear_greed(limit: int = 30) -> pd.DataFrame:
    """
    Fetch the Crypto Fear & Greed Index history.
    Returns DataFrame with columns: timestamp, value, classification

    Value:  0–24  = Extreme Fear
            25–49 = Fear
            50    = Neutral
            51–74 = Greed
            75–100= Extreme Greed
    """
    def _fetch():
        url  = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()["data"]
        df   = pd.DataFrame(data)
        df["timestamp"]      = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
        df["value"]          = df["value"].astype(int)
        df["classification"] = df["value_classification"]
        return df[["timestamp", "value", "classification"]].sort_values("timestamp")

    try:
        return _cached("fear_greed", _fetch)
    except Exception as e:
        log.warning("Fear & Greed fetch failed: %s", e)
        return pd.DataFrame(columns=["timestamp", "value", "classification"])


def get_current_fear_greed() -> dict:
    """Return today's Fear & Greed reading as a dict."""
    df = get_fear_greed(limit=1)
    if df.empty:
        return {"value": 50, "classification": "Neutral", "signal": "HOLD"}
    row   = df.iloc[-1]
    value = int(row["value"])
    # Derive a trading signal bias from sentiment
    if value <= 20:
        signal = "STRONG_BUY"    # extreme fear = buying opportunity
    elif value <= 40:
        signal = "BUY"
    elif value <= 60:
        signal = "HOLD"
    elif value <= 80:
        signal = "SELL"
    else:
        signal = "STRONG_SELL"   # extreme greed = caution

    return {
        "value":          value,
        "classification": row["classification"],
        "signal":         signal,
        "timestamp":      row["timestamp"].isoformat(),
    }


# ── CoinGecko Market Data ─────────────────────────────────────────────────────

def get_global_market_data() -> dict:
    """
    Fetch global crypto market stats from CoinGecko.
    Returns: total_market_cap_usd, btc_dominance, market_cap_change_24h, etc.
    """
    def _fetch():
        url  = "https://api.coingecko.com/api/v3/global"
        resp = requests.get(url, timeout=10, headers={"accept": "application/json"})
        resp.raise_for_status()
        d = resp.json()["data"]
        return {
            "total_market_cap_usd":    d["total_market_cap"].get("usd", 0),
            "total_volume_24h_usd":    d["total_volume"].get("usd", 0),
            "btc_dominance_pct":       round(d["market_cap_percentage"].get("btc", 0), 1),
            "eth_dominance_pct":       round(d["market_cap_percentage"].get("eth", 0), 1),
            "market_cap_change_24h":   round(d.get("market_cap_change_percentage_24h_usd", 0), 2),
            "active_cryptocurrencies": d.get("active_cryptocurrencies", 0),
        }

    try:
        return _cached("global_market", _fetch, ttl_minutes=15)
    except Exception as e:
        log.warning("CoinGecko global fetch failed: %s", e)
        return {}


def get_trending_coins() -> list[dict]:
    """Return top 7 trending coins from CoinGecko."""
    def _fetch():
        url  = "https://api.coingecko.com/api/v3/search/trending"
        resp = requests.get(url, timeout=10, headers={"accept": "application/json"})
        resp.raise_for_status()
        coins = resp.json().get("coins", [])
        return [
            {
                "name":   c["item"]["name"],
                "symbol": c["item"]["symbol"],
                "rank":   c["item"]["market_cap_rank"],
                "price_btc": c["item"].get("price_btc", 0),
            }
            for c in coins[:7]
        ]

    try:
        return _cached("trending", _fetch, ttl_minutes=30)
    except Exception as e:
        log.warning("CoinGecko trending fetch failed: %s", e)
        return []


def get_coin_market_data(coin_id: str = "bitcoin") -> dict:
    """
    Fetch detailed market data for a specific coin.
    coin_id examples: 'bitcoin', 'ethereum', 'solana'
    """
    def _fetch():
        url  = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
        params = {"localization": "false", "tickers": "false",
                  "community_data": "true", "developer_data": "false"}
        resp = requests.get(url, timeout=10, params=params,
                            headers={"accept": "application/json"})
        resp.raise_for_status()
        d  = resp.json()
        md = d.get("market_data", {})
        cd = d.get("community_data", {})
        return {
            "name":                  d.get("name"),
            "symbol":                d.get("symbol", "").upper(),
            "current_price_usd":     md.get("current_price", {}).get("usd", 0),
            "market_cap_usd":        md.get("market_cap", {}).get("usd", 0),
            "price_change_24h_pct":  round(md.get("price_change_percentage_24h", 0), 2),
            "price_change_7d_pct":   round(md.get("price_change_percentage_7d", 0), 2),
            "ath_usd":               md.get("ath", {}).get("usd", 0),
            "ath_change_pct":        round(md.get("ath_change_percentage", {}).get("usd", 0), 1),
            "reddit_subscribers":    cd.get("reddit_subscribers", 0),
            "twitter_followers":     cd.get("twitter_followers", 0),
            "sentiment_up_pct":      round(d.get("sentiment_votes_up_percentage", 50), 1),
            "sentiment_down_pct":    round(d.get("sentiment_votes_down_percentage", 50), 1),
        }

    try:
        return _cached(f"coin_{coin_id}", _fetch, ttl_minutes=10)
    except Exception as e:
        log.warning("CoinGecko coin data fetch failed for %s: %s", coin_id, e)
        return {}


def sentiment_to_feature(symbol: str = "BTC/USDT") -> dict:
    """
    Aggregate all sentiment signals into a single feature dict
    suitable for appending to the ML feature set.
    """
    fg   = get_current_fear_greed()
    glob = get_global_market_data()

    # Map symbol to coingecko id
    coin_map = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana",
                "BNB": "binancecoin", "XRP": "ripple", "ADA": "cardano"}
    base     = symbol.split("/")[0]
    coin_id  = coin_map.get(base, base.lower())
    coin     = get_coin_market_data(coin_id)

    return {
        "fear_greed_value":      fg.get("value", 50),
        "btc_dominance":         glob.get("btc_dominance_pct", 50),
        "market_cap_change_24h": glob.get("market_cap_change_24h", 0),
        "coin_price_change_24h": coin.get("price_change_24h_pct", 0),
        "coin_price_change_7d":  coin.get("price_change_7d_pct", 0),
        "coin_sentiment_up":     coin.get("sentiment_up_pct", 50),
    }
