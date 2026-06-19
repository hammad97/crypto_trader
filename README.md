# ₿ AI Crypto Trader

A production-ready AI-powered crypto trading bot in Python.  
Supports Binance, Coinbase, Kraken and 100+ other exchanges via `ccxt`.

---

## 📁 Project Structure

```
crypto_trader/
├── config/
│   └── settings.py          Config loader — reads .env
├── data/
│   ├── fetcher.py            OHLCV data from any exchange (with caching)
│   ├── features.py           30+ technical indicators (RSI, MACD, Bollinger…)
│   └── sentiment.py          Fear & Greed index, CoinGecko market data
├── models/
│   ├── ensemble.py           XGBoost + RF + GradientBoosting soft-voting ensemble
│   └── ml_model.py           Single XGBoost model (simpler alternative)
├── execution/
│   ├── trader.py             PaperTrader + LiveTrader (ccxt)
│   └── risk_manager.py       Daily loss limits, drawdown breaker, Kelly sizing
├── strategies/
│   ├── bot.py                Single-pair trading loop with scheduler
│   └── multi_pair.py         Multi-pair coordinator (parallel execution)
├── backtesting/
│   ├── backtest.py           Historical simulation with fees & SL/TP
│   └── analytics.py          Sharpe, Sortino, Calmar, drawdown, monthly returns
├── dashboard/
│   └── app.py                Streamlit UI (7 tabs)
├── utils/
│   ├── logger.py             Coloured file+console logging
│   ├── journal.py            Persistent CSV trade journal
│   ├── notifier.py           Telegram + Email alerts
│   └── validator.py          Startup config checks
├── main.py                   CLI entry point
├── requirements.txt
└── .env.example              → copy to .env and fill in your keys
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your .env
```bash
cp .env.example .env
# Edit .env — add API keys, choose pair and timeframe
# Leave PAPER_TRADING=true until you're confident!
```

### 3. Validate your config
```bash
python main.py validate
```

### 4. Launch the dashboard
```bash
python main.py dashboard
# Opens at http://localhost:8501
```

---

## 🖥️ Dashboard (7 Tabs)

| Tab | What you get |
|-----|---|
| 📈 **Live** | Candlestick + EMA/BB overlay, RSI, MACD, real-time signal + confidence |
| 🌍 **Sentiment** | Fear & Greed history chart, BTC dominance, trending coins |
| 🤖 **Model** | Ensemble feature importances, per-model vote breakdown |
| 📊 **Backtest** | Equity curve vs buy-and-hold, drawdown, monthly returns heatmap, trade log |
| 💼 **Portfolio** | Live paper balance, open positions with unrealised PnL, trade history |
| 📓 **Journal** | Persistent trade log (survives restarts), stats by symbol, CSV download |
| ⚙️ **Risk** | Risk manager status, circuit breaker controls, notification test |

---

## ⌨️ CLI Commands

```bash
python main.py train          # Train ensemble model
python main.py backtest       # Backtest + print full analytics report
python main.py run            # Run single-pair bot (blocking)
python main.py multi          # Run multi-pair bot: BTC + ETH + SOL
python main.py dashboard      # Streamlit dashboard
python main.py validate       # Config check (exits 1 on critical failure)
python main.py notify-test    # Send test Telegram/email message
```

---

## ⚙️ How It Works

```
Every N minutes (your TIMEFRAME):
  1.  Fetch latest OHLCV candles from exchange (cached)
  2.  Compute 30+ indicators: RSI, MACD, Bollinger Bands, ATR, OBV…
  3.  Ensemble model (XGBoost + RandomForest + GradientBoosting) predicts
      BUY / HOLD / SELL + confidence score
  4.  Risk Manager checks: daily loss limit, drawdown limit, cooldowns,
      confidence gate → approves/blocks the trade
  5.  If approved: open position with stop-loss & take-profit
  6.  On every tick: check SL/TP exits on open positions
  7.  Journal records every open/close to CSV
  8.  Telegram/Email alerts on trades, halts, errors
  9.  Model retrains every MODEL_RETRAIN_HOURS hours automatically
```

---

## 🛡️ Risk Management

| Control | Default | Setting |
|---|---|---|
| Daily loss limit | 5% | `DAILY_LOSS_LIMIT_PCT` in risk_manager.py |
| Max drawdown circuit breaker | 15% | `MAX_DRAWDOWN_PCT` |
| Stop loss per trade | 3% | `STOP_LOSS_PCT` in .env |
| Take profit per trade | 6% | `TAKE_PROFIT_PCT` in .env |
| Min model confidence | 65% | `MIN_CONFIDENCE` in .env |
| Max position size | $100 USDT | `MAX_POSITION_SIZE` in .env |
| Cooldown after stop-loss | 30 min | `COOLDOWN_AFTER_SL_MIN` |
| Position sizing | Quarter-Kelly | `KELLY_FRACTION` |

---

## 🔑 Getting API Keys

### Binance
1. https://www.binance.com/en/my/settings/api-management
2. Enable "Spot & Margin Trading"
3. For testing: https://testnet.binance.vision (set `BINANCE_SANDBOX=true`)

### Coinbase Advanced Trade
1. https://www.coinbase.com/settings/api
2. Enable "Trade" permission
3. Sandbox: set `COINBASE_SANDBOX=true`

### Telegram Alerts (free, highly recommended)
1. Message **@BotFather** → `/newbot` → copy the token
2. Start a chat with your new bot
3. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` → find `chat_id`
4. Add both to `.env`

---

## 🧩 Extending the Bot

**New indicator** → `data/features.py` → add in `_add_with_ta()`

**New ML model** → swap into `models/ensemble.py` `_build_estimators()`

**New exchange** → already supported — just set `DEFAULT_EXCHANGE=kraken` in `.env`

**Add sentiment as ML feature** → `data/sentiment.py` `sentiment_to_feature()` returns
a dict you can `.merge()` into the feature DataFrame in `features.py`

**New trading pair** → set `TRADE_PAIR=ETH/USDT` in `.env`, or use `multi` command
which runs BTC/USDT + ETH/USDT + SOL/USDT simultaneously

---

## ⚠️ Important Warnings

- **Always start with `PAPER_TRADING=true`** — never risk real money on untested logic
- Past backtest performance does NOT guarantee future results
- Crypto markets are highly volatile — only trade what you can afford to lose
- This is educational software — you are responsible for your own trades
- Do NOT commit your `.env` file to version control (it's in `.gitignore`)

---

## 📦 Requirements

```
ccxt              Exchange connectivity (100+ exchanges)
pandas / numpy    Data manipulation
ta                Technical indicators
scikit-learn      ML models
xgboost           Gradient boosting classifier
streamlit         Dashboard UI
plotly            Charts
apscheduler       Scheduling
python-dotenv     .env loading
requests          HTTP (sentiment APIs)
colorlog          Coloured logging
```
