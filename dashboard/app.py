"""
Crypto Trader Dashboard  (v2)
=============================
Run with:  streamlit run dashboard/app.py

Tabs:
  📈 Live        — price chart, current signal, indicators
  🌍 Sentiment   — Fear & Greed, global market, trending
  🤖 Model       — ensemble breakdown, feature importance
  📊 Backtest    — equity curve, trades, full analytics
  💼 Portfolio   — paper trading state, open positions
  📓 Journal     — persistent trade log with stats
  ⚙️  Risk        — risk manager status and controls
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from config import settings
from data.fetcher import fetch_ohlcv
from data.features import add_indicators, make_labels, get_feature_columns
from data.sentiment import (get_fear_greed, get_current_fear_greed,
                            get_global_market_data, get_trending_coins)
from models.ensemble import EnsembleModel
from execution.trader import PaperTrader
from execution.risk_manager import RiskManager
from backtesting.backtest import run_backtest, generate_predictions_from_model
from backtesting.analytics import analyse
from utils.journal import journal
from utils.notifier import notifier

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Crypto Trader",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d0d1a; }
[data-testid="stSidebar"]          { background: #12122a; }
.signal-BUY  { color: #00e676; font-size: 2em; font-weight: 900; }
.signal-SELL { color: #ff1744; font-size: 2em; font-weight: 900; }
.signal-HOLD { color: #ffd600; font-size: 2em; font-weight: 900; }
.halted-banner {
    background: #b71c1c; color: white; padding: 12px;
    border-radius: 8px; font-weight: bold; font-size: 1.1em;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("₿ AI Crypto Trader")
st.sidebar.divider()

symbol    = st.sidebar.text_input("Symbol",    value=settings.TRADE_PAIR)
timeframe = st.sidebar.selectbox("Timeframe", ["1m","5m","15m","1h","4h","1d"], index=3)
exchange  = st.sidebar.selectbox("Exchange",  ["binance","coinbase","kraken"], index=0)
n_candles = st.sidebar.slider("Candles", 100, 1000, 500, step=50)
st.sidebar.divider()
st.sidebar.markdown(f"**Mode:** {'🟡 PAPER' if settings.PAPER_TRADING else '🔴 LIVE'}")
auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)")

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "model": None, "trader": PaperTrader(1000.0),
    "risk_mgr": RiskManager(1000.0), "df_feat": None,
    "bt_result": None, "bt_metrics": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

def _get_model():
    if st.session_state.model is None:
        m = EnsembleModel.load_latest()
        if m:
            st.session_state.model = m
    return st.session_state.model

# ══════════════════════════════════════════════════════════════════════════════
st.title("₿ AI Crypto Trader")
tabs = st.tabs(["📈 Live","🌍 Sentiment","🤖 Model","📊 Backtest","💼 Portfolio","📓 Journal","⚙️ Risk"])

# ── TAB 1: LIVE ───────────────────────────────────────────────────────────────
with tabs[0]:
    c1, c2 = st.columns(2)
    fetch_btn = c1.button("🔄 Fetch Data",       use_container_width=True)
    train_btn = c2.button("🧠 Train Ensemble",   use_container_width=True)

    if fetch_btn:
        with st.spinner(f"Fetching {n_candles} {timeframe} candles from {exchange}…"):
            try:
                df = fetch_ohlcv(symbol, timeframe, n_candles, exchange, use_cache=False)
                st.session_state.df_feat = add_indicators(df)
                st.success(f"✅ {len(df)} candles  |  Latest: ${df['close'].iloc[-1]:,.2f}")
            except Exception as e:
                st.error(f"Fetch failed: {e}")

    if train_btn:
        df_feat = st.session_state.df_feat
        if df_feat is None:
            st.warning("Fetch data first.")
        else:
            with st.spinner("Training ensemble (XGBoost + RandomForest + GradientBoosting)…"):
                try:
                    feat_cols = get_feature_columns(df_feat)
                    labels    = make_labels(df_feat)
                    model     = EnsembleModel()
                    metrics   = model.train(df_feat[feat_cols], labels)
                    model.save()
                    st.session_state.model = model
                    st.success(
                        f"✅ Trained | CV Accuracy: {metrics['cv_accuracy']:.2%} | "
                        f"{metrics['n_models']} models | {metrics['n_samples']:,} samples"
                    )
                except Exception as e:
                    st.error(f"Training failed: {e}")

    df_feat = st.session_state.df_feat
    model   = _get_model()

    if df_feat is not None and model is not None:
        feat_cols = get_feature_columns(df_feat)
        try:
            signal, conf, probs = model.predict_with_gate(df_feat[feat_cols])
        except Exception:
            signal, conf, probs = "HOLD", 0.0, {}

        price = df_feat["close"].iloc[-1]
        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Price",      f"${price:,.2f}")
        m2.metric("24h High",   f"${df_feat['high'].tail(24).max():,.2f}")
        m3.metric("24h Low",    f"${df_feat['low'].tail(24).min():,.2f}")
        m4.metric("Confidence", f"{conf:.1%}")
        m5.metric("RSI",        f"{df_feat['rsi'].iloc[-1]:.1f}" if "rsi" in df_feat else "—")

        st.markdown(f"<div class='signal-{signal}'>▶ {signal}</div>", unsafe_allow_html=True)

        if probs:
            prob_df = pd.DataFrame([{"Signal": k, "Probability": v} for k,v in probs.items()])
            colors  = {"BUY":"#00e676","HOLD":"#ffd600","SELL":"#ff1744"}
            fig_pb  = px.bar(prob_df, x="Signal", y="Probability", color="Signal",
                             color_discrete_map=colors, title="Ensemble Signal Probabilities")
            fig_pb.update_layout(template="plotly_dark", height=200, showlegend=False,
                                 margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_pb, use_container_width=True)

        try:
            members = model.member_predictions(df_feat[feat_cols])
            if not members.empty:
                st.caption("Individual model votes")
                st.dataframe(members, use_container_width=True, hide_index=True)
        except Exception:
            pass

        st.divider()

    if df_feat is not None:
        # Candlestick
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df_feat.index, open=df_feat["open"], high=df_feat["high"],
            low=df_feat["low"], close=df_feat["close"], name="Price",
            increasing_line_color="#00e676", decreasing_line_color="#ff1744",
        ))
        for col, color, dash in [("ema_21","#29b6f6","solid"),("ema_50","#ff9800","dot"),
                                   ("bb_upper","#7e57c2","dashdot"),("bb_lower","#7e57c2","dashdot")]:
            if col in df_feat.columns:
                fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat[col],
                                         name=col, line=dict(color=color,width=1,dash=dash)))
        fig.update_layout(template="plotly_dark", height=460,
                          xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

        sc1, sc2 = st.columns(2)
        with sc1:
            if "rsi" in df_feat.columns:
                fig_r = go.Figure()
                fig_r.add_trace(go.Scatter(x=df_feat.index, y=df_feat["rsi"],
                                           line=dict(color="#ce93d8"), name="RSI"))
                fig_r.add_hline(y=70, line_dash="dot", line_color="#ff1744")
                fig_r.add_hline(y=30, line_dash="dot", line_color="#00e676")
                fig_r.update_layout(template="plotly_dark", height=200, title="RSI",
                                    margin=dict(l=0,r=0,t=30,b=0))
                st.plotly_chart(fig_r, use_container_width=True)
        with sc2:
            if "macd" in df_feat.columns:
                fig_m = go.Figure()
                fig_m.add_trace(go.Scatter(x=df_feat.index,y=df_feat["macd"],
                                           name="MACD",line=dict(color="#00bcd4")))
                fig_m.add_trace(go.Scatter(x=df_feat.index,y=df_feat["macd_sig"],
                                           name="Signal",line=dict(color="#ff9800")))
                fig_m.add_trace(go.Bar(x=df_feat.index,y=df_feat["macd_diff"],
                                       name="Histogram",marker_color="#7e57c2"))
                fig_m.update_layout(template="plotly_dark", height=200, title="MACD",
                                    margin=dict(l=0,r=0,t=30,b=0))
                st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.info("👆 Click **Fetch Data** to get started, then **Train Ensemble** for signals.")

# ── TAB 2: SENTIMENT ──────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("🌍 Market Sentiment")
    if st.button("🔄 Refresh"):
        st.cache_data.clear()
    try:
        fg      = get_current_fear_greed()
        glob    = get_global_market_data()
        trending= get_trending_coins()
        fg_hist = get_fear_greed(30)

        fval = fg.get("value", 50)
        gc1,gc2,gc3 = st.columns(3)
        gc1.metric("Fear & Greed",     f"{fval} — {fg.get('classification','?')}")
        gc1.metric("Sentiment Signal", fg.get("signal","HOLD"))
        gc2.metric("Market Cap",       f"${glob.get('total_market_cap_usd',0)/1e12:.2f}T")
        gc2.metric("24h Change",       f"{glob.get('market_cap_change_24h',0):+.2f}%")
        gc3.metric("BTC Dominance",    f"{glob.get('btc_dominance_pct',0):.1f}%")
        gc3.metric("ETH Dominance",    f"{glob.get('eth_dominance_pct',0):.1f}%")

        if not fg_hist.empty:
            fcolor = "#ff1744" if fval<25 else "#ff9800" if fval<50 else "#ffd600" if fval<75 else "#00e676"
            fig_fg = go.Figure()
            fig_fg.add_trace(go.Scatter(x=fg_hist["timestamp"], y=fg_hist["value"],
                                        fill="tozeroy", name="Fear & Greed",
                                        line=dict(color=fcolor),
                                        fillcolor="rgba(100,100,200,0.2)"))
            fig_fg.add_hline(y=25,line_dash="dot",line_color="#ff1744",annotation_text="Extreme Fear")
            fig_fg.add_hline(y=75,line_dash="dot",line_color="#00e676",annotation_text="Extreme Greed")
            fig_fg.update_layout(template="plotly_dark", height=280, title="30-Day Fear & Greed",
                                 yaxis=dict(range=[0,100]), margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_fg, use_container_width=True)

        if trending:
            st.subheader("🔥 Trending Coins")
            st.dataframe(pd.DataFrame(trending), use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Sentiment unavailable: {e}")
        st.info("Requires internet access to alternative.me and CoinGecko.")

# ── TAB 3: MODEL ──────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("🤖 Ensemble Model")
    model = _get_model()
    if model:
        mc1,mc2 = st.columns(2)
        mc1.success(f"Trained at: {model.trained_at}")
        mc2.info(f"Features: {len(model.feature_cols)}")
        imp = model.feature_importance(20)
        if not imp.empty:
            fig_i = px.bar(imp, x="importance", y="feature", orientation="h",
                           color="importance", color_continuous_scale="plasma",
                           title="Top 20 Feature Importances (avg across ensemble)")
            fig_i.update_layout(template="plotly_dark", height=520, margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig_i, use_container_width=True)
        st.subheader("Feature List")
        st.code("\n".join(model.feature_cols))
    else:
        st.info("No trained model. Go to Live tab → Train Ensemble.")

# ── TAB 4: BACKTEST ───────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("📊 Backtest")
    bc1,bc2 = st.columns(2)
    start_bal = bc1.number_input("Starting Balance (USDT)", value=1000.0, step=100.0)
    fee_pct   = bc2.number_input("Fee %", value=0.1, step=0.05, format="%.2f") / 100

    if st.button("▶ Run Backtest", use_container_width=True):
        model   = _get_model()
        df_feat = st.session_state.df_feat
        if model is None or df_feat is None:
            st.warning("Fetch data and train a model first.")
        else:
            with st.spinner("Simulating on historical data…"):
                try:
                    feat_cols = get_feature_columns(df_feat)
                    signals, confs = model.predict_all(df_feat[feat_cols])
                    result  = run_backtest(df_feat, signals, confs,
                                          starting_balance=start_bal, fee_pct=fee_pct)
                    metrics = analyse(result.trades, result.equity_curve, start_bal)
                    st.session_state.bt_result  = result
                    st.session_state.bt_metrics = metrics
                except Exception as e:
                    st.error(f"Backtest error: {e}")

    result  = st.session_state.bt_result
    metrics = st.session_state.bt_metrics

    if result and metrics and "error" not in metrics:
        bm1,bm2,bm3,bm4,bm5,bm6 = st.columns(6)
        bm1.metric("Final Balance",   f"${metrics['final_balance']:,.2f}")
        bm2.metric("Total Return",    f"{metrics['total_return_pct']:+.2f}%")
        bm3.metric("Win Rate",        f"{metrics['win_rate_pct']:.1f}%")
        bm4.metric("Max Drawdown",    f"{metrics['max_drawdown_pct']:.2f}%")
        bm5.metric("Sharpe",          f"{metrics['sharpe_ratio']:.3f}")
        bm6.metric("Profit Factor",   f"{metrics['profit_factor']:.2f}")

        bm7,bm8,bm9,bm10 = st.columns(4)
        bm7.metric("Total Trades",    metrics["total_trades"])
        bm8.metric("Sortino",         f"{metrics['sortino_ratio']:.3f}")
        bm9.metric("Calmar",          f"{metrics['calmar_ratio']:.3f}")
        bm10.metric("Expectancy",     f"${metrics['expectancy']:+.4f}")

        if not result.equity_curve.empty:
            df_feat_bt = st.session_state.df_feat
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(x=result.equity_curve.index, y=result.equity_curve,
                                        fill="tozeroy", name="Strategy",
                                        line=dict(color="#00e676",width=2),
                                        fillcolor="rgba(0,230,118,0.08)"))
            if df_feat_bt is not None:
                try:
                    aligned = df_feat_bt.loc[result.equity_curve.index, "close"]
                    bh = aligned / aligned.iloc[0] * start_bal
                    fig_eq.add_trace(go.Scatter(x=bh.index, y=bh, name="Buy & Hold",
                                                line=dict(color="#78909c",width=1.5,dash="dot")))
                except Exception:
                    pass
            fig_eq.update_layout(template="plotly_dark", height=320,
                                 title="Equity Curve vs Buy & Hold",
                                 margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig_eq, use_container_width=True)

            dd = (result.equity_curve - result.equity_curve.cummax()) / result.equity_curve.cummax() * 100
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy",
                                        line=dict(color="#ff1744"),
                                        fillcolor="rgba(255,23,68,0.15)", name="Drawdown"))
            fig_dd.update_layout(template="plotly_dark", height=200, title="Drawdown %",
                                 margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_dd, use_container_width=True)

        if "monthly_returns" in metrics and metrics["monthly_returns"]:
            months = list(metrics["monthly_returns"].keys())
            values = list(metrics["monthly_returns"].values())
            fig_mr = go.Figure(go.Bar(x=months, y=values,
                               marker_color=["#00e676" if v>=0 else "#ff1744" for v in values]))
            fig_mr.update_layout(template="plotly_dark", height=240, title="Monthly Returns %",
                                 margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_mr, use_container_width=True)

        if not result.trades.empty:
            st.subheader("Trade Log")
            st.dataframe(result.trades, use_container_width=True, hide_index=True)

# ── TAB 5: PORTFOLIO ──────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("💼 Paper Trading Portfolio")
    trader: PaperTrader = st.session_state.trader
    s = trader.summary()
    pm1,pm2,pm3,pm4,pm5 = st.columns(5)
    pm1.metric("Balance",     f"${s['balance']:,.2f}")
    pm2.metric("Total PnL",   f"${s['total_pnl']:+,.2f}")
    pm3.metric("Win Rate",    f"{s['win_rate']}%")
    pm4.metric("Trades",      s["total_trades"])
    pm5.metric("Open",        s["open_positions"])

    if trader.open_positions:
        st.subheader("Open Positions")
        df_feat = st.session_state.df_feat
        rows = []
        for p in trader.open_positions:
            cur = df_feat["close"].iloc[-1] if df_feat is not None else p.entry_price
            upnl = (cur - p.entry_price) * p.qty
            rows.append({"ID":p.id[:8],"Symbol":p.symbol,"Entry":f"${p.entry_price:,.4f}",
                         "Current":f"${cur:,.4f}","SL":f"${p.stop_loss:,.4f}",
                         "TP":f"${p.take_profit:,.4f}","Qty":round(p.qty,6),
                         "Unrealised PnL":f"${upnl:+.4f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if trader.trade_log:
        st.subheader("Trade History")
        log_df = pd.DataFrame(trader.trade_log)
        if "pnl" in log_df.columns:
            pnl_vals = pd.to_numeric(log_df["pnl"], errors="coerce").dropna()
            if len(pnl_vals):
                fig_p = go.Figure(go.Bar(x=list(range(len(pnl_vals))), y=pnl_vals,
                                         marker_color=["#00e676" if v>=0 else "#ff1744" for v in pnl_vals]))
                fig_p.update_layout(template="plotly_dark", height=220, title="PnL per Trade",
                                    margin=dict(l=0,r=0,t=30,b=0))
                st.plotly_chart(fig_p, use_container_width=True)
        st.dataframe(log_df, use_container_width=True, hide_index=True)

# ── TAB 6: JOURNAL ────────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("📓 Trade Journal")
    js = journal.summary()
    jm1,jm2,jm3,jm4,jm5 = st.columns(5)
    jm1.metric("Total Trades",  js["total_trades"])
    jm2.metric("Win Rate",      f"{js['win_rate']}%")
    jm3.metric("Total PnL",     f"${js['total_pnl']:+.4f}")
    jm4.metric("Profit Factor", f"{js['profit_factor']:.3f}")
    jm5.metric("Today PnL",     f"${js['today_pnl']:+.4f}")

    jc1,jc2 = st.columns(2)
    with jc1:
        st.subheader("By Symbol")
        by_sym = journal.by_symbol()
        if not by_sym.empty:
            st.dataframe(by_sym, use_container_width=True, hide_index=True)
        else:
            st.info("No closed trades yet.")
    with jc2:
        st.subheader("Open Trades")
        open_t = journal.open_trades()
        if not open_t.empty:
            st.dataframe(open_t[["trade_id","symbol","side","entry_price","opened_at"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("No open trades in journal.")

    st.subheader("Full Journal")
    full = journal.load()
    if not full.empty:
        st.dataframe(full.sort_values("opened_at", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Journal CSV",
            data=full.to_csv(index=False),
            file_name=f"trade_journal_{datetime.now():%Y%m%d}.csv",
            mime="text/csv",
        )
    else:
        st.info("Journal is empty — trades will appear here once the bot starts trading.")

# ── TAB 7: RISK ───────────────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("⚙️ Risk Manager")
    risk_mgr: RiskManager = st.session_state.risk_mgr
    trader   = st.session_state.trader
    cur_bal  = trader.balance if hasattr(trader, "balance") else 1000.0
    status   = risk_mgr.status(cur_bal)

    if status["halted"]:
        st.markdown("<div class='halted-banner'>🚨 TRADING HALTED — Risk limit breached</div>",
                    unsafe_allow_html=True)
        if st.button("⚠️ Reset Halt (use with caution)"):
            risk_mgr.reset_halt()
            st.success("Halt reset.")
            st.rerun()

    rm1,rm2,rm3,rm4 = st.columns(4)
    rm1.metric("Status",       "🔴 HALTED" if status["halted"] else "🟢 Active")
    rm2.metric("Daily PnL",    f"{status['daily_pnl_pct']:+.2f}%")
    rm3.metric("Drawdown",     f"{status['drawdown_pct']:.2f}%")
    rm4.metric("Peak Balance", f"${status['peak_balance']:,.2f}")

    st.subheader("Risk Limits")
    rl1,rl2,rl3,rl4 = st.columns(4)
    rl1.metric("Daily Loss Limit",   "5%")
    rl2.metric("Max Drawdown",       "15%")
    rl3.metric("Stop Loss / Trade",  f"{settings.STOP_LOSS_PCT:.1%}")
    rl4.metric("Take Profit Target", f"{settings.TAKE_PROFIT_PCT:.1%}")
    rl5,rl6 = st.columns(2)
    rl5.metric("Min Confidence",     f"{settings.MIN_CONFIDENCE:.0%}")
    rl6.metric("Max Position",       f"${settings.MAX_POSITION_SIZE}")

    if status["active_cooldowns"]:
        st.subheader("Active Cooldowns")
        for sym, until in status["active_cooldowns"].items():
            st.warning(f"⏳ {sym} — cooldown until {until}")

    events = risk_mgr.event_log[-20:]
    if events:
        st.subheader("Recent Events")
        ev_df = pd.DataFrame([{
            "Time":   e.timestamp.strftime("%H:%M:%S"),
            "Symbol": e.symbol, "Type": e.event_type,
            "Status": "❌ Blocked" if e.blocked else "✅ Approved",
            "Reason": e.reason,
        } for e in reversed(events)])
        st.dataframe(ev_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🔔 Notifications")
    import os
    nc1,nc2 = st.columns(2)
    tg_ok = bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
    em_ok = bool(os.getenv("NOTIFY_EMAIL_FROM"))
    nc1.metric("Telegram", "✅ Configured" if tg_ok else "⚠️ Not set")
    nc2.metric("Email",    "✅ Configured" if em_ok else "⚠️ Not set")
    if st.button("📨 Send Test Notification"):
        result = notifier.test()
        st.info(f"Telegram: {'✅' if result['telegram'] else '❌'} | "
                f"Email: {'✅' if result['email'] else '❌'}")

# ── Auto-refresh ──────────────────────────────────────────────────────────────
if auto_refresh:
    import time
    time.sleep(60)
    st.rerun()
