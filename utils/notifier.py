"""
Notification System
===================
Sends trade alerts and error notifications via:
  - Telegram Bot (recommended — instant, free)
  - Email (SMTP)

Setup (add to .env):
    TELEGRAM_BOT_TOKEN=your_bot_token
    TELEGRAM_CHAT_ID=your_chat_id
    NOTIFY_EMAIL_FROM=you@gmail.com
    NOTIFY_EMAIL_TO=you@gmail.com
    NOTIFY_EMAIL_PASSWORD=app_password
    NOTIFY_EMAIL_SMTP=smtp.gmail.com
    NOTIFY_EMAIL_PORT=587
    NOTIFY_ON_TRADE=true
    NOTIFY_ON_ERROR=true
    NOTIFY_ON_HALT=true
"""

from __future__ import annotations

import os
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Optional

import requests

from utils.logger import get_logger

log = get_logger(__name__)


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)

def _benv(key: str, default: bool = True) -> bool:
    return _env(key, str(default)).lower() in ("true", "1", "yes")


class TelegramNotifier:
    """
    Send messages via a Telegram bot.

    Setup:
    1. Message @BotFather on Telegram → /newbot → copy the token
    2. Start a chat with your bot
    3. Visit https://api.telegram.org/bot<TOKEN>/getUpdates to find your chat_id
    """

    BASE_URL = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self):
        self.token   = _env("TELEGRAM_BOT_TOKEN")
        self.chat_id = _env("TELEGRAM_CHAT_ID")
        self.enabled = bool(self.token and self.chat_id)
        if not self.enabled:
            log.debug("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing)")

    def send(self, message: str, parse_mode: str = "HTML") -> bool:
        if not self.enabled:
            return False
        try:
            resp = requests.post(
                self.BASE_URL.format(token=self.token),
                json={"chat_id": self.chat_id, "text": message, "parse_mode": parse_mode},
                timeout=10,
            )
            if not resp.ok:
                log.warning("Telegram send failed: %s", resp.text)
            return resp.ok
        except Exception as e:
            log.warning("Telegram error: %s", e)
            return False


class EmailNotifier:
    """Send notifications via SMTP email (works with Gmail App Passwords)."""

    def __init__(self):
        self.from_addr = _env("NOTIFY_EMAIL_FROM")
        self.to_addr   = _env("NOTIFY_EMAIL_TO")
        self.password  = _env("NOTIFY_EMAIL_PASSWORD")
        self.smtp_host = _env("NOTIFY_EMAIL_SMTP", "smtp.gmail.com")
        self.smtp_port = int(_env("NOTIFY_EMAIL_PORT", "587"))
        self.enabled   = bool(self.from_addr and self.to_addr and self.password)
        if not self.enabled:
            log.debug("Email not configured (NOTIFY_EMAIL_* variables missing)")

    def send(self, subject: str, body: str) -> bool:
        if not self.enabled:
            return False
        try:
            msg            = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = self.from_addr
            msg["To"]      = self.to_addr
            msg.attach(MIMEText(body, "html"))
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.starttls()
                server.login(self.from_addr, self.password)
                server.sendmail(self.from_addr, self.to_addr, msg.as_string())
            return True
        except Exception as e:
            log.warning("Email send failed: %s", e)
            return False


class Notifier:
    """
    Unified notification hub.
    All send_* methods are non-blocking (fire in background thread).
    """

    def __init__(self):
        self.telegram = TelegramNotifier()
        self.email    = EmailNotifier()
        self._notify_on_trade = _benv("NOTIFY_ON_TRADE", True)
        self._notify_on_error = _benv("NOTIFY_ON_ERROR", True)
        self._notify_on_halt  = _benv("NOTIFY_ON_HALT",  True)

    # ── Trade notifications ───────────────────────────────────────────────────

    def trade_opened(self, symbol: str, side: str, price: float, qty: float,
                     stop_loss: float, take_profit: float, confidence: float):
        if not self._notify_on_trade:
            return
        emoji = "🟢" if side == "long" else "🔴"
        msg = (
            f"{emoji} <b>Trade Opened</b>\n"
            f"Pair: <code>{symbol}</code>\n"
            f"Side: {side.upper()}\n"
            f"Entry: <b>${price:,.4f}</b>\n"
            f"Qty: {qty:.6f}\n"
            f"Stop Loss: ${stop_loss:,.4f}\n"
            f"Take Profit: ${take_profit:,.4f}\n"
            f"Confidence: {confidence:.1%}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self._dispatch(msg, f"Trade Opened — {symbol}", msg)

    def trade_closed(self, symbol: str, entry: float, exit_price: float,
                     pnl: float, reason: str):
        emoji = "💰" if pnl >= 0 else "📉"
        msg = (
            f"{emoji} <b>Trade Closed</b>\n"
            f"Pair: <code>{symbol}</code>\n"
            f"Entry: ${entry:,.4f} → Exit: ${exit_price:,.4f}\n"
            f"PnL: <b>${pnl:+.4f}</b>\n"
            f"Reason: {reason}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self._dispatch(msg, f"Trade Closed {'+' if pnl >= 0 else ''}{pnl:.2f} — {symbol}", msg)

    def model_retrained(self, accuracy: float, n_samples: int):
        msg = (
            f"🧠 <b>Model Retrained</b>\n"
            f"CV Accuracy: {accuracy:.2%}\n"
            f"Samples: {n_samples:,}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self._dispatch(msg, "Model Retrained", msg)

    # ── Risk / error notifications ────────────────────────────────────────────

    def trading_halted(self, reason: str, daily_pnl_pct: float):
        if not self._notify_on_halt:
            return
        msg = (
            f"🚨 <b>TRADING HALTED</b>\n"
            f"Reason: {reason}\n"
            f"Daily PnL: {daily_pnl_pct:+.2f}%\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}\n\n"
            f"<i>Restart the bot or call risk_manager.reset_halt() to resume.</i>"
        )
        self._dispatch(msg, "⚠️ Trading Halted", msg)

    def error_alert(self, error: str, context: str = ""):
        if not self._notify_on_error:
            return
        msg = (
            f"⚠️ <b>Bot Error</b>\n"
            f"Context: {context}\n"
            f"Error: <code>{error[:500]}</code>\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self._dispatch(msg, f"Bot Error — {context}", msg)

    def daily_summary(self, balance: float, pnl: float, trades: int, win_rate: float):
        emoji = "📈" if pnl >= 0 else "📉"
        msg = (
            f"{emoji} <b>Daily Summary</b>\n"
            f"Balance: <b>${balance:,.2f}</b>\n"
            f"Daily PnL: ${pnl:+,.2f}\n"
            f"Trades: {trades}\n"
            f"Win Rate: {win_rate:.1f}%\n"
            f"Date: {datetime.now().strftime('%Y-%m-%d')}"
        )
        self._dispatch(msg, f"Daily Summary — PnL ${pnl:+.2f}", msg)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _dispatch(self, telegram_msg: str, email_subject: str, email_body: str):
        """Fire-and-forget in background thread so it never blocks the bot."""
        def _send():
            self.telegram.send(telegram_msg)
            self.email.send(email_subject, email_body)
        threading.Thread(target=_send, daemon=True).start()

    def test(self):
        """Send a test message to verify configuration."""
        msg = "✅ Crypto Trader connected! Notifications are working."
        ok_tg = self.telegram.send(msg)
        ok_em = self.email.send("Crypto Trader Test", msg)
        log.info("Notification test — Telegram: %s | Email: %s", ok_tg, ok_em)
        return {"telegram": ok_tg, "email": ok_em}


# Singleton
notifier = Notifier()
