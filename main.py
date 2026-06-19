"""
Crypto Trader — Entry Point
===========================
Usage:
    python main.py train           # Train ensemble model on one pair
    python main.py backtest        # Backtest on historical data + print analytics
    python main.py run             # Start single-pair bot (blocking)
    python main.py multi           # Start multi-pair bot (blocking)
    python main.py dashboard       # Launch Streamlit dashboard
    python main.py validate        # Config check only
    python main.py notify-test     # Test Telegram/email notifications
"""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import get_logger
from config import settings

log = get_logger("main")


def cmd_train():
    from strategies.bot import TradingBot
    bot = TradingBot()
    metrics = bot.train()
    log.info("Done. Metrics: %s", metrics)


def cmd_backtest():
    from data.fetcher import fetch_ohlcv
    from data.features import add_indicators, make_labels, get_feature_columns
    from models.ensemble import EnsembleModel
    from backtesting.backtest import run_backtest
    from backtesting.analytics import analyse, print_report

    log.info("Fetching data…")
    df      = fetch_ohlcv()
    df_feat = add_indicators(df)
    feat_c  = get_feature_columns(df_feat)
    labels  = make_labels(df_feat)

    log.info("Training ensemble…")
    model = EnsembleModel()
    model.train(df_feat[feat_c], labels)

    log.info("Running backtest…")
    signals, confs = model.predict_all(df_feat[feat_c])
    result  = run_backtest(df_feat, signals, confs)
    metrics = analyse(result.trades, result.equity_curve)
    print_report(metrics)


def cmd_run():
    from strategies.bot import TradingBot
    bot = TradingBot()
    bot.start()


def cmd_multi():
    """Multi-pair bot — trades BTC, ETH, and SOL simultaneously."""
    from strategies.multi_pair import MultiPairCoordinator
    from apscheduler.schedulers.blocking import BlockingScheduler
    from utils.notifier import notifier

    pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    log.info("Starting multi-pair bot: %s", pairs)

    coord = MultiPairCoordinator(symbols=pairs)
    coord.load_or_train_all()
    coord.tick_all()   # run immediately

    interval = _timeframe_to_seconds(settings.TIMEFRAME)
    sched    = BlockingScheduler()
    sched.add_job(coord.tick_all, "interval", seconds=interval)

    # Daily summary at midnight
    def _daily_summary():
        s = coord.trader.summary()
        notifier.daily_summary(s["balance"], s["total_pnl"], s["total_trades"], s["win_rate"])

    sched.add_job(_daily_summary, "cron", hour=0, minute=0)

    log.info("Multi-pair scheduler started. Tick every %ds", interval)
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Multi-pair bot stopped")


def cmd_dashboard():
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run(["streamlit", "run", str(dashboard_path)], check=True)


def cmd_validate():
    from utils.validator import validate
    ok = validate()
    sys.exit(0 if ok else 1)


def cmd_notify_test():
    from utils.notifier import notifier
    result = notifier.test()
    print(f"Telegram: {'✅ sent' if result['telegram'] else '❌ failed (check .env)'}")
    print(f"Email:    {'✅ sent' if result['email']    else '❌ failed (check .env)'}")


def _timeframe_to_seconds(tf: str) -> int:
    units = {"m": 60, "h": 3600, "d": 86400}
    for suffix, mult in units.items():
        if tf.endswith(suffix):
            return int(tf[:-1]) * mult
    return 3600


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "dashboard"
    commands = {
        "train":        cmd_train,
        "backtest":     cmd_backtest,
        "run":          cmd_run,
        "multi":        cmd_multi,
        "dashboard":    cmd_dashboard,
        "validate":     cmd_validate,
        "notify-test":  cmd_notify_test,
    }

    if command not in commands:
        print(f"Unknown command: '{command}'")
        print(f"Available: {', '.join(commands)}")
        sys.exit(1)

    log.info("Command: %s | Exchange: %s | Pair: %s | Timeframe: %s | Paper: %s",
             command, settings.DEFAULT_EXCHANGE, settings.TRADE_PAIR,
             settings.TIMEFRAME, settings.PAPER_TRADING)

    from utils.validator import validate, validate_or_exit
    if command in ("run", "train", "multi"):
        validate_or_exit()
    elif command not in ("validate", "notify-test"):
        validate()

    commands[command]()
