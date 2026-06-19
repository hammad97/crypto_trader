"""
ML Model
========
Trains an XGBoost classifier on engineered features to predict
Buy (1) / Hold (0) / Sell (-1) signals.

Includes:
  - Training with walk-forward cross-validation
  - Confidence-gated prediction
  - Model persistence (save / load)
  - Feature importance reporting
"""

from __future__ import annotations

import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report

try:
    from xgboost import XGBClassifier
    _CLASSIFIER = XGBClassifier
    _CLASSIFIER_KWARGS = dict(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    _CLASSIFIER = RandomForestClassifier
    _CLASSIFIER_KWARGS = dict(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)

LABEL_MAP    = {-1: "SELL", 0: "HOLD", 1: "BUY"}
LABEL_OFFSET = 1    # XGBoost requires labels 0, 1, 2 → we store -1,0,1 externally


class CryptoModel:
    """Wrapper around an XGBoost (or RF) classifier for crypto signal prediction."""

    def __init__(self):
        self.model   = None
        self.scaler  = StandardScaler()
        self.feature_cols: list[str] = []
        self.trained_at: datetime | None = None

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame, labels: pd.Series) -> dict:
        """
        Train the model using TimeSeriesSplit cross-validation.

        Parameters
        ----------
        df     : Feature DataFrame (output of features.add_indicators)
        labels : pd.Series of -1 / 0 / 1 labels (from features.make_labels)

        Returns
        -------
        dict with training metrics
        """
        # Align df and labels on common index
        common_idx       = df.index.intersection(labels.index)
        X                = df.loc[common_idx]
        y                = labels.loc[common_idx]
        self.feature_cols = list(X.columns)

        log.info("Training on %d samples, %d features", len(X), len(self.feature_cols))
        log.info("Label distribution:\n%s", y.value_counts().to_string())

        X_scaled = self.scaler.fit_transform(X)
        y_enc    = y + LABEL_OFFSET   # -1→0, 0→1, 1→2

        # Walk-forward validation
        tscv     = TimeSeriesSplit(n_splits=5)
        reports  = []
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            m = _CLASSIFIER(**_CLASSIFIER_KWARGS)
            m.fit(X_scaled[train_idx], y_enc.iloc[train_idx])
            preds = m.predict(X_scaled[val_idx]) - LABEL_OFFSET
            true  = y_enc.iloc[val_idx] - LABEL_OFFSET
            report = classification_report(true, preds, output_dict=True, zero_division=0)
            reports.append(report)
            log.debug("Fold %d accuracy: %.3f", fold + 1, report["accuracy"])

        # Final fit on all data
        self.model = _CLASSIFIER(**_CLASSIFIER_KWARGS)
        self.model.fit(X_scaled, y_enc)
        self.trained_at = datetime.now()

        avg_acc = np.mean([r["accuracy"] for r in reports])
        log.info("Training complete. CV accuracy: %.3f", avg_acc)
        return {"cv_accuracy": avg_acc, "n_samples": len(X), "n_features": len(self.feature_cols)}

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> tuple[str, float]:
        """
        Predict the signal for the latest candle.

        Returns
        -------
        (signal, confidence) where signal ∈ {'BUY', 'HOLD', 'SELL'}
        and confidence ∈ [0, 1]
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call .train() first.")

        X = df[self.feature_cols].iloc[[-1]]   # last row only
        X_scaled = self.scaler.transform(X)

        proba  = self.model.predict_proba(X_scaled)[0]
        label_enc = int(np.argmax(proba))         # 0, 1, or 2
        label  = label_enc - LABEL_OFFSET         # -1, 0, or 1
        conf   = float(proba[label_enc])

        signal = LABEL_MAP[label]
        log.info("Prediction → %s (confidence: %.2f)", signal, conf)
        return signal, conf

    def predict_with_gate(self, df: pd.DataFrame) -> tuple[str, float]:
        """
        Same as predict() but returns 'HOLD' if confidence < MIN_CONFIDENCE.
        This is the safe version to use in the live trader.
        """
        signal, conf = self.predict(df)
        if conf < settings.MIN_CONFIDENCE and signal != "HOLD":
            log.info("Confidence %.2f below threshold %.2f → HOLD", conf, settings.MIN_CONFIDENCE)
            return "HOLD", conf
        return signal, conf

    # ── Feature importance ────────────────────────────────────────────────────

    def feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return pd.DataFrame()
        imp = pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_n)
        return imp

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path | None = None) -> Path:
        if path is None:
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = settings.MODEL_DIR / f"model_{ts}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler,
                         "feature_cols": self.feature_cols, "trained_at": self.trained_at}, f)
        log.info("Model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "CryptoModel":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls()
        obj.model        = state["model"]
        obj.scaler       = state["scaler"]
        obj.feature_cols = state["feature_cols"]
        obj.trained_at   = state.get("trained_at")
        log.info("Model loaded from %s (trained %s)", path, obj.trained_at)
        return obj

    @classmethod
    def load_latest(cls) -> "CryptoModel | None":
        """Load the most recently saved model, or return None if none exist."""
        models = sorted(settings.MODEL_DIR.glob("model_*.pkl"))
        if not models:
            return None
        return cls.load(models[-1])
