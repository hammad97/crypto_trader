"""
Ensemble Model
==============
Combines multiple classifiers via soft voting.
More robust than a single model — each learner covers the other's blind spots.

Models in the ensemble:
  1. XGBoost  — captures non-linear patterns and feature interactions
  2. Random Forest — robust, low variance, good on noisy data
  3. Gradient Boosting — strong on trend-following patterns

Final signal = weighted average of class probabilities.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)

LABEL_MAP    = {0: "SELL", 1: "HOLD", 2: "BUY"}   # internal encoding
LABEL_OFFSET = 1


def _build_estimators() -> list[tuple]:
    """Build the list of (name, estimator) for the VotingClassifier."""
    estimators = [
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        )),
        ("gb", GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42,
        )),
    ]
    if _HAS_XGB:
        estimators.append(("xgb", XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42, n_jobs=-1,
        )))
    return estimators


class EnsembleModel:
    """
    Soft-voting ensemble for crypto signal prediction.

    Attributes
    ----------
    model        : Fitted VotingClassifier (or None before training)
    scaler       : StandardScaler fitted on training data
    feature_cols : List of feature column names used during training
    trained_at   : Datetime of last training run
    """

    def __init__(self):
        self.model:         Optional[VotingClassifier] = None
        self.scaler         = StandardScaler()
        self.feature_cols:  list[str] = []
        self.trained_at:    Optional[datetime] = None
        self._cv_reports:   list[dict] = []

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame, labels: pd.Series) -> dict:
        """
        Train the ensemble with walk-forward cross-validation.

        Parameters
        ----------
        df     : Feature DataFrame
        labels : Series of -1 / 0 / 1 labels

        Returns
        -------
        dict of training metrics
        """
        common_idx        = df.index.intersection(labels.index)
        X                 = df.loc[common_idx]
        y                 = labels.loc[common_idx]
        self.feature_cols = list(X.columns)

        log.info("Training ensemble on %d samples with %d features", len(X), len(X.columns))
        log.info("Label distribution: %s", y.value_counts().to_dict())

        X_scaled = self.scaler.fit_transform(X)
        y_enc    = (y + LABEL_OFFSET).astype(int)   # -1→0, 0→1, 1→2

        estimators = _build_estimators()
        log.info("Ensemble members: %s", [name for name, _ in estimators])

        ensemble = VotingClassifier(estimators=estimators, voting="soft")

        # Walk-forward validation
        tscv    = TimeSeriesSplit(n_splits=5)
        cv_accs = []
        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            fold_ensemble = VotingClassifier(
                estimators=_build_estimators(), voting="soft"
            )
            fold_ensemble.fit(X_scaled[tr_idx], y_enc.iloc[tr_idx])
            preds   = fold_ensemble.predict(X_scaled[val_idx])
            true    = y_enc.iloc[val_idx]
            report  = classification_report(true, preds, output_dict=True, zero_division=0)
            acc     = report["accuracy"]
            cv_accs.append(acc)
            log.debug("Fold %d accuracy: %.3f", fold + 1, acc)

        # Final fit on all data
        ensemble.fit(X_scaled, y_enc)
        self.model      = ensemble
        self.trained_at = datetime.now()

        avg_acc = float(np.mean(cv_accs))
        log.info("Ensemble training complete. CV accuracy: %.3f", avg_acc)
        return {
            "cv_accuracy":   avg_acc,
            "cv_per_fold":   [round(a, 3) for a in cv_accs],
            "n_samples":     len(X),
            "n_features":    len(self.feature_cols),
            "n_models":      len(estimators),
        }

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> tuple[str, float, dict]:
        """
        Predict signal for the latest candle.

        Returns
        -------
        (signal, confidence, probabilities)
        where probabilities = {"SELL": ..., "HOLD": ..., "BUY": ...}
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call .train() first.")

        X        = df[self.feature_cols].iloc[[-1]]
        X_scaled = self.scaler.transform(X)
        proba    = self.model.predict_proba(X_scaled)[0]   # [P(SELL), P(HOLD), P(BUY)]

        label_enc = int(np.argmax(proba))
        signal    = LABEL_MAP[label_enc]
        confidence= float(proba[label_enc])
        probs     = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(proba)}

        log.info("Ensemble prediction: %s (conf %.2f) | probs: %s", signal, confidence, probs)
        return signal, confidence, probs

    def predict_with_gate(self, df: pd.DataFrame) -> tuple[str, float, dict]:
        """Confidence-gated prediction — returns HOLD if below threshold."""
        signal, conf, probs = self.predict(df)
        if conf < settings.MIN_CONFIDENCE and signal != "HOLD":
            log.info("Confidence %.2f < %.2f → gating to HOLD", conf, settings.MIN_CONFIDENCE)
            signal = "HOLD"
        return signal, conf, probs

    def predict_all(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Run predictions over the entire DataFrame.
        Returns (signals Series, confidences Series) — used by backtester.
        """
        if self.model is None:
            raise RuntimeError("Model not trained.")

        X        = df[self.feature_cols]
        X_scaled = self.scaler.transform(X)
        proba    = self.model.predict_proba(X_scaled)

        label_enc   = proba.argmax(axis=1)
        signals     = pd.Series([LABEL_MAP[l] for l in label_enc], index=df.index)
        confidences = pd.Series(proba.max(axis=1), index=df.index)
        return signals, confidences

    # ── Per-model breakdown ───────────────────────────────────────────────────

    def member_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return individual model signals for the latest candle.
        Useful for debugging disagreement between ensemble members.
        """
        if self.model is None:
            return pd.DataFrame()

        X        = df[self.feature_cols].iloc[[-1]]
        X_scaled = self.scaler.transform(X)
        rows     = []
        for name, estimator in self.model.named_estimators_.items():
            proba = estimator.predict_proba(X_scaled)[0]
            le    = int(np.argmax(proba))
            rows.append({
                "model":      name,
                "signal":     LABEL_MAP[le],
                "confidence": round(float(proba[le]), 4),
                "P(SELL)":    round(float(proba[0]), 4),
                "P(HOLD)":    round(float(proba[1]), 4),
                "P(BUY)":     round(float(proba[2]), 4),
            })
        return pd.DataFrame(rows)

    # ── Feature importance ────────────────────────────────────────────────────

    def feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """Average feature importance across ensemble members that support it."""
        if self.model is None:
            return pd.DataFrame()

        all_imp = []
        for name, est in self.model.named_estimators_.items():
            if hasattr(est, "feature_importances_"):
                all_imp.append(est.feature_importances_)

        if not all_imp:
            return pd.DataFrame()

        avg_imp = np.mean(all_imp, axis=0)
        return pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": avg_imp,
        }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        if path is None:
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = settings.MODEL_DIR / f"ensemble_{ts}.pkl"
        with open(path, "wb") as f:
            pickle.dump({
                "model":        self.model,
                "scaler":       self.scaler,
                "feature_cols": self.feature_cols,
                "trained_at":   self.trained_at,
            }, f)
        log.info("Ensemble saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "EnsembleModel":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj              = cls()
        obj.model        = state["model"]
        obj.scaler       = state["scaler"]
        obj.feature_cols = state["feature_cols"]
        obj.trained_at   = state.get("trained_at")
        log.info("Ensemble loaded from %s", path)
        return obj

    @classmethod
    def load_latest(cls) -> Optional["EnsembleModel"]:
        models = sorted(settings.MODEL_DIR.glob("ensemble_*.pkl"))
        if not models:
            return None
        return cls.load(models[-1])
