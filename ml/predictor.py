"""
Podium Predictor — trains 3 models, serves predictions with probabilities.
"""

import numpy as np
import pandas as pd
import joblib
import os
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../cache/models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = [
    "grid_position", "qual_position",
    "rolling_avg_pts", "rolling_avg_finish", "rolling_podiums_last5",
    "qual_race_delta",
    "track_avg_finish", "track_podium_rate",
    "pit_count", "primary_compound", "avg_tyre_life", "fastest_lap_rank",
    "is_wet",
]


class PodiumPredictor:

    def __init__(self):
        self.models: dict = {}
        self.scaler = StandardScaler()
        self.metrics: dict = {}
        self.is_trained: bool = False
        self._try_load()

    # ── Training ──────────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame):
        """Train all 3 models on the engineered feature DataFrame."""
        df = df.dropna(subset=FEATURE_COLS + ["podium"])
        X = df[FEATURE_COLS].values
        y = df["podium"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.scaler.fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        model_defs = {
            "logistic": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1),
            "xgboost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                     scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                                     eval_metric="logloss", random_state=42, verbosity=0),
        }

        self.metrics = {}
        for name, model in model_defs.items():
            logger.info(f"Training {name}...")
            # XGBoost works fine with unscaled data; logistic needs scaled
            X_tr = X_train_s if name == "logistic" else X_train
            X_te = X_test_s if name == "logistic" else X_test

            model.fit(X_tr, y_train)
            preds = model.predict(X_te)
            acc = round(accuracy_score(y_test, preds) * 100, 1)
            f1 = round(f1_score(y_test, preds, average="weighted") * 100, 1)

            self.models[name] = model
            self.metrics[name] = {
                "accuracy": acc,
                "f1_score": f1,
                "report": classification_report(y_test, preds, output_dict=True),
            }
            logger.info(f"  {name}: acc={acc}%, f1={f1}")

        self.is_trained = True
        self._save()

    # ── Inference ─────────────────────────────────────────────────────────────
    def predict(self, features_df: pd.DataFrame, model_name: str = "xgboost") -> list[dict]:
        """Return podium probabilities per driver, sorted by probability."""
        if model_name not in self.models:
            raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(self.models.keys())}")

        model = self.models[model_name]
        X = features_df[FEATURE_COLS].fillna(0).values
        X_input = self.scaler.transform(X) if model_name == "logistic" else X

        probs = model.predict_proba(X_input)[:, 1]  # P(podium)
        preds = model.predict(X_input)

        results = []
        for i, (_, row) in enumerate(features_df.iterrows()):
            results.append({
                "driver": row["driver"],
                "team": row.get("team", ""),
                "grid_position": int(row["grid_position"]),
                "podium_probability": round(float(probs[i]), 4),
                "predicted_podium": bool(preds[i]),
            })

        results.sort(key=lambda x: x["podium_probability"], reverse=True)

        # Add rank
        for rank, r in enumerate(results, 1):
            r["predicted_position"] = rank

        return results

    # ── Feature Importance ────────────────────────────────────────────────────
    def get_feature_importance(self, model_name: str = "xgboost") -> dict:
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model {model_name} not found.")

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            raise ValueError(f"Model {model_name} has no feature importances.")

        total = importances.sum()
        result = [
            {"feature": feat, "importance": round(float(imp / total), 4)}
            for feat, imp in zip(FEATURE_COLS, importances)
        ]
        result.sort(key=lambda x: x["importance"], reverse=True)
        return {"model": model_name, "features": result}

    # ── Metrics ───────────────────────────────────────────────────────────────
    def get_metrics(self) -> dict:
        return {
            name: {
                "accuracy": m["accuracy"],
                "f1_score": m["f1_score"],
            }
            for name, m in self.metrics.items()
        }

    # ── Persistence ───────────────────────────────────────────────────────────
    def _save(self):
        joblib.dump(self.models, os.path.join(MODEL_DIR, "models.pkl"))
        joblib.dump(self.scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
        joblib.dump(self.metrics, os.path.join(MODEL_DIR, "metrics.pkl"))
        logger.info("Models saved to disk.")

    def _try_load(self):
        try:
            self.models = joblib.load(os.path.join(MODEL_DIR, "models.pkl"))
            self.scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
            self.metrics = joblib.load(os.path.join(MODEL_DIR, "metrics.pkl"))
            self.is_trained = True
            logger.info("Loaded pre-trained models from cache.")
        except Exception:
            logger.info("No cached models found — train via POST /ml/train")
