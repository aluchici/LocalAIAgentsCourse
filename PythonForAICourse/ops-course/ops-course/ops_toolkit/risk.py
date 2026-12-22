"""Host-risk model: train, save, load and explain (modules 2.2, 2.5, 2.7).

Saved artefact contract (``models/host_risk.joblib``), shared by every notebook:

    {"model": sklearn Pipeline with predict_proba,
     "features": list of column names (see features.NUMERIC_FEATURES),
     "threshold": float decision threshold chosen on validation data,
     "metrics": dict, "trained_at": ISO timestamp, "trained_by": str}
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import NUMERIC_FEATURES, add_derived

try:
    from labkit import DATA_DIR, MODELS_DIR
except ImportError:
    DATA_DIR, MODELS_DIR = Path("data"), Path("models")

MODEL_PATH = MODELS_DIR / "host_risk.joblib"


def load_history() -> pd.DataFrame:
    return add_derived(pd.read_csv(DATA_DIR / "ml" / "host_weeks.csv"))


def train_reference_model(save: bool = True) -> dict:
    """Logistic regression trained on the first 22 weeks, threshold tuned on the last 4."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, precision_score, recall_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = load_history().sort_values("week_start")
    weeks = sorted(df["week_start"].unique())
    train, valid = df[df["week_start"].isin(weeks[:-4])], df[df["week_start"].isin(weeks[-4:])]
    X_tr = train[NUMERIC_FEATURES].assign(failed_logins=lambda d: np.log1p(d["failed_logins"]))
    X_va = valid[NUMERIC_FEATURES].assign(failed_logins=lambda d: np.log1p(d["failed_logins"]))
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    pipe.fit(X_tr, train["incident_next_week"])
    p = pipe.predict_proba(X_va)[:, 1]
    y = valid["incident_next_week"].to_numpy()
    best = max(np.arange(0.2, 0.9, 0.05), key=lambda t: (recall_score(y, p >= t) >= 0.6, precision_score(y, p >= t, zero_division=0)))
    art = {"model": _LogWrapper(pipe), "features": NUMERIC_FEATURES, "threshold": float(round(best, 2)),
           "metrics": {"average_precision": round(float(average_precision_score(y, p)), 3),
                       "precision": round(float(precision_score(y, p >= best)), 3),
                       "recall": round(float(recall_score(y, p >= best)), 3), "base_rate": round(float(y.mean()), 3)},
           "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "trained_by": "reference"}
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(art, MODEL_PATH)
    return art


class _LogWrapper:
    """Applies log1p to failed_logins before the pipeline, so callers pass raw features."""

    def __init__(self, pipe):
        self.pipe = pipe

    def _x(self, X):
        X = X.copy()
        X["failed_logins"] = np.log1p(X["failed_logins"])
        return X

    def predict_proba(self, X):
        return self.pipe.predict_proba(self._x(X))

    def predict(self, X):
        return self.pipe.predict(self._x(X))

    def contributions(self, X) -> pd.DataFrame:
        scaler, lr = self.pipe[0], self.pipe[-1]
        z = scaler.transform(self._x(X))
        return pd.DataFrame(z * lr.coef_[0], columns=X.columns, index=X.index)


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load the saved model; train the reference one if none exists yet."""
    if not Path(path).exists():
        return train_reference_model()
    return joblib.load(path)


def score_hosts(features: pd.DataFrame, artefact: dict | None = None) -> pd.DataFrame:
    """Add risk_score and high_risk columns. Features must include NUMERIC_FEATURES."""
    art = artefact or load_model()
    f = add_derived(features) if "criticality_num" not in features else features.copy()
    X = f[art["features"]]
    f["risk_score"] = art["model"].predict_proba(X)[:, 1].round(3)
    f["high_risk"] = f["risk_score"] >= art["threshold"]
    return f.sort_values("risk_score", ascending=False)


def explain_host(features_row: pd.DataFrame, artefact: dict | None = None, top: int = 3) -> list[str]:
    """Top factors pushing one host's risk up (works for models exposing contributions())."""
    if features_row is None or len(features_row) == 0:
        return []
    art = artefact or load_model()
    f = add_derived(features_row) if "criticality_num" not in features_row else features_row
    model = art["model"]
    if not hasattr(model, "contributions"):
        return []
    c = model.contributions(f[art["features"]]).iloc[0].sort_values(ascending=False)
    return [f"{k} = {f.iloc[0][k]}" for k, v in c.head(top).items() if v > 0]
