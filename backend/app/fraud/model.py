"""
Scores one claim with the trained fraud model and explains the score.

Usage:
    from app.fraud.features import claim_to_features
    from app.fraud.model import score_claim
    result = score_claim(claim_to_features(...))
    # {'score': 0.71, 'risk_level': 'High', 'indicators': [...], 'model_version': 'xgb-2026-12-17'}

The score is a reason to investigate, never proof of fraud and never a rejection.
The model file stores its own feature list, so models trained with or without
the calendar columns both work here.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .features import APP_VALUES, ORDERED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    path = Path(os.getenv("FRAUD_MODEL_PATH", DEFAULT_MODEL_PATH))
    if not path.exists():
        raise FileNotFoundError(
            f"Fraud model not found at {path}. Run scripts/train_fraud_model.py first."
        )
    return joblib.load(path)


def feature_slices(encoder, names: list[str]) -> list[tuple[str, int, int]]:
    """Which one-hot columns belong to which original feature."""
    slices, start = [], 0
    for name, cats in zip(names, encoder.categories_):
        slices.append((name, start, start + len(cats)))
        start += len(cats)
    return slices


def snap_to_known(features: dict, encoder, names: list[str]) -> dict:
    """If a band was never seen in training, use the nearest band the model knows.

    Example: the data has no "1 to 7" for Days_Policy_Claim; we then use the
    closest known band in order ("none" or "8 to 15") instead of silently ignoring it.
    """
    fixed = {}
    for name, known in zip(names, encoder.categories_):
        value = str(features[name])
        known = [str(k) for k in known]
        if value not in known and name in ORDERED_FEATURES:
            order = [str(v) for v in APP_VALUES[name]]
            if value in order:
                pos = order.index(value)
                candidates = [k for k in known if k in order]
                if candidates:
                    value = min(candidates, key=lambda k: abs(order.index(k) - pos))
        fixed[name] = value
    return fixed


def risk_level(score: float, threshold: float) -> str:
    if score >= threshold:
        return "High"
    if score >= threshold / 2:
        return "Medium"
    return "Low"


def score_claim(features: dict, top_n: int = 3) -> dict:
    bundle = load_bundle()
    encoder, model, threshold = bundle["encoder"], bundle["model"], bundle["threshold"]
    names = bundle["features"]

    used = snap_to_known(features, encoder, names)
    encoded = encoder.transform(pd.DataFrame([used])[names])
    score = float(model.predict_proba(encoded)[0, 1])

    # SHAP values from XGBoost itself (last column is the bias term)
    contribs = model.get_booster().predict(xgb.DMatrix(encoded), pred_contribs=True)[0][:-1]
    per_feature = [
        (name, float(np.sum(contribs[a:b]))) for name, a, b in feature_slices(encoder, names)
    ]
    raising = sorted([p for p in per_feature if p[1] > 0], key=lambda p: -p[1])[:top_n]

    return {
        "score": round(score, 4),
        "risk_level": risk_level(score, threshold),
        "indicators": [
            {"feature": name, "value": used[name], "impact": round(impact, 3)}
            for name, impact in raising
        ],
        "model_version": bundle["version"],
        "threshold": threshold,
    }
