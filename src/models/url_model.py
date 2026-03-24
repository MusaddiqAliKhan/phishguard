"""
URL phishing classifier.

Uses an XGBoost classifier wrapped in a sklearn Pipeline so that
preprocessing (scaling) and inference are always applied together,
preventing any possibility of data leakage at inference time.
"""

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.url_extractor import get_feature_names


def build_url_pipeline(
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """
    Build the URL classification pipeline.

    The pipeline has two steps:
    1. StandardScaler  — normalises features so XGBoost is not sensitive to scale
    2. XGBClassifier   — gradient-boosted trees, fast and accurate on tabular data

    scale_pos_weight is set to (# negative samples / # positive samples) when
    the dataset is imbalanced, which is common in phishing datasets.

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    max_depth : int
        Maximum tree depth per round.
    learning_rate : float
        Step size shrinkage (eta).
    scale_pos_weight : float
        Controls class imbalance. Set to neg/pos ratio for imbalanced data.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Untrained pipeline ready for .fit().
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def save_url_model(pipeline: Pipeline, path: str = "models/artifacts/url_model.joblib") -> None:
    """Serialise the trained pipeline to disk."""
    joblib.dump(pipeline, path)


def load_url_model(path: str = "models/artifacts/url_model.joblib") -> Pipeline:
    """Load a serialised pipeline from disk."""
    return joblib.load(path)


def predict_url(pipeline: Pipeline, url: str) -> dict:
    """
    Run a single URL through the trained pipeline.

    Returns
    -------
    dict with keys:
        label     : int   — 1 = phishing, 0 = legitimate
        confidence: float — probability of the phishing class
        features  : dict  — the extracted feature values (for LIME)
    """
    from src.features.url_extractor import extract_url_features, get_feature_names

    feature_dict = extract_url_features(url)
    feature_names = get_feature_names()
    X = np.array([[feature_dict[name] for name in feature_names]])

    proba = pipeline.predict_proba(X)[0]
    phishing_prob = float(proba[1])
    label = int(phishing_prob >= 0.5)

    return {
        "label": label,
        "confidence": round(phishing_prob, 4),
        "features": feature_dict,
    }
