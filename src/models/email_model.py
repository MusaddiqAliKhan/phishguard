"""
Email phishing classifier.

Uses an XGBoost classifier on the structured features extracted by
email_extractor.py. The pipeline mirrors the URL model design for consistency.
"""

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.email_extractor import get_email_feature_names


def build_email_pipeline(
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """
    Build the email classification pipeline.

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    max_depth : int
        Maximum tree depth. Slightly shallower than URL model (fewer features).
    learning_rate : float
        Step size shrinkage.
    scale_pos_weight : float
        Controls class imbalance. Set to neg/pos ratio.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Untrained pipeline.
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


def save_email_model(pipeline: Pipeline, path: str = "models/artifacts/email_model.joblib") -> None:
    """Serialise the trained pipeline to disk."""
    joblib.dump(pipeline, path)


def load_email_model(path: str = "models/artifacts/email_model.joblib") -> Pipeline:
    """Load a serialised pipeline from disk."""
    return joblib.load(path)


def predict_email(pipeline: Pipeline, raw_email: str) -> dict:
    """
    Run a single raw email through the trained pipeline.

    Returns
    -------
    dict with keys:
        label     : int   — 1 = phishing, 0 = legitimate
        confidence: float — probability of the phishing class
        features  : dict  — the extracted feature values (for LIME)
    """
    from src.features.email_extractor import extract_email_features, get_email_feature_names

    feature_dict = extract_email_features(raw_email)
    feature_names = get_email_feature_names()
    X = np.array([[feature_dict[name] for name in feature_names]])

    proba = pipeline.predict_proba(X)[0]
    phishing_prob = float(proba[1])
    label = int(phishing_prob >= 0.5)

    return {
        "label": label,
        "confidence": round(phishing_prob, 4),
        "features": feature_dict,
    }
