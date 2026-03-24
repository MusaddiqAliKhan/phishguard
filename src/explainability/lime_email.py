"""
LIME-based explanation for email phishing predictions.

Same LIME approach as URL explainability, applied to email features.
"""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline

from src.features.email_extractor import get_email_feature_names


def build_email_explainer(X_train: np.ndarray) -> LimeTabularExplainer:
    """
    Build a LIME explainer fitted on email training data.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix from emails_to_feature_matrix().

    Returns
    -------
    LimeTabularExplainer
    """
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=get_email_feature_names(),
        class_names=["Legitimate", "Phishing"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )


def explain_email_prediction(
    explainer: LimeTabularExplainer,
    pipeline: Pipeline,
    feature_vector: np.ndarray,
    num_features: int = 10,
    num_samples: int = 1000,
) -> dict:
    """
    Generate a LIME explanation for a single email prediction.

    Parameters
    ----------
    explainer      : LimeTabularExplainer from build_email_explainer()
    pipeline       : Trained sklearn Pipeline
    feature_vector : 1D numpy array of email features
    num_features   : Top N features to return
    num_samples    : LIME perturbation count

    Returns
    -------
    dict with top_features, local_accuracy, prediction, confidence
    """
    explanation = explainer.explain_instance(
        data_row=feature_vector,
        predict_fn=pipeline.predict_proba,
        num_features=num_features,
        num_samples=num_samples,
    )

    proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
    phishing_prob = float(proba[1])

    return {
        "top_features": explanation.as_list(),
        "local_accuracy": round(explanation.score, 4),
        "prediction": int(phishing_prob >= 0.5),
        "confidence": round(phishing_prob, 4),
    }
