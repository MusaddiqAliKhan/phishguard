"""
LIME-based explanation for URL phishing predictions.

LIME (Local Interpretable Model-agnostic Explanations) works by:
1. Taking the input to explain (one URL's features)
2. Creating many slightly-perturbed versions of those features
3. Running all perturbations through the black-box model
4. Fitting a simple linear model to approximate the black-box locally
5. The linear model's coefficients reveal which features drove the prediction

This approach works with any classifier — XGBoost, neural nets, anything.
"""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline

from src.features.url_extractor import get_feature_names


def build_url_explainer(X_train: np.ndarray) -> LimeTabularExplainer:
    """
    Build a LIME explainer fitted on training data.

    The explainer needs to know the feature names and the distribution
    of training data (mean, std per feature) so it can generate realistic
    perturbations for the local linear model.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix — used only to learn feature distributions.

    Returns
    -------
    LimeTabularExplainer
        Ready to explain individual predictions.
    """
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=get_feature_names(),
        class_names=["Legitimate", "Phishing"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )


def explain_url_prediction(
    explainer: LimeTabularExplainer,
    pipeline: Pipeline,
    feature_vector: np.ndarray,
    num_features: int = 10,
    num_samples: int = 1000,
) -> dict:
    """
    Generate a LIME explanation for a single URL prediction.

    Parameters
    ----------
    explainer      : LimeTabularExplainer from build_url_explainer()
    pipeline       : Trained sklearn Pipeline
    feature_vector : 1D numpy array of URL features (32 values)
    num_features   : How many top features to include in the explanation
    num_samples    : How many perturbations LIME uses internally (more = slower, more accurate)

    Returns
    -------
    dict with:
        top_features  : list of (feature_name, weight) tuples — positive = pushes toward phishing
        local_accuracy: how well LIME's linear approximation fits the black-box locally
        prediction    : the model's predicted class
        confidence    : the model's predicted probability for the phishing class
    """
    explanation = explainer.explain_instance(
        data_row=feature_vector,
        predict_fn=pipeline.predict_proba,
        num_features=num_features,
        num_samples=num_samples,
    )

    top_features = explanation.as_list()
    local_accuracy = explanation.score

    proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
    phishing_prob = float(proba[1])

    return {
        "top_features": top_features,
        "local_accuracy": round(local_accuracy, 4),
        "prediction": int(phishing_prob >= 0.5),
        "confidence": round(phishing_prob, 4),
    }
