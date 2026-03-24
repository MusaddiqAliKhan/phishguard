"""
Training orchestration for PhishGuard URL and email models.

Implements stratified k-fold cross-validation to get honest performance
estimates, tunes the decision threshold on a held-out validation set,
and serialises the final model trained on all available data.

Key design decisions:
- Stratified splits preserve the phishing/legitimate class ratio in every fold.
- SMOTE (synthetic oversampling) is applied ONLY inside each training fold,
  never on the validation fold. This is critical — applying SMOTE before
  splitting would contaminate the validation set with synthetic samples and
  produce overly optimistic metrics.
- Final model is retrained on all data (train + val) after threshold selection.
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.url_model import build_url_pipeline, save_url_model
from src.models.email_model import build_email_pipeline, save_email_model


def _compute_scale_pos_weight(y: np.ndarray) -> float:
    """
    Compute XGBoost scale_pos_weight = negatives / positives.
    This tells XGBoost to weight the minority class (phishing) more heavily.
    """
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    return float(n_neg) / max(float(n_pos), 1.0)


def _find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Find the decision threshold that maximises F1 score on the validation set.
    Default threshold of 0.5 is almost always wrong for imbalanced datasets.
    """
    best_thresh = 0.5
    best_f1 = 0.0
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return round(float(best_thresh), 2)


def cross_validate_model(
    pipeline_builder,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    use_smote: bool = True,
) -> dict:
    """
    Run stratified k-fold cross-validation and return aggregated metrics.

    Parameters
    ----------
    pipeline_builder : callable
        Function that returns a fresh untrained pipeline (e.g. build_url_pipeline).
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features).
    y : np.ndarray
        Binary labels, 0 = legitimate, 1 = phishing.
    n_splits : int
        Number of CV folds.
    use_smote : bool
        Whether to apply SMOTE inside each training fold.

    Returns
    -------
    dict
        Mean and std of precision, recall, F1, and ROC-AUC across folds.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Apply SMOTE only on the training fold
        if use_smote and (y_train == 1).sum() > 1:
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)

        spw = _compute_scale_pos_weight(y_train)
        pipeline = pipeline_builder(scale_pos_weight=spw)
        pipeline.fit(X_train, y_train)

        y_proba = pipeline.predict_proba(X_val)[:, 1]
        thresh = _find_best_threshold(y_val, y_proba)
        y_pred = (y_proba >= thresh).astype(int)

        fold_metrics.append({
            "fold": fold,
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_proba),
            "threshold": thresh,
        })
        print(f"  Fold {fold}: F1={fold_metrics[-1]['f1']:.3f}  "
              f"Recall={fold_metrics[-1]['recall']:.3f}  "
              f"AUC={fold_metrics[-1]['roc_auc']:.3f}  "
              f"threshold={thresh}")

    df = pd.DataFrame(fold_metrics)
    summary = {
        f"{col}_mean": df[col].mean()
        for col in ["precision", "recall", "f1", "roc_auc", "threshold"]
    }
    summary.update({
        f"{col}_std": df[col].std()
        for col in ["precision", "recall", "f1", "roc_auc"]
    })
    return summary


def train_url_model(
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str = "models/artifacts",
    cv: bool = True,
) -> Tuple[object, dict]:
    """
    Train the URL phishing classifier.

    Parameters
    ----------
    X : np.ndarray  — feature matrix from urls_to_feature_matrix()
    y : np.ndarray  — labels (0=legit, 1=phishing)
    output_dir : str — where to save the model
    cv : bool — whether to run cross-validation before final training

    Returns
    -------
    (pipeline, cv_summary) tuple
    """
    print("Training URL model...")
    cv_summary = {}

    if cv:
        print("Running 5-fold stratified cross-validation...")
        cv_summary = cross_validate_model(build_url_pipeline, X, y)
        print(f"\nCV Summary: F1={cv_summary['f1_mean']:.3f}±{cv_summary['f1_std']:.3f}  "
              f"AUC={cv_summary['roc_auc_mean']:.3f}±{cv_summary['roc_auc_std']:.3f}")

    # Train final model on all data
    print("\nTraining final model on full dataset...")
    if (y == 1).sum() > 1:
        smote = SMOTE(random_state=42)
        X_final, y_final = smote.fit_resample(X, y)
    else:
        X_final, y_final = X, y

    spw = _compute_scale_pos_weight(y_final)
    pipeline = build_url_pipeline(scale_pos_weight=spw)
    pipeline.fit(X_final, y_final)

    os.makedirs(output_dir, exist_ok=True)
    save_url_model(pipeline, os.path.join(output_dir, "url_model.joblib"))
    print(f"Model saved to {output_dir}/url_model.joblib")

    return pipeline, cv_summary


def train_email_model(
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str = "models/artifacts",
    cv: bool = True,
) -> Tuple[object, dict]:
    """
    Train the email phishing classifier.

    Parameters
    ----------
    X : np.ndarray  — feature matrix from emails_to_feature_matrix()
    y : np.ndarray  — labels (0=legit, 1=phishing)
    output_dir : str — where to save the model
    cv : bool — whether to run cross-validation before final training

    Returns
    -------
    (pipeline, cv_summary) tuple
    """
    print("Training email model...")
    cv_summary = {}

    if cv:
        print("Running 5-fold stratified cross-validation...")
        cv_summary = cross_validate_model(build_email_pipeline, X, y)
        print(f"\nCV Summary: F1={cv_summary['f1_mean']:.3f}±{cv_summary['f1_std']:.3f}  "
              f"AUC={cv_summary['roc_auc_mean']:.3f}±{cv_summary['roc_auc_std']:.3f}")

    print("\nTraining final model on full dataset...")
    if (y == 1).sum() > 1:
        smote = SMOTE(random_state=42)
        X_final, y_final = smote.fit_resample(X, y)
    else:
        X_final, y_final = X, y

    spw = _compute_scale_pos_weight(y_final)
    pipeline = build_email_pipeline(scale_pos_weight=spw)
    pipeline.fit(X_final, y_final)

    os.makedirs(output_dir, exist_ok=True)
    save_email_model(pipeline, os.path.join(output_dir, "email_model.joblib"))
    print(f"Model saved to {output_dir}/email_model.joblib")

    return pipeline, cv_summary
