"""
Model evaluation utilities for PhishGuard.

Generates a full classification report including per-class metrics,
confusion matrix, ROC-AUC, and a Precision-Recall curve analysis.
"""

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def evaluate(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model",
) -> dict:
    """
    Compute and print a full evaluation report.

    Parameters
    ----------
    y_true   : Ground truth binary labels.
    y_proba  : Predicted probabilities for the positive (phishing) class.
    threshold: Decision boundary. Use the value tuned during training.
    model_name: String used in the printed report header.

    Returns
    -------
    dict with all metrics, suitable for logging to MODEL_CARD.md.
    """
    y_pred = (y_proba >= threshold).astype(int)

    precision, recall, f1, _ = zip(*[
        (float(x), float(y), float(z), None)
        for x, y, z, _ in [
            (0.0, 0.0, 0.0, None)  # placeholder
        ]
    ])

    report = classification_report(
        y_true, y_pred,
        target_names=["Legitimate", "Phishing"],
        output_dict=True,
    )

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    roc_auc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # False positive rate at the chosen threshold
    fpr = fp / max(fp + tn, 1)

    print(f"\n{'='*50}")
    print(f"  {model_name} Evaluation Report")
    print(f"{'='*50}")
    print(f"  Threshold : {threshold}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"\n  False Positive Rate : {fpr:.4f}  ({fp} legitimate URLs misclassified as phishing)")
    print(f"\n  Per-class metrics:")
    print(f"    Legitimate — Precision: {report['Legitimate']['precision']:.4f}  "
          f"Recall: {report['Legitimate']['recall']:.4f}")
    print(f"    Phishing   — Precision: {report['Phishing']['precision']:.4f}  "
          f"Recall: {report['Phishing']['recall']:.4f}")
    print(f"{'='*50}\n")

    return {
        "threshold": threshold,
        "roc_auc": round(roc_auc, 4),
        "f1": round(f1, 4),
        "precision_phishing": round(report["Phishing"]["precision"], 4),
        "recall_phishing": round(report["Phishing"]["recall"], 4),
        "precision_legit": round(report["Legitimate"]["precision"], 4),
        "recall_legit": round(report["Legitimate"]["recall"], 4),
        "false_positive_rate": round(fpr, 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def find_threshold_at_fpr(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """
    Find the decision threshold that achieves the target false positive rate.

    In production security systems, a common requirement is "no more than 1%
    of legitimate traffic should be flagged as phishing." This function finds
    the threshold that satisfies that constraint.

    Parameters
    ----------
    y_true     : Ground truth labels.
    y_proba    : Predicted probabilities for the positive class.
    target_fpr : Maximum acceptable false positive rate (default 1%).

    Returns
    -------
    float — the threshold value, or 0.5 if the constraint cannot be met.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    for thresh in np.arange(0.99, 0.05, -0.01):
        y_pred = (y_proba >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / max(fp + tn, 1)
            if fpr <= target_fpr:
                return round(float(thresh), 2)

    return 0.5
