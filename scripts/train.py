"""
CLI training script for PhishGuard.

Usage:
    python scripts/train.py --mode url
    python scripts/train.py --mode email
    python scripts/train.py --mode both

This script:
  1. Loads processed feature data from data/processed/
  2. Runs stratified k-fold cross-validation
  3. Trains a final model on all data
  4. Saves model + LIME explainer to models/artifacts/
  5. Prints an evaluation report

Data preparation:
  - URL data: run notebooks/01_url_eda.ipynb + 02_url_modeling.ipynb first
    to generate data/processed/url_features.parquet
  - Email data: run notebooks/02_email_eda.ipynb first
    to generate data/processed/email_features.parquet
"""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_url(data_path: str = "data/processed/url_features.parquet"):
    from src.features.url_extractor import get_feature_names, urls_to_feature_matrix
    from src.models.trainer import train_url_model
    from src.models.evaluator import evaluate
    from src.explainability.lime_url import build_url_explainer

    print(f"\nLoading URL data from {data_path}...")
    df = pd.read_parquet(data_path)
    feature_names = get_feature_names()

    X = df[feature_names].values.astype(float)
    y = df["label"].values.astype(int)
    print(f"  {len(df)} samples | {(y==1).sum()} phishing | {(y==0).sum()} legitimate")

    pipeline, cv_summary = train_url_model(X, y)

    print("\nEvaluating on full dataset (post-training sanity check)...")
    y_proba = pipeline.predict_proba(X)[:, 1]
    evaluate(y, y_proba, threshold=cv_summary.get("threshold_mean", 0.5), model_name="URL Model")

    print("Building LIME explainer (uses a sample of training data)...")
    sample_size = min(500, len(X))
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    explainer = build_url_explainer(X[sample_idx])
    joblib.dump(explainer, "models/artifacts/url_explainer.joblib")
    print("LIME explainer saved to models/artifacts/url_explainer.joblib")


def train_email(data_path: str = "data/processed/email_features.parquet"):
    from src.features.email_extractor import get_email_feature_names
    from src.models.trainer import train_email_model
    from src.models.evaluator import evaluate
    from src.explainability.lime_email import build_email_explainer

    print(f"\nLoading email data from {data_path}...")
    df = pd.read_parquet(data_path)
    feature_names = get_email_feature_names()

    X = df[feature_names].values.astype(float)
    y = df["label"].values.astype(int)
    print(f"  {len(df)} samples | {(y==1).sum()} phishing | {(y==0).sum()} legitimate")

    pipeline, cv_summary = train_email_model(X, y)

    print("\nEvaluating on full dataset...")
    y_proba = pipeline.predict_proba(X)[:, 1]
    evaluate(y, y_proba, threshold=cv_summary.get("threshold_mean", 0.5), model_name="Email Model")

    print("Building LIME explainer...")
    sample_size = min(500, len(X))
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    explainer = build_email_explainer(X[sample_idx])
    joblib.dump(explainer, "models/artifacts/email_explainer.joblib")
    print("LIME explainer saved to models/artifacts/email_explainer.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PhishGuard models")
    parser.add_argument(
        "--mode",
        choices=["url", "email", "both"],
        default="both",
        help="Which model to train",
    )
    parser.add_argument("--url-data", default="data/processed/url_features.parquet")
    parser.add_argument("--email-data", default="data/processed/email_features.parquet")
    args = parser.parse_args()

    os.makedirs("models/artifacts", exist_ok=True)

    if args.mode in ("url", "both"):
        train_url(args.url_data)

    if args.mode in ("email", "both"):
        train_email(args.email_data)

    print("\nTraining complete.")
