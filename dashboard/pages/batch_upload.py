"""
Batch Upload dashboard page.

Lets an analyst upload a CSV of URLs or emails, runs bulk predictions,
and allows downloading results as a CSV — simulating a real SOC workflow.
"""

import io
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def render():
    st.title("Batch Upload")
    st.markdown("Upload a CSV to analyze multiple URLs or emails at once.")

    mode = st.radio("Analysis mode", ["URLs", "Emails"], horizontal=True)

    st.markdown("**Expected CSV format:**")
    if mode == "URLs":
        st.code("url\nhttps://google.com\nhttp://paypal-verify.xyz/login")
        col_name = "url"
    else:
        st.code("email\n\"From: ...\nSubject: ...\n\nBody text\"")
        col_name = "email"

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded and st.button("Run Analysis", type="primary"):
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            return

        if col_name not in df.columns:
            st.error(f"CSV must have a column named '{col_name}'")
            return

        try:
            import joblib
            if mode == "URLs":
                pipeline = joblib.load("models/artifacts/url_model.joblib")
                from src.features.url_extractor import extract_url_features, get_feature_names
                feature_names = get_feature_names()

                results = []
                progress = st.progress(0)
                for i, row_val in enumerate(df[col_name]):
                    feat = extract_url_features(str(row_val))
                    X = np.array([[feat[n] for n in feature_names]])
                    prob = pipeline.predict_proba(X)[0][1]
                    results.append({
                        "url": row_val,
                        "verdict": "PHISHING" if prob >= 0.5 else "LEGITIMATE",
                        "confidence": round(float(prob), 4),
                    })
                    progress.progress((i + 1) / len(df))

            else:
                pipeline = joblib.load("models/artifacts/email_model.joblib")
                from src.features.email_extractor import extract_email_features, get_email_feature_names
                feature_names = get_email_feature_names()

                results = []
                progress = st.progress(0)
                for i, row_val in enumerate(df[col_name]):
                    feat = extract_email_features(str(row_val))
                    X = np.array([[feat[n] for n in feature_names]])
                    prob = pipeline.predict_proba(X)[0][1]
                    results.append({
                        "email_preview": str(row_val)[:100] + "...",
                        "verdict": "PHISHING" if prob >= 0.5 else "LEGITIMATE",
                        "confidence": round(float(prob), 4),
                    })
                    progress.progress((i + 1) / len(df))

        except FileNotFoundError:
            st.error("Model not trained yet. Run `python scripts/train.py` first.")
            return

        result_df = pd.DataFrame(results)

        phishing_count = (result_df["verdict"] == "PHISHING").sum()
        legit_count = len(result_df) - phishing_count

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Analyzed", len(result_df))
        col2.metric("Phishing Detected", phishing_count, delta=None)
        col3.metric("Legitimate", legit_count)

        # Color rows red for phishing
        def highlight_phishing(row):
            color = "#fadbd8" if row["verdict"] == "PHISHING" else "#d5f5e3"
            return [f"background-color: {color}"] * len(row)

        st.dataframe(result_df.style.apply(highlight_phishing, axis=1), use_container_width=True)

        csv_out = result_df.to_csv(index=False).encode()
        st.download_button(
            "Download Results CSV",
            data=csv_out,
            file_name="phishguard_results.csv",
            mime="text/csv",
        )
