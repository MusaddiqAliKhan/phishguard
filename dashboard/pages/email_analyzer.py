"""
Email Analyzer dashboard page.
"""

import os
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.email_extractor import extract_email_features, get_email_feature_names
from src.explainability.report_generator import format_report_text

SAMPLE_PHISHING = """From: security@paypa1.com
Reply-To: attacker@evil.ru
Subject: URGENT: Your account has been suspended!

Dear Customer,

We have detected unusual activity on your PayPal account. Your account has been
temporarily suspended. You must verify your information IMMEDIATELY or your
account will be permanently closed.

Click here to verify your account: http://paypa1-verify.xyz/login

Act NOW! This is your FINAL NOTICE.

PayPal Security Team"""


def _make_lime_chart(top_features: list) -> go.Figure:
    labels = [f[0] for f in top_features]
    weights = [f[1] for f in top_features]
    colors = ["#e74c3c" if w > 0 else "#2ecc71" for w in weights]
    fig = go.Figure(go.Bar(x=weights, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        title="Feature Contributions",
        xaxis_title="LIME Weight",
        height=350,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def render():
    st.title("Email Analyzer")
    st.markdown("Paste a raw email (including headers) to check for phishing.")

    if "email_pipeline" not in st.session_state:
        try:
            import joblib
            st.session_state.email_pipeline = joblib.load("models/artifacts/email_model.joblib")
            st.session_state.email_explainer = joblib.load("models/artifacts/email_explainer.joblib")
        except FileNotFoundError:
            st.session_state.email_pipeline = None
            st.session_state.email_explainer = None

    if st.session_state.email_pipeline is None:
        st.error("Model not loaded. Run `python scripts/train.py --mode email` first.")
        return

    col_left, col_right = st.columns([1, 1])
    with col_left:
        if st.button("Load phishing example"):
            st.session_state["email_text"] = SAMPLE_PHISHING

    email_text = st.text_area(
        "Email text",
        value=st.session_state.get("email_text", ""),
        height=250,
        placeholder="Paste raw email here (headers + body)...",
    )

    if st.button("Analyze Email", type="primary") and email_text:
        pipeline = st.session_state.email_pipeline
        explainer = st.session_state.email_explainer

        with st.spinner("Analyzing..."):
            feature_names = get_email_feature_names()
            feature_dict = extract_email_features(email_text)
            feature_vector = np.array([feature_dict[name] for name in feature_names])

            proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
            confidence = float(proba[1])
            verdict = "PHISHING" if confidence >= 0.5 else "LEGITIMATE"

        if verdict == "PHISHING":
            st.error(f"PHISHING DETECTED — {confidence*100:.1f}% confidence")
        else:
            st.success(f"LEGITIMATE — {confidence*100:.1f}% phishing probability")

        if explainer is not None:
            with st.spinner("Generating explanation..."):
                from src.explainability.lime_email import explain_email_prediction
                from src.explainability.report_generator import generate_email_report
                lime_result = explain_email_prediction(explainer, pipeline, feature_vector)
                report = generate_email_report(lime_result)

            st.code(format_report_text(report), language=None)
            st.plotly_chart(_make_lime_chart(report["raw"]), use_container_width=True)

        with st.expander("Feature breakdown"):
            import pandas as pd
            df = pd.DataFrame(list(feature_dict.items()), columns=["Feature", "Value"])
            st.dataframe(df, use_container_width=True)
