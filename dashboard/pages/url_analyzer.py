"""
URL Analyzer dashboard page.

Lets an analyst paste a URL, runs it through the model, and displays:
- Verdict and confidence gauge
- LIME explanation as a bar chart
- Raw feature values
"""

import os
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.url_extractor import extract_url_features, get_feature_names
from src.explainability.report_generator import format_report_text


def _load_models():
    """Load models from disk, cache them in session state."""
    if "url_pipeline" not in st.session_state:
        try:
            import joblib
            st.session_state.url_pipeline = joblib.load("models/artifacts/url_model.joblib")
            st.session_state.url_explainer = joblib.load("models/artifacts/url_explainer.joblib")
        except FileNotFoundError:
            st.session_state.url_pipeline = None
            st.session_state.url_explainer = None


def _make_gauge(confidence: float, verdict: str) -> go.Figure:
    """Create a confidence gauge chart."""
    color = "#e74c3c" if verdict == "PHISHING" else "#2ecc71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        number={"suffix": "%", "font": {"size": 36}},
        title={"text": f"Phishing Confidence", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 40], "color": "#d5f5e3"},
                {"range": [40, 70], "color": "#fdebd0"},
                {"range": [70, 100], "color": "#fadbd8"},
            ],
        },
    ))
    fig.update_layout(height=250, margin=dict(t=40, b=0))
    return fig


def _make_lime_chart(top_features: list) -> go.Figure:
    """Create a horizontal bar chart of LIME feature contributions."""
    labels = [f[0] for f in top_features]
    weights = [f[1] for f in top_features]
    colors = ["#e74c3c" if w > 0 else "#2ecc71" for w in weights]

    fig = go.Figure(go.Bar(
        x=weights,
        y=labels,
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title="Feature Contributions (red = toward phishing, green = toward legitimate)",
        xaxis_title="LIME Weight",
        height=400,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def render():
    st.title("URL Analyzer")
    st.markdown("Paste any URL below to check if it's a phishing attempt.")

    _load_models()

    if st.session_state.url_pipeline is None:
        st.error("Model not loaded. Run `python scripts/train.py --mode url` first.")
        return

    url_input = st.text_input(
        "URL to analyze",
        placeholder="https://example.com or http://paypal-login.verify-account.xyz/secure",
    )

    col1, col2 = st.columns([1, 4])
    analyze_btn = col1.button("Analyze", type="primary")
    explain_btn = col2.checkbox("Show LIME explanation", value=True)

    if analyze_btn and url_input:
        pipeline = st.session_state.url_pipeline
        explainer = st.session_state.url_explainer

        with st.spinner("Analyzing..."):
            feature_names = get_feature_names()
            feature_dict = extract_url_features(url_input)
            feature_vector = np.array([feature_dict[name] for name in feature_names])

            proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
            confidence = float(proba[1])
            verdict = "PHISHING" if confidence >= 0.5 else "LEGITIMATE"

        # Verdict banner
        if verdict == "PHISHING":
            st.error(f"PHISHING DETECTED — {confidence*100:.1f}% confidence")
        else:
            st.success(f"LEGITIMATE — {confidence*100:.1f}% phishing probability")

        col_gauge, col_report = st.columns(2)
        with col_gauge:
            st.plotly_chart(_make_gauge(confidence, verdict), use_container_width=True)

        if explain_btn and explainer is not None:
            with st.spinner("Generating LIME explanation..."):
                from src.explainability.lime_url import explain_url_prediction
                from src.explainability.report_generator import generate_url_report
                lime_result = explain_url_prediction(explainer, pipeline, feature_vector)
                report = generate_url_report(lime_result)

            with col_report:
                st.code(format_report_text(report), language=None)

            st.plotly_chart(_make_lime_chart(report["raw"]), use_container_width=True)

        with st.expander("Raw feature values"):
            import pandas as pd
            df = pd.DataFrame(
                list(feature_dict.items()),
                columns=["Feature", "Value"]
            ).sort_values("Value", ascending=False)
            st.dataframe(df, use_container_width=True)
