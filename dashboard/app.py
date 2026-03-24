"""
PhishGuard Streamlit Dashboard — main entrypoint.

Run with:
    streamlit run dashboard/app.py

Pages:
  - URL Analyzer    : paste a URL, get prediction + LIME chart
  - Email Analyzer  : paste email text, get prediction + explanation
  - Batch Upload    : upload CSV, bulk-analyze, download results
  - Feedback Log    : review analyst corrections stored in the database
"""

import streamlit as st

st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar navigation
st.sidebar.title("PhishGuard")
st.sidebar.caption("Phishing Detection with Explainable AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["URL Analyzer", "Email Analyzer", "Batch Upload", "Feedback Log"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**: PhishGuard uses XGBoost + LIME to classify phishing URLs and emails, "
    "with analyst-friendly explanations for every prediction."
)

if page == "URL Analyzer":
    from dashboard.pages import url_analyzer
    url_analyzer.render()

elif page == "Email Analyzer":
    from dashboard.pages import email_analyzer
    email_analyzer.render()

elif page == "Batch Upload":
    from dashboard.pages import batch_upload
    batch_upload.render()

elif page == "Feedback Log":
    from dashboard.pages import feedback_log
    feedback_log.render()
