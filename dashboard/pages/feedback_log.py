"""
Feedback Log dashboard page.

Displays analyst corrections from the database.
This page demonstrates the MLOps feedback loop concept:
  1. Model makes predictions
  2. Analyst reviews them and marks wrong ones
  3. Corrections accumulate here
  4. Data team periodically retrains using these corrections
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def render():
    st.title("Feedback Log")
    st.markdown(
        "Analyst corrections are stored here. These misclassifications "
        "can be used to retrain the model and improve accuracy over time."
    )

    try:
        from src.database.models_db import get_engine, get_session_factory
        from src.database.queries import get_feedback_for_retraining

        engine = get_engine()
        session = get_session_factory(engine)()
        records = get_feedback_for_retraining(session)
        session.close()

    except Exception as e:
        st.error(f"Could not connect to database: {e}")
        return

    if not records:
        st.info("No analyst corrections recorded yet. Use the API to submit feedback.")
        return

    rows = [
        {
            "ID": r.id,
            "Date": r.created_at.strftime("%Y-%m-%d %H:%M"),
            "Mode": r.mode.upper(),
            "Input": r.input_text[:80] + "..." if len(r.input_text) > 80 else r.input_text,
            "Model Said": "PHISHING" if r.model_label == 1 else "LEGITIMATE",
            "Correct Label": "PHISHING" if r.correct_label == 1 else "LEGITIMATE",
            "Note": r.analyst_note or "",
        }
        for r in records
    ]

    df = pd.DataFrame(rows)

    col1, col2 = st.columns(2)
    col1.metric("Total Corrections", len(df))
    false_positives = df[df["Model Said"] == "PHISHING"][df["Correct Label"] == "LEGITIMATE"]
    false_negatives = df[df["Model Said"] == "LEGITIMATE"][df["Correct Label"] == "PHISHING"]
    col2.metric(
        "False Positives / False Negatives",
        f"{len(false_positives)} / {len(false_negatives)}"
    )

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode()
    st.download_button("Export for Retraining", data=csv, file_name="corrections.csv", mime="text/csv")
