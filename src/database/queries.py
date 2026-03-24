"""
Database query helpers for predictions and feedback.
"""

from typing import List, Optional

from src.database.models_db import Feedback, Prediction


def log_prediction(session, mode: str, input_text: str, predicted_label: int,
                   confidence: float, verdict: str, api_user: str = None) -> Prediction:
    """Insert a prediction record and return it."""
    pred = Prediction(
        mode=mode,
        input_text=input_text,
        predicted_label=predicted_label,
        confidence=confidence,
        verdict=verdict,
        api_user=api_user,
    )
    session.add(pred)
    session.commit()
    session.refresh(pred)
    return pred


def log_feedback(session, mode: str, input_text: str, model_label: int,
                 correct_label: int, analyst_note: str = None,
                 analyst_id: str = None, prediction_id: int = None) -> Feedback:
    """Insert an analyst feedback record and return it."""
    fb = Feedback(
        prediction_id=prediction_id,
        mode=mode,
        input_text=input_text,
        model_label=model_label,
        correct_label=correct_label,
        analyst_note=analyst_note,
        analyst_id=analyst_id,
    )
    session.add(fb)
    session.commit()
    session.refresh(fb)
    return fb


def get_recent_predictions(session, limit: int = 100) -> List[Prediction]:
    """Return the most recent predictions, newest first."""
    return session.query(Prediction).order_by(Prediction.created_at.desc()).limit(limit).all()


def get_feedback_for_retraining(session) -> List[Feedback]:
    """
    Return all feedback records where the model was wrong.
    These are the gold-standard corrections for retraining.
    """
    return session.query(Feedback).filter(
        Feedback.model_label != Feedback.correct_label
    ).all()
