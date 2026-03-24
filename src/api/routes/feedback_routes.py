"""
Analyst feedback endpoints.

POST /api/v1/feedback
    Allows an analyst to correct a model prediction.
    These corrections are stored and can be used to retrain the model.

GET /api/v1/feedback
    Returns all stored feedback (for dashboard display).
"""

from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from src.database.queries import get_feedback_for_retraining, log_feedback

feedback_bp = Blueprint("feedback", __name__)


@feedback_bp.route("/api/v1/feedback", methods=["POST"])
@jwt_required()
def submit_feedback():
    """
    Submit an analyst correction.

    Request:
        {
            "mode": "url",
            "input": "http://paypal-login.verify.xyz",
            "model_label": 1,
            "correct_label": 0,
            "note": "This is a legitimate test URL from our red team",
            "prediction_id": 42   // optional
        }

    Response:
        { "message": "Feedback recorded", "feedback_id": 7 }
    """
    data = request.get_json(silent=True) or {}

    required = ["mode", "input", "model_label", "correct_label"]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    mode = data["mode"]
    if mode not in ("url", "email"):
        return jsonify({"error": "mode must be 'url' or 'email'"}), 400

    if data["correct_label"] not in (0, 1) or data["model_label"] not in (0, 1):
        return jsonify({"error": "Labels must be 0 (legitimate) or 1 (phishing)"}), 400

    db_session = current_app.config["DB_SESSION"]()
    fb = log_feedback(
        session=db_session,
        mode=mode,
        input_text=str(data["input"]),
        model_label=int(data["model_label"]),
        correct_label=int(data["correct_label"]),
        analyst_note=data.get("note"),
        analyst_id=get_jwt_identity(),
        prediction_id=data.get("prediction_id"),
    )
    db_session.close()

    return jsonify({"message": "Feedback recorded", "feedback_id": fb.id}), 201


@feedback_bp.route("/api/v1/feedback", methods=["GET"])
@jwt_required()
def get_feedback():
    """Return all feedback records where the model was incorrect."""
    db_session = current_app.config["DB_SESSION"]()
    records = get_feedback_for_retraining(db_session)
    db_session.close()

    return jsonify({
        "count": len(records),
        "feedback": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "mode": r.mode,
                "input": r.input_text,
                "model_said": "PHISHING" if r.model_label == 1 else "LEGITIMATE",
                "correct_label": "PHISHING" if r.correct_label == 1 else "LEGITIMATE",
                "note": r.analyst_note,
            }
            for r in records
        ],
    }), 200
