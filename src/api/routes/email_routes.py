"""
Email analysis API endpoints.

POST /api/v1/analyze/email
    Body: { "email": "<raw email text>" }
    Returns: prediction + LIME explanation
"""

import numpy as np
from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from src.database.queries import log_prediction
from src.explainability.lime_email import explain_email_prediction
from src.explainability.report_generator import generate_email_report
from src.features.email_extractor import extract_email_features, get_email_feature_names

email_bp = Blueprint("email", __name__)


@email_bp.route("/api/v1/analyze/email", methods=["POST"])
@jwt_required()
def analyze_email():
    """
    Classify a raw email as phishing or legitimate with LIME explanation.

    Request:
        { "email": "From: fake@scammer.ru\\n\\nDear Customer, verify your account now!" }

    Response:
        {
            "verdict": "PHISHING",
            "confidence": 0.887,
            "explanation": { ... }
        }
    """
    data = request.get_json(silent=True) or {}
    raw_email = data.get("email", "").strip()

    if not raw_email:
        return jsonify({"error": "Missing 'email' field in request body"}), 400

    pipeline = current_app.config["EMAIL_PIPELINE"]
    explainer = current_app.config["EMAIL_EXPLAINER"]
    db_session = current_app.config["DB_SESSION"]()

    feature_dict = extract_email_features(raw_email)
    feature_names = get_email_feature_names()
    feature_vector = np.array([feature_dict[name] for name in feature_names])

    proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
    phishing_prob = float(proba[1])
    label = int(phishing_prob >= 0.5)
    verdict = "PHISHING" if label == 1 else "LEGITIMATE"

    lime_result = explain_email_prediction(explainer, pipeline, feature_vector)
    report = generate_email_report(lime_result)

    log_prediction(
        session=db_session,
        mode="email",
        input_text=raw_email[:500],  # Truncate for DB storage
        predicted_label=label,
        confidence=phishing_prob,
        verdict=verdict,
        api_user=get_jwt_identity(),
    )
    db_session.close()

    return jsonify({
        "verdict": verdict,
        "confidence": round(phishing_prob, 4),
        "explanation": report,
    }), 200
