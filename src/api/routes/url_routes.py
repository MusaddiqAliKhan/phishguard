"""
URL analysis API endpoints.

POST /api/v1/analyze/url
    Body: { "url": "https://..." }
    Returns: prediction + LIME explanation
"""

import numpy as np
from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from src.database.queries import log_prediction
from src.explainability.lime_url import explain_url_prediction
from src.explainability.report_generator import generate_url_report
from src.features.url_extractor import extract_url_features, get_feature_names

url_bp = Blueprint("url", __name__)


@url_bp.route("/api/v1/analyze/url", methods=["POST"])
@jwt_required()
def analyze_url():
    """
    Classify a URL as phishing or legitimate and return a LIME explanation.

    Request:
        { "url": "http://paypal-login.verify-account.xyz/secure" }

    Response:
        {
            "url": "...",
            "verdict": "PHISHING",
            "confidence": 0.943,
            "explanation": {
                "verdict": "PHISHING",
                "confidence": "94.3%",
                "risk_factors": [...],
                "trust_factors": [...]
            }
        }
    """
    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "Missing 'url' field in request body"}), 400

    pipeline = current_app.config["URL_PIPELINE"]
    explainer = current_app.config["URL_EXPLAINER"]
    db_session = current_app.config["DB_SESSION"]()

    feature_dict = extract_url_features(url)
    feature_names = get_feature_names()
    feature_vector = np.array([feature_dict[name] for name in feature_names])

    # Get prediction
    proba = pipeline.predict_proba(feature_vector.reshape(1, -1))[0]
    phishing_prob = float(proba[1])
    label = int(phishing_prob >= 0.5)
    verdict = "PHISHING" if label == 1 else "LEGITIMATE"

    # Generate LIME explanation
    lime_result = explain_url_prediction(explainer, pipeline, feature_vector)
    report = generate_url_report(lime_result)

    # Log to database
    log_prediction(
        session=db_session,
        mode="url",
        input_text=url,
        predicted_label=label,
        confidence=phishing_prob,
        verdict=verdict,
        api_user=get_jwt_identity(),
    )
    db_session.close()

    return jsonify({
        "url": url,
        "verdict": verdict,
        "confidence": round(phishing_prob, 4),
        "explanation": report,
    }), 200


@url_bp.route("/api/v1/analyze/url/batch", methods=["POST"])
@jwt_required()
def analyze_url_batch():
    """
    Classify a list of URLs. Returns predictions without LIME (for speed).

    Request:
        { "urls": ["http://...", "http://..."] }

    Response:
        { "results": [{ "url": "...", "verdict": "...", "confidence": 0.0 }, ...] }
    """
    data = request.get_json(silent=True) or {}
    urls = data.get("urls", [])

    if not urls or not isinstance(urls, list):
        return jsonify({"error": "Missing or invalid 'urls' list"}), 400

    if len(urls) > 500:
        return jsonify({"error": "Batch limit is 500 URLs per request"}), 400

    pipeline = current_app.config["URL_PIPELINE"]
    feature_names = get_feature_names()

    results = []
    for url in urls:
        url = str(url).strip()
        feature_dict = extract_url_features(url)
        feature_vector = np.array([[feature_dict[name] for name in feature_names]])
        proba = pipeline.predict_proba(feature_vector)[0]
        phishing_prob = float(proba[1])
        results.append({
            "url": url,
            "verdict": "PHISHING" if phishing_prob >= 0.5 else "LEGITIMATE",
            "confidence": round(phishing_prob, 4),
        })

    return jsonify({"results": results, "count": len(results)}), 200
