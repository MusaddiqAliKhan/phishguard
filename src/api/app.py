"""
Flask application factory for PhishGuard API.

Uses the app factory pattern — create_app() returns a configured Flask app.
This pattern makes the app easy to test (you can create isolated test instances)
and supports different configs for dev/test/production.

Architecture:
  - Flask-JWT-Extended handles authentication (Bearer token)
  - Flask-Limiter caps requests per minute to prevent abuse
  - Models are loaded once at startup and stored in app.config
  - SQLAlchemy session factory is stored in app.config
"""

import os

import joblib
from flask import Flask, jsonify
from flask_jwt_extended import JWTManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from src.api.auth import auth_bp
from src.api.routes.email_routes import email_bp
from src.api.routes.feedback_routes import feedback_bp
from src.api.routes.url_routes import url_bp
from src.database.models_db import get_engine, get_session_factory, init_db


def create_app(config: dict = None) -> Flask:
    """
    Create and configure the Flask application.

    Parameters
    ----------
    config : dict, optional
        Override default config values (useful for testing).

    Returns
    -------
    Flask app instance
    """
    app = Flask(__name__)

    # --- Configuration ---
    app.config["JWT_SECRET_KEY"] = os.environ.get("JWT_SECRET_KEY", "change-me-in-production")
    app.config["JWT_ACCESS_TOKEN_EXPIRES"] = 3600  # 1 hour
    app.config["DB_URL"] = os.environ.get("DATABASE_URL", "sqlite:///phishguard.db")
    app.config["URL_MODEL_PATH"] = os.environ.get("URL_MODEL_PATH", "models/artifacts/url_model.joblib")
    app.config["EMAIL_MODEL_PATH"] = os.environ.get("EMAIL_MODEL_PATH", "models/artifacts/email_model.joblib")
    app.config["URL_EXPLAINER_PATH"] = os.environ.get("URL_EXPLAINER_PATH", "models/artifacts/url_explainer.joblib")
    app.config["EMAIL_EXPLAINER_PATH"] = os.environ.get("EMAIL_EXPLAINER_PATH", "models/artifacts/email_explainer.joblib")

    if config:
        app.config.update(config)

    # --- Extensions ---
    JWTManager(app)

    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=["100 per minute"],
        storage_uri="memory://",
    )

    # --- Database ---
    engine = init_db(app.config["DB_URL"])
    session_factory = get_session_factory(engine)
    app.config["DB_SESSION"] = session_factory

    # --- Load models ---
    _load_models(app)

    # --- Register blueprints ---
    app.register_blueprint(auth_bp)
    app.register_blueprint(url_bp)
    app.register_blueprint(email_bp)
    app.register_blueprint(feedback_bp)

    # --- Health check ---
    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "service": "phishguard"}), 200

    # --- Error handlers ---
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(429)
    def rate_limited(e):
        return jsonify({"error": "Rate limit exceeded. Max 100 requests/minute."}), 429

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app


def _load_models(app: Flask) -> None:
    """
    Load trained models and explainers into app.config.

    If model files don't exist (not yet trained), set to None.
    The API routes check for None and return a 503 if models are unavailable.
    """
    for key, path_key in [
        ("URL_PIPELINE", "URL_MODEL_PATH"),
        ("EMAIL_PIPELINE", "EMAIL_MODEL_PATH"),
        ("URL_EXPLAINER", "URL_EXPLAINER_PATH"),
        ("EMAIL_EXPLAINER", "EMAIL_EXPLAINER_PATH"),
    ]:
        path = app.config[path_key]
        if os.path.exists(path):
            app.config[key] = joblib.load(path)
            print(f"  Loaded {key} from {path}")
        else:
            app.config[key] = None
            print(f"  WARNING: {key} not found at {path} — run scripts/train.py first")
