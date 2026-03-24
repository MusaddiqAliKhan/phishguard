"""
API integration tests for PhishGuard.

Tests the Flask routes using a test client with pre-loaded mock models.
"""

import json

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.api.app import create_app
from src.database.models_db import Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


def _make_dummy_pipeline():
    """Create a minimal trained pipeline for testing (does not need real data)."""
    from src.features.url_extractor import get_feature_names
    n_features = len(get_feature_names())
    X = np.random.rand(20, n_features)
    y = np.array([0] * 10 + [1] * 10)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=5, use_label_encoder=False,
                              eval_metric="logloss", random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def app():
    """Create a test Flask app with in-memory DB and dummy models."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    dummy_url_pipeline = _make_dummy_pipeline()

    config = {
        "TESTING": True,
        "JWT_SECRET_KEY": "test-secret",
        "DB_SESSION": session_factory,
        "URL_PIPELINE": dummy_url_pipeline,
        "EMAIL_PIPELINE": None,
        "URL_EXPLAINER": None,
        "EMAIL_EXPLAINER": None,
    }
    app = create_app(config)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers(client):
    """Get a valid JWT token and return it as an auth header."""
    resp = client.post(
        "/auth/token",
        json={"username": "analyst", "password": "phishguard2024"},
        content_type="application/json",
    )
    token = resp.get_json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestAuth:

    def test_get_token_valid_credentials(self, client):
        resp = client.post("/auth/token", json={"username": "analyst", "password": "phishguard2024"})
        assert resp.status_code == 200
        assert "access_token" in resp.get_json()

    def test_get_token_invalid_credentials(self, client):
        resp = client.post("/auth/token", json={"username": "analyst", "password": "wrong"})
        assert resp.status_code == 401

    def test_whoami_requires_auth(self, client):
        resp = client.get("/auth/whoami")
        assert resp.status_code == 401

    def test_whoami_with_valid_token(self, client, auth_headers):
        resp = client.get("/auth/whoami", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.get_json()["username"] == "analyst"


class TestHealth:

    def test_health_check(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "ok"


class TestURLRoutes:

    def test_analyze_url_requires_auth(self, client):
        resp = client.post("/api/v1/analyze/url", json={"url": "http://test.com"})
        assert resp.status_code == 401

    def test_analyze_url_missing_body(self, client, auth_headers):
        resp = client.post("/api/v1/analyze/url", json={}, headers=auth_headers)
        assert resp.status_code == 400

    def test_analyze_url_returns_prediction(self, client, auth_headers):
        resp = client.post(
            "/api/v1/analyze/url",
            json={"url": "http://paypal-login.verify-account.xyz/secure"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "verdict" in data
        assert data["verdict"] in ("PHISHING", "LEGITIMATE")
        assert 0.0 <= data["confidence"] <= 1.0

    def test_batch_analyze_url(self, client, auth_headers):
        resp = client.post(
            "/api/v1/analyze/url/batch",
            json={"urls": ["https://google.com", "http://paypal-login.xyz"]},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["count"] == 2
        assert len(data["results"]) == 2

    def test_batch_too_large(self, client, auth_headers):
        resp = client.post(
            "/api/v1/analyze/url/batch",
            json={"urls": ["http://test.com"] * 501},
            headers=auth_headers,
        )
        assert resp.status_code == 400


class TestFeedback:

    def test_submit_feedback(self, client, auth_headers):
        resp = client.post(
            "/api/v1/feedback",
            json={
                "mode": "url",
                "input": "http://test.com",
                "model_label": 1,
                "correct_label": 0,
                "note": "This is a test",
            },
            headers=auth_headers,
        )
        assert resp.status_code == 201
        assert "feedback_id" in resp.get_json()

    def test_submit_feedback_invalid_mode(self, client, auth_headers):
        resp = client.post(
            "/api/v1/feedback",
            json={"mode": "invalid", "input": "x", "model_label": 1, "correct_label": 0},
            headers=auth_headers,
        )
        assert resp.status_code == 400
