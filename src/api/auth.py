"""
JWT authentication for the PhishGuard API.

Why authenticate a phishing detection API?
  If adversaries can query your API freely, they can test their phishing URLs
  until they find variants your model misses — essentially using your own
  detector to tune their evasion. JWT authentication prevents this.

Usage:
  1. POST /auth/token with {"username": "...", "password": "..."}
  2. Use the returned JWT as: Authorization: Bearer <token>
  3. All /api/v1/* endpoints require this header.
"""

import os

from flask import Blueprint, jsonify, request
from flask_jwt_extended import create_access_token, get_jwt_identity, jwt_required

auth_bp = Blueprint("auth", __name__)

# In production, these would come from a database.
# For portfolio demo purposes, use environment variables.
DEMO_USERS = {
    os.environ.get("DEMO_USERNAME", "analyst"): os.environ.get("DEMO_PASSWORD", "phishguard2024"),
}


@auth_bp.route("/auth/token", methods=["POST"])
def get_token():
    """
    Issue a JWT access token.

    Request body (JSON):
        { "username": "analyst", "password": "phishguard2024" }

    Response:
        { "access_token": "<jwt>" }
    """
    data = request.get_json(silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")

    if DEMO_USERS.get(username) != password:
        return jsonify({"error": "Invalid credentials"}), 401

    token = create_access_token(identity=username)
    return jsonify({"access_token": token}), 200


@auth_bp.route("/auth/whoami", methods=["GET"])
@jwt_required()
def whoami():
    """Return the identity of the currently authenticated user."""
    return jsonify({"username": get_jwt_identity()}), 200
