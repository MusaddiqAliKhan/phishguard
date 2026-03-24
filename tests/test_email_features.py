"""
Unit tests for email feature extraction.
"""

import pytest
from src.features.email_extractor import extract_email_features, get_email_feature_names

PHISHING_EMAIL = """From: security@paypa1.com
Reply-To: attacker@evil.ru
Subject: URGENT: Account Suspended

Dear Customer,

Your account has been suspended! Click here IMMEDIATELY to verify:
http://paypa1-verify.xyz/login

ACT NOW or your account will be CLOSED!!!

PayPal Security"""

LEGIT_EMAIL = """From: newsletter@bbc.co.uk
Subject: Today's top stories

Hello,

Here are today's headlines from BBC News.
Visit our website for full coverage.

BBC News Team"""


class TestEmailFeatures:

    def test_feature_names_consistent(self):
        features = extract_email_features(PHISHING_EMAIL)
        assert set(features.keys()) == set(get_email_feature_names())

    def test_all_features_are_floats(self):
        features = extract_email_features(PHISHING_EMAIL)
        for name, val in features.items():
            assert isinstance(val, float), f"{name} is not float: {type(val)}"

    def test_phishing_keywords_detected(self):
        phishing_feat = extract_email_features(PHISHING_EMAIL)
        legit_feat = extract_email_features(LEGIT_EMAIL)
        assert phishing_feat["has_phishing_keywords"] == 1.0
        assert legit_feat["has_phishing_keywords"] == 0.0

    def test_urgency_detection(self):
        phishing_feat = extract_email_features(PHISHING_EMAIL)
        assert phishing_feat["has_urgency"] == 1.0

    def test_domain_mismatch_detection(self):
        features = extract_email_features(PHISHING_EMAIL)
        # From: paypa1.com, Reply-To: evil.ru — these should not match
        assert features["domain_mismatch"] == 1.0

    def test_no_domain_mismatch_for_legit(self):
        legit = """From: hello@example.com
Reply-To: hello@example.com

Message body here."""
        features = extract_email_features(legit)
        assert features["domain_mismatch"] == 0.0

    def test_url_detection(self):
        phishing_feat = extract_email_features(PHISHING_EMAIL)
        assert phishing_feat["has_url"] == 1.0
        assert phishing_feat["url_count"] >= 1.0

    def test_generic_salutation(self):
        phishing_feat = extract_email_features(PHISHING_EMAIL)
        assert phishing_feat["generic_salutation"] == 1.0

    def test_exclamation_count(self):
        phishing_feat = extract_email_features(PHISHING_EMAIL)
        assert phishing_feat["exclamation_count"] > 0

    def test_empty_email(self):
        features = extract_email_features("")
        assert features["body_length"] == 0.0
        assert features["url_count"] == 0.0

    def test_html_detection(self):
        html_email = "From: test@test.com\n\n<html><body><b>Click here</b></body></html>"
        plain_email = "From: test@test.com\n\nPlain text body."
        assert extract_email_features(html_email)["has_html"] == 1.0
        assert extract_email_features(plain_email)["has_html"] == 0.0
