"""
Unit tests for URL feature extraction.

Tests cover: known phishing patterns, known legitimate patterns,
edge cases (empty strings, IP addresses, URL shorteners).
"""

import pytest
from src.features.url_extractor import extract_url_features, get_feature_names


class TestURLFeatures:

    def test_feature_names_consistent(self):
        """Feature dict keys must always match get_feature_names()."""
        features = extract_url_features("https://google.com")
        assert set(features.keys()) == set(get_feature_names())

    def test_all_features_are_floats(self):
        features = extract_url_features("https://google.com")
        for name, val in features.items():
            assert isinstance(val, float), f"{name} is not a float: {type(val)}"

    def test_https_detection(self):
        https = extract_url_features("https://google.com")
        http = extract_url_features("http://google.com")
        assert https["has_https"] == 1.0
        assert http["has_https"] == 0.0

    def test_ip_address_detection(self):
        ip_url = extract_url_features("http://192.168.1.1/login")
        domain_url = extract_url_features("http://google.com/login")
        assert ip_url["has_ip"] == 1.0
        assert domain_url["has_ip"] == 0.0

    def test_high_risk_tld_detection(self):
        risky = extract_url_features("http://paypal-verify.xyz/login")
        safe = extract_url_features("https://paypal.com/login")
        assert risky["tld_is_high_risk"] == 1.0
        assert safe["tld_is_high_risk"] == 0.0

    def test_brand_typosquatting(self):
        typo = extract_url_features("http://paypal-login.verify-account.com/secure")
        legit = extract_url_features("https://paypal.com/login")
        # Brand appears in subdomain/path but not registered domain
        assert typo["brand_in_url"] == 1.0

    def test_url_shortener_detection(self):
        short = extract_url_features("http://bit.ly/3xK9mP")
        long_url = extract_url_features("https://google.com/search?q=test")
        assert short["is_url_shortener"] == 1.0
        assert long_url["is_url_shortener"] == 0.0

    def test_suspicious_words(self):
        suspicious = extract_url_features("http://fake.com/login/verify-account")
        clean = extract_url_features("http://news.bbc.co.uk/article/123")
        assert suspicious["has_suspicious_words"] == 1.0
        assert clean["has_suspicious_words"] == 0.0

    def test_entropy_increases_with_randomness(self):
        structured = extract_url_features("https://google.com/search")
        random_url = extract_url_features("https://xK9mPqR2vLzJ4.xyz/aB3cD7")
        assert random_url["full_url_entropy"] > structured["full_url_entropy"]

    def test_empty_url_returns_zero_vector(self):
        features = extract_url_features("")
        assert all(v == 0.0 for v in features.values())

    def test_subdomain_depth(self):
        deep = extract_url_features("http://a.b.c.evil.com/path")
        shallow = extract_url_features("http://google.com/path")
        assert deep["subdomain_depth"] > shallow["subdomain_depth"]

    def test_ratios_between_zero_and_one(self):
        features = extract_url_features("https://paypal-login.verify-account.xyz/secure?token=abc123")
        for ratio_feat in ["digit_ratio", "path_to_url_ratio", "hostname_to_url_ratio", "query_to_url_ratio"]:
            val = features[ratio_feat]
            assert 0.0 <= val <= 1.0, f"{ratio_feat}={val} out of [0,1]"
