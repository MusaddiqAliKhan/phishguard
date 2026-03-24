"""
URL lexical feature extraction for phishing detection.

Extracts 32 features from a URL string without making any network requests.
All features are derived purely from the URL's lexical structure.
"""

import math
import re
import urllib.parse
from typing import Dict, List

import tldextract

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "buff.ly", "adf.ly", "is.gd", "cli.gs", "tiny.cc",
    "su.pr", "snipurl.com", "short.to", "budurl.com",
}

HIGH_RISK_TLDS = {
    "xyz", "top", "club", "online", "site", "website", "space",
    "tech", "info", "biz", "cc", "tk", "ml", "ga", "cf", "gq",
    "pw", "work", "click", "link", "win", "loan", "download",
    "stream", "racing", "party", "trade", "date", "accountant",
}

TARGETED_BRANDS = [
    "paypal", "amazon", "apple", "google", "microsoft", "facebook",
    "instagram", "twitter", "netflix", "chase", "wellsfargo", "bankofamerica",
    "citibank", "ebay", "linkedin", "dropbox", "icloud", "outlook",
    "office365", "gmail", "yahoo", "adobe", "docusign",
]

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "update", "secure", "account",
    "banking", "confirm", "password", "credential", "wallet",
    "alert", "suspended", "unusual", "activity",
]


def _entropy(s: str) -> float:
    """Shannon entropy — measures randomness. High entropy = more suspicious."""
    if not s:
        return 0.0
    counts = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    length = len(s)
    return -sum((v / length) * math.log2(v / length) for v in counts.values())


def _has_ip_address(hostname: str) -> bool:
    """Detect if the host is a raw IP address instead of a domain name."""
    ipv4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
    return bool(ipv4.match(hostname))


def _has_typosquatting(subdomain: str, domain: str) -> bool:
    """
    Detect typosquatting: a brand appears in the subdomain but the
    registered domain is something else (e.g., paypal.fake-verify.com).
    """
    subdomain_lower = subdomain.lower()
    domain_lower = domain.lower()
    for brand in TARGETED_BRANDS:
        if brand in subdomain_lower and brand not in domain_lower:
            return True
    return False


def extract_url_features(url: str) -> Dict[str, float]:
    """
    Extract 32 lexical features from a URL string.

    Parameters
    ----------
    url : str
        Raw URL to analyze.

    Returns
    -------
    Dict[str, float]
        Feature name to numeric value.
    """
    if not url.startswith(("http://", "https://")):
        url_for_parse = "http://" + url
    else:
        url_for_parse = url

    try:
        parsed = urllib.parse.urlparse(url_for_parse)
        extracted = tldextract.extract(url_for_parse)
    except Exception:
        return {name: 0.0 for name in get_feature_names()}

    hostname = parsed.netloc or ""
    path = parsed.path or ""
    query = parsed.query or ""
    url_lower = url.lower()

    url_length = len(url)
    hostname_length = len(hostname)
    path_length = len(path)
    query_length = len(query)
    digit_count = sum(1 for c in url if c.isdigit())
    body_word_count = len(url.split())

    subdomain_depth = len([s for s in extracted.subdomain.split(".") if s]) if extracted.subdomain else 0
    tld = (extracted.suffix or "").lstrip(".")

    brand_count = sum(1 for brand in TARGETED_BRANDS if brand in url_lower)

    return {
        "url_length": float(url_length),
        "hostname_length": float(hostname_length),
        "path_length": float(path_length),
        "query_length": float(query_length),
        "dot_count": float(url.count(".")),
        "hyphen_count": float(url.count("-")),
        "underscore_count": float(url.count("_")),
        "slash_count": float(url.count("/")),
        "at_count": float(url.count("@")),
        "equals_count": float(url.count("=")),
        "ampersand_count": float(url.count("&")),
        "percent_count": float(url.count("%")),
        "tilde_count": float(url.count("~")),
        "digit_count": float(digit_count),
        "special_char_count": float(sum(1 for c in url if not c.isalnum() and c not in "/:.")),
        "subdomain_depth": float(subdomain_depth),
        "has_ip": float(_has_ip_address(hostname.split(":")[0])),
        "has_https": float(url_lower.startswith("https://")),
        "is_url_shortener": float(f"{extracted.domain}.{extracted.suffix}".lower() in URL_SHORTENERS),
        "full_url_entropy": _entropy(url),
        "hostname_entropy": _entropy(hostname),
        "path_entropy": _entropy(path),
        "tld_is_high_risk": float(tld in HIGH_RISK_TLDS),
        "brand_in_url": float(brand_count > 0),
        "brand_count": float(brand_count),
        "has_typosquatting": float(_has_typosquatting(extracted.subdomain, extracted.domain)),
        "query_param_count": float(len(urllib.parse.parse_qs(query))),
        "has_suspicious_words": float(any(w in url_lower for w in SUSPICIOUS_WORDS)),
        "digit_ratio": float(digit_count) / max(url_length, 1),
        "path_to_url_ratio": float(path_length) / max(url_length, 1),
        "hostname_to_url_ratio": float(hostname_length) / max(url_length, 1),
        "query_to_url_ratio": float(query_length) / max(url_length, 1),
    }


def get_feature_names() -> List[str]:
    """Return the canonical ordered list of feature names."""
    return list(extract_url_features("http://example.com").keys())


def urls_to_feature_matrix(urls: List[str]):
    """Convert a list of URLs to a numpy feature matrix."""
    import numpy as np
    feature_names = get_feature_names()
    rows = []
    for url in urls:
        feats = extract_url_features(url)
        rows.append([feats[name] for name in feature_names])
    return np.array(rows, dtype=float)
