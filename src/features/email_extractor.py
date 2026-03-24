"""
Email feature extraction for phishing/spam detection.

Extracts structural and content-based features from raw email text.
Designed to work with the SpamAssassin corpus format (plain text emails).
"""

import re
from typing import Dict, List

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CAPITAL_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
EXCESSIVE_PUNCT_RE = re.compile(r"[!?]{2,}")

PHISHING_KEYWORDS = [
    "verify your account", "confirm your identity", "update your information",
    "click here", "act now", "urgent", "immediately", "suspended",
    "limited time", "you have won", "prize", "lottery", "inheritance",
    "bank account", "wire transfer", "password", "login credentials",
    "credit card", "billing information", "unusual activity",
    "unauthorized access", "security alert", "dear customer", "dear user",
    "dear member", "valued customer", "bitcoin", "cryptocurrency",
]

URGENCY_WORDS = [
    "urgent", "immediately", "asap", "act now", "expires", "deadline",
    "limited time", "today only", "warning", "alert", "critical",
    "important notice", "final notice",
]


def _split_headers_body(raw_email: str):
    """Split raw email into headers string and body string."""
    parts = re.split(r"\n\n|\r\n\r\n", raw_email, maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "", raw_email


def extract_email_features(raw_email: str) -> Dict[str, float]:
    """
    Extract numerical features from a raw email string.

    Parameters
    ----------
    raw_email : str
        Full email text including headers and body.

    Returns
    -------
    Dict[str, float]
        Feature name to numeric value.
    """
    headers_raw, body = _split_headers_body(raw_email)
    body_clean = HTML_TAG_RE.sub(" ", body)
    body_clean_lower = body_clean.lower()

    urls_in_body = URL_RE.findall(body)
    url_count = len(urls_in_body)

    domains_in_urls = set()
    for u in urls_in_body:
        m = re.search(r"https?://([^/\s]+)", u)
        if m:
            domains_in_urls.add(m.group(1).lower())

    body_word_count = len(body_clean.split())
    char_count = max(len(body_clean), 1)

    # Detect domain mismatch between From and Reply-To (email spoofing signal)
    from_match = re.search(r"^From:.*?@([\w.\-]+)", headers_raw, re.MULTILINE | re.IGNORECASE)
    reply_match = re.search(r"^Reply-To:.*?@([\w.\-]+)", headers_raw, re.MULTILINE | re.IGNORECASE)
    domain_mismatch = 0.0
    if from_match and reply_match:
        domain_mismatch = float(from_match.group(1).lower() != reply_match.group(1).lower())

    return {
        "body_length": float(len(body)),
        "body_word_count": float(body_word_count),
        "header_length": float(len(headers_raw)),
        "url_count": float(url_count),
        "has_url": float(url_count > 0),
        "unique_url_domains": float(len(domains_in_urls)),
        "has_html": float(bool(HTML_TAG_RE.search(body))),
        "html_tag_count": float(len(HTML_TAG_RE.findall(body))),
        "phishing_keyword_count": float(sum(1 for kw in PHISHING_KEYWORDS if kw in body_clean_lower)),
        "urgency_word_count": float(sum(1 for w in URGENCY_WORDS if w in body_clean_lower)),
        "has_phishing_keywords": float(any(kw in body_clean_lower for kw in PHISHING_KEYWORDS)),
        "has_urgency": float(any(w in body_clean_lower for w in URGENCY_WORDS)),
        "exclamation_count": float(body.count("!")),
        "question_count": float(body.count("?")),
        "excessive_punctuation": float(len(EXCESSIVE_PUNCT_RE.findall(body))),
        "all_caps_word_count": float(len(CAPITAL_WORD_RE.findall(body_clean))),
        "email_address_count": float(len(EMAIL_RE.findall(raw_email))),
        "generic_salutation": float(any(
            p in body_clean_lower
            for p in ["dear customer", "dear user", "dear member", "dear account holder"]
        )),
        "has_reply_to": float("reply-to:" in headers_raw.lower()),
        "has_return_path": float("return-path:" in headers_raw.lower()),
        "has_spf": float("spf" in headers_raw.lower()),
        "has_dkim": float("dkim" in headers_raw.lower()),
        "domain_mismatch": domain_mismatch,
        "digit_ratio": sum(1 for c in body_clean if c.isdigit()) / char_count,
        "uppercase_ratio": sum(1 for c in body_clean if c.isupper()) / char_count,
        "url_density": url_count / max(body_word_count, 1),
    }


def get_email_feature_names() -> List[str]:
    """Return the canonical ordered list of email feature names."""
    return list(extract_email_features("").keys())


def emails_to_feature_matrix(emails: List[str]):
    """Convert a list of raw email strings to a numpy feature matrix."""
    import numpy as np
    feature_names = get_email_feature_names()
    rows = []
    for email in emails:
        feats = extract_email_features(email)
        rows.append([feats[name] for name in feature_names])
    return np.array(rows, dtype=float)
