"""
Human-readable explanation report generator.

Translates raw LIME output (feature weights) into analyst-friendly sentences.
The goal is to produce output that a security analyst can read without
knowing anything about machine learning.

Example output:
  "High URL entropy (score: 8.7) strongly suggests obfuscation. [+0.34]
   Suspicious TLD '.xyz' is commonly used in phishing campaigns. [+0.21]
   URL contains brand name 'paypal' in subdomain, not registered domain. [+0.19]"
"""

from typing import List, Tuple


# Maps feature names to analyst-friendly descriptions
FEATURE_DESCRIPTIONS = {
    # URL features
    "url_length": "URL length (longer URLs are more suspicious)",
    "hostname_length": "Hostname length",
    "path_length": "Path length",
    "query_length": "Query string length",
    "dot_count": "Number of dots in URL",
    "hyphen_count": "Number of hyphens (attackers use these to fake subdomains)",
    "underscore_count": "Number of underscores",
    "slash_count": "Number of slashes (deep paths are suspicious)",
    "at_count": "@ symbol count (used to obfuscate the real domain)",
    "equals_count": "Equals signs (query parameter count signal)",
    "ampersand_count": "Ampersands (many params = suspicious redirect)",
    "percent_count": "Percent encoding (obfuscation technique)",
    "tilde_count": "Tilde characters",
    "digit_count": "Digit count in URL",
    "special_char_count": "Special character count",
    "subdomain_depth": "Subdomain depth (deeper = more suspicious)",
    "has_ip": "Host is an IP address instead of a domain name",
    "has_https": "Uses HTTPS (legitimate sites almost always do)",
    "is_url_shortener": "Uses a URL shortener to hide the real destination",
    "full_url_entropy": "URL character entropy (high entropy = random/obfuscated characters)",
    "hostname_entropy": "Hostname entropy (randomness in the domain name)",
    "path_entropy": "Path entropy",
    "tld_is_high_risk": "Top-level domain is commonly abused in phishing (.xyz, .tk, etc.)",
    "brand_in_url": "Recognisable brand name appears in the URL",
    "brand_count": "Number of brand names in URL (typosquatting signal)",
    "has_typosquatting": "Brand name appears in subdomain but not the registered domain",
    "query_param_count": "Number of query parameters",
    "has_suspicious_words": "URL contains suspicious keywords (login, verify, secure, etc.)",
    "digit_ratio": "Proportion of digits in URL",
    "path_to_url_ratio": "Path length as a proportion of total URL",
    "hostname_to_url_ratio": "Hostname as proportion of total URL",
    "query_to_url_ratio": "Query string proportion",
    # Email features
    "body_length": "Email body length",
    "body_word_count": "Word count in email body",
    "header_length": "Email header size",
    "url_count": "Number of URLs in email body",
    "has_url": "Email contains URLs",
    "unique_url_domains": "Number of unique domains linked (many = suspicious)",
    "has_html": "Email contains HTML markup",
    "html_tag_count": "Number of HTML tags",
    "phishing_keyword_count": "Count of known phishing keywords",
    "urgency_word_count": "Count of urgency/pressure words",
    "has_phishing_keywords": "Email contains known phishing phrases",
    "has_urgency": "Email uses urgency language to pressure the recipient",
    "exclamation_count": "Number of exclamation marks",
    "question_count": "Number of question marks",
    "excessive_punctuation": "Instances of excessive punctuation (!! or ??)",
    "all_caps_word_count": "SHOUTED words (common in phishing)",
    "email_address_count": "Number of email addresses in body",
    "generic_salutation": "Uses generic salutation (Dear Customer) instead of recipient's name",
    "has_reply_to": "Has a Reply-To header",
    "has_return_path": "Has a Return-Path header",
    "has_spf": "SPF authentication present in headers",
    "has_dkim": "DKIM authentication present in headers",
    "domain_mismatch": "From and Reply-To domains do not match (email spoofing signal)",
    "digit_ratio": "Proportion of digits in body",
    "uppercase_ratio": "Proportion of uppercase characters",
    "url_density": "URL frequency per word",
}


def _extract_feature_name(lime_label: str) -> str:
    """
    Extract the base feature name from a LIME condition string.
    LIME returns strings like 'full_url_entropy > 4.50' or 'has_ip <= 0.50'.
    We want just 'full_url_entropy' or 'has_ip'.
    """
    for op in [" > ", " <= ", " < ", " >= ", " = "]:
        if op in lime_label:
            return lime_label.split(op)[0].strip()
    return lime_label.strip()


def generate_url_report(lime_results: dict) -> dict:
    """
    Convert raw LIME URL explanation to an analyst-readable report.

    Parameters
    ----------
    lime_results : dict from explain_url_prediction()

    Returns
    -------
    dict with:
        verdict      : str  — "PHISHING" or "LEGITIMATE"
        confidence   : str  — e.g. "94.3%"
        risk_factors : list — top features pushing toward phishing (positive weight)
        trust_factors: list — top features pushing toward legitimate (negative weight)
        raw          : list — raw LIME (feature_condition, weight) tuples
    """
    verdict = "PHISHING" if lime_results["prediction"] == 1 else "LEGITIMATE"
    confidence_pct = f"{lime_results['confidence'] * 100:.1f}%"

    risk_factors = []
    trust_factors = []

    for condition, weight in lime_results["top_features"]:
        feature_name = _extract_feature_name(condition)
        description = FEATURE_DESCRIPTIONS.get(feature_name, feature_name.replace("_", " "))
        entry = {
            "feature": feature_name,
            "condition": condition,
            "weight": round(weight, 4),
            "description": description,
            "direction": "phishing" if weight > 0 else "legitimate",
        }
        if weight > 0:
            risk_factors.append(entry)
        else:
            trust_factors.append(entry)

    # Sort by absolute weight descending
    risk_factors.sort(key=lambda x: abs(x["weight"]), reverse=True)
    trust_factors.sort(key=lambda x: abs(x["weight"]), reverse=True)

    return {
        "verdict": verdict,
        "confidence": confidence_pct,
        "local_model_accuracy": lime_results["local_accuracy"],
        "risk_factors": risk_factors,
        "trust_factors": trust_factors,
        "raw": lime_results["top_features"],
    }


def generate_email_report(lime_results: dict) -> dict:
    """
    Convert raw LIME email explanation to an analyst-readable report.
    Same structure as generate_url_report().
    """
    return generate_url_report(lime_results)


def format_report_text(report: dict) -> str:
    """
    Format a report dict as a readable multi-line string for display in the dashboard.

    Example output:
        VERDICT: PHISHING (confidence: 94.3%)

        Top risk factors (pushing toward PHISHING):
          [+0.34] URL character entropy is high — suggests obfuscated/random characters
          [+0.21] Top-level domain is commonly abused in phishing (.xyz, .tk, etc.)

        Trust signals (pushing toward LEGITIMATE):
          [-0.12] URL uses HTTPS
    """
    lines = [
        f"VERDICT: {report['verdict']} (confidence: {report['confidence']})",
        "",
    ]

    if report["risk_factors"]:
        lines.append("Top risk factors (pushing toward PHISHING):")
        for f in report["risk_factors"][:5]:
            lines.append(f"  [+{f['weight']:.3f}] {f['description']}")
        lines.append("")

    if report["trust_factors"]:
        lines.append("Trust signals (pushing toward LEGITIMATE):")
        for f in report["trust_factors"][:3]:
            lines.append(f"  [{f['weight']:.3f}] {f['description']}")

    return "\n".join(lines)
