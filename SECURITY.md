# Security Policy

## Responsible Disclosure

If you discover a security vulnerability in PhishGuard, please report it responsibly.

**Do not** open a public GitHub issue for security vulnerabilities.

Contact the maintainer directly with:
- A description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (optional)

## Why This Matters

PhishGuard is a security tool that **must itself be secure**. The API is JWT-protected
specifically because an unauthenticated phishing detection API could be exploited by
adversaries to test their phishing URLs until they find variants that evade detection.

## Known Limitations and Non-Issues

The following are **by design**, not vulnerabilities:

- **Demo credentials in environment variables**: In production, replace with a real user database.
- **SQLite database**: Suitable for single-instance deployment. Replace with PostgreSQL for multi-instance.
- **Model not adversarially hardened**: The model can be evaded by sophisticated attackers
  who know the feature set. See `README.md#adversarial-robustness` for details.

## Supported Versions

| Version | Supported |
|---------|-----------|
| latest  | Yes       |
