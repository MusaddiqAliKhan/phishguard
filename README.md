# PhishGuard

**PhishGuard** is a machine learning system that detects phishing URLs and emails using XGBoost classifiers with LIME-based explainability — giving security analysts human-readable reasons for every prediction.

![CI](https://github.com/yourusername/phishguard/actions/workflows/ci.yml/badge.svg)

---

## Features

- **Dual-mode detection**: Classifies both URLs (32 lexical features) and emails (26 structural features)
- **Explainable AI**: Every prediction includes a LIME explanation in analyst-friendly language
- **JWT-protected API**: Prevents adversaries from using the API to tune evasion
- **Analyst feedback loop**: Corrections stored in SQLite for model improvement
- **Batch analysis**: Upload a CSV, analyze thousands of URLs at once
- **One-command deployment**: `docker-compose up`

---

## Quick Start

### 1. Clone and install
```bash
git clone https://github.com/yourusername/phishguard.git
cd phishguard
pip install -r requirements.txt
```

### 2. Download data and train models
```bash
# Follow data/README.md to download PhishTank + Tranco + SpamAssassin
python scripts/train.py --mode both
```

### 3. Run with Docker
```bash
docker-compose up
```

- **API**: http://localhost:5000
- **Dashboard**: http://localhost:8501

### 4. Get an API token and analyze a URL
```bash
# Get JWT token
curl -X POST http://localhost:5000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "analyst", "password": "phishguard2024"}'

# Analyze a URL
curl -X POST http://localhost:5000/api/v1/analyze/url \
  -H "Authorization: Bearer <your_token>" \
  -H "Content-Type: application/json" \
  -d '{"url": "http://paypal-login.verify-account.xyz/secure"}'
```

---

## Project Structure

```
phishguard/
├── src/
│   ├── features/          # URL + email feature extraction
│   ├── models/            # XGBoost training + evaluation
│   ├── explainability/    # LIME wrappers + report generator
│   ├── api/               # Flask REST API (JWT auth, rate limiting)
│   └── database/          # SQLAlchemy models + query helpers
├── dashboard/             # Streamlit analyst dashboard
├── tests/                 # pytest unit + integration tests
├── scripts/               # train.py CLI
├── data/                  # Raw + processed data (see data/README.md)
├── models/artifacts/      # Trained model files (gitignored)
├── docker-compose.yml
├── Dockerfile
├── MODEL_CARD.md
└── SECURITY.md
```

---

## API Reference

All `/api/v1/*` endpoints require `Authorization: Bearer <token>`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/token` | Get JWT token |
| GET | `/health` | Health check |
| POST | `/api/v1/analyze/url` | Classify a URL |
| POST | `/api/v1/analyze/url/batch` | Classify up to 500 URLs |
| POST | `/api/v1/analyze/email` | Classify a raw email |
| POST | `/api/v1/feedback` | Submit analyst correction |
| GET | `/api/v1/feedback` | View corrections |

### Example response: `POST /api/v1/analyze/url`
```json
{
  "url": "http://paypal-login.verify-account.xyz/secure",
  "verdict": "PHISHING",
  "confidence": 0.943,
  "explanation": {
    "verdict": "PHISHING",
    "confidence": "94.3%",
    "risk_factors": [
      {
        "feature": "tld_is_high_risk",
        "weight": 0.34,
        "description": "Top-level domain is commonly abused in phishing (.xyz, .tk, etc.)"
      },
      {
        "feature": "has_typosquatting",
        "weight": 0.21,
        "description": "Brand name appears in subdomain but not the registered domain"
      }
    ],
    "trust_factors": []
  }
}
```

---

## Adversarial Robustness Notes

This model uses **lexical features only** — it analyzes the URL or email text without visiting links or checking DNS. Known evasion techniques include:

- **Legitimate hosting abuse**: Hosting phishing pages on Google Sites or GitHub Pages satisfies HTTPS and TLD checks
- **URL shortener chains**: A legitimate shortener pointing to a phishing page defeats URL-level analysis
- **HTML obfuscation**: Splitting keywords across HTML spans defeats email keyword matching

These limitations are inherent to static/lexical analysis and are documented in [MODEL_CARD.md](MODEL_CARD.md). Production deployments should layer this with sandbox detonation and DNS reputation lookups.

---

## Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML | XGBoost, scikit-learn, imbalanced-learn |
| Explainability | LIME |
| API | Flask, Flask-JWT-Extended, Flask-Limiter |
| Dashboard | Streamlit, Plotly |
| Database | SQLite, SQLAlchemy |
| Infra | Docker, Docker Compose |
| CI | GitHub Actions |

---

## Dataset Sources

- **PhishTank** — community-verified phishing URLs (https://phishtank.org)
- **Tranco** — research-grade top-1M legitimate websites (https://tranco-list.eu)
- **SpamAssassin Corpus** — labeled spam/ham emails (https://spamassassin.apache.org)

---

## License

MIT License. See [LICENSE](LICENSE) for details.
