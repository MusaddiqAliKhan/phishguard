# Model Card — PhishGuard

## Model Description

**PhishGuard** includes two XGBoost classifiers:
1. **URL Model** — classifies URLs as phishing or legitimate using 32 lexical features
2. **Email Model** — classifies emails using 26 structural and content features

Both models use sklearn Pipelines (StandardScaler → XGBClassifier) and are explained
using LIME (Local Interpretable Model-agnostic Explanations).

**Architecture**: XGBoost gradient-boosted decision trees
**Framework**: scikit-learn Pipeline + XGBoost
**Output**: Binary classification (0=legitimate, 1=phishing) + probability score

---

## Intended Use

| Use Case | Supported? |
|----------|-----------|
| Security analyst triage tool | ✅ Yes |
| SOC phishing alert classification | ✅ Yes |
| Real-time email gateway filtering | ⚠️ With caution — see limitations |
| Autonomous blocking without human review | ❌ No |
| Legal evidence | ❌ No |

---

## Training Data

### URL Model
- **Phishing**: PhishTank verified phishing URLs (~1.2M URLs, community-verified)
- **Legitimate**: Tranco top-1M website list
- **Date range**: Downloads at time of training — see `data/README.md` for instructions
- **Known bias**: PhishTank skews toward English-language phishing. Performance may be
  lower for phishing campaigns targeting non-English speakers.

### Email Model
- **Legitimate**: SpamAssassin easy_ham corpus
- **Phishing/Spam**: SpamAssassin spam corpus
- **Known bias**: Dataset is from 2003. Modern phishing emails are more sophisticated.
  Consider supplementing with more recent phishing corpus data.

---

## Evaluation Results

*Update these values after running `python scripts/train.py`*

### URL Model (5-fold Stratified CV)
| Metric | Value |
|--------|-------|
| ROC-AUC | — |
| F1 (phishing class) | — |
| Precision (phishing) | — |
| Recall (phishing) | — |
| False Positive Rate | — |
| Decision Threshold | — |

### Email Model (5-fold Stratified CV)
| Metric | Value |
|--------|-------|
| ROC-AUC | — |
| F1 (phishing class) | — |
| Precision (phishing) | — |
| Recall (phishing) | — |

---

## Limitations

1. **Lexical features only**: The URL model does not visit URLs or check DNS. A phishing URL
   hosted on a legitimate CDN (e.g., Google Sites, GitHub Pages) may evade detection.

2. **Static email analysis**: The email model does not follow embedded links to check their
   destinations, which limits detection of redirect-chain phishing.

3. **Dataset staleness**: PhishTank data reflects phishing patterns at download time.
   Emerging attack patterns not present in the training set may be missed.

4. **No adversarial hardening**: An attacker who knows the feature set can craft URLs that
   score low on all 32 features. See "Adversarial Robustness" below.

5. **English-language bias**: Training data skews heavily toward English-language phishing.

---

## Adversarial Robustness Notes

**Known evasion techniques** (documented for defensive awareness):

- **URL shortener chains**: A phishing URL hosted behind a legitimate shortener
  (bit.ly → malicious site) defeats the lexical URL classifier.
- **Legitimate hosting abuse**: Hosting phishing pages on Google Forms, Microsoft SharePoint,
  or GitHub Pages satisfies HTTPS, low-entropy hostname, and legitimate TLD checks.
- **Zero-day typosquatting**: Brands not in the `TARGETED_BRANDS` list are not detected.
- **Email HTML obfuscation**: Splitting keywords across HTML spans defeats keyword matching.

These limitations are inherent to static/lexical analysis. Production systems should layer
this with sandbox detonation, DNS reputation lookups, and behavioral analysis.

---

## Ethical Considerations

- **False positives**: Legitimate URLs flagged as phishing could cause harm if used
  for automated blocking. Always maintain a human-in-the-loop review process.
- **Misuse**: This tool is designed for **defensive** security. Using it to test phishing
  campaigns for evasion is a misuse of this software.
- **Privacy**: The prediction log stores input URLs and emails. Ensure your deployment
  complies with applicable data privacy regulations.

---

## Citation

If you use PhishGuard in research, please cite the datasets used:
- PhishTank: https://phishtank.org
- Tranco: Le Pochat et al., "Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation", NDSS 2019
- SpamAssassin Corpus: Apache SpamAssassin Project
