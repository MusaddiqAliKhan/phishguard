# Data

Raw data files are **not committed** to this repository (too large, some have ToS restrictions).
Follow the instructions below to download the datasets.

## URL Dataset

**PhishTank** (phishing URLs):
```bash
# Download verified phishing URLs (free, requires registration)
# https://phishtank.org/developer_info.php
# Download: online-valid.csv.gz → data/raw/phishtank/

wget "http://data.phishtank.com/data/online-valid.csv.gz" -O data/raw/phishtank/phishtank.csv.gz
gunzip data/raw/phishtank/phishtank.csv.gz
```

**Tranco** (legitimate URLs — top 1 million sites):
```bash
# https://tranco-list.eu/
wget "https://tranco-list.eu/top-1m.csv.zip" -O data/raw/tranco/tranco.zip
unzip data/raw/tranco/tranco.zip -d data/raw/tranco/
```

## Email Dataset

**SpamAssassin Public Corpus**:
```bash
# https://spamassassin.apache.org/old/publiccorpus/
# Download ham (legitimate) and spam archives:
wget https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2 -P data/raw/enron/
wget https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2 -P data/raw/enron/
tar -xjf data/raw/enron/20030228_easy_ham.tar.bz2 -C data/raw/enron/
tar -xjf data/raw/enron/20030228_spam.tar.bz2 -C data/raw/enron/
```

## Feature Engineering

After downloading, run the notebooks in order:
```bash
jupyter notebook notebooks/01_url_eda.ipynb
jupyter notebook notebooks/02_url_modeling.ipynb
jupyter notebook notebooks/03_email_eda.ipynb
```

These produce `data/processed/url_features.parquet` and `data/processed/email_features.parquet`.
