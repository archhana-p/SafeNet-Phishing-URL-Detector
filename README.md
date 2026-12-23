# SafeNet — Real-Time Phishing & Malicious URL Detector

A lightweight web security application built with **Python**, **Flask**, **scikit-learn**, and **SQLite** that classifies URLs in real time using lexical and structural feature extraction—without relying on slow or flaky external WHOIS/DNS calls.

## Key Features

- **Real-time URL classification:** Extracts 18 lexical, structural, and host-based features and scores each URL using a `RandomForestClassifier` (`POST /api/scan`).
- **Human-readable risk tags:** Surfaces clear lexical indicators (raw IP host, punycode `xn--`, `@` redirect pattern, URL shorteners, phishing keywords, deep subdomains, high Shannon entropy, missing HTTPS).
- **Persistent scan history:** Automatically logs every scan (`scanned_at`, `raw_url`, `normalized_url`, `verdict`, `risk_score`, `reasons`) to a local SQLite database (`safenet_scans.db`).
- **CSV export:** One-click export of scan history via `GET /export.csv`.
- **Clean dark-mode UI:** Single-screen dashboard for interactive testing and reviewing recent scans.

## Project Structure

```text
safenet/
├── app.py              # Flask web server, REST API, SQLite logging, and CSV export
├── features.py         # 18-feature URL extractor and lexical reason generator
├── train_model.py      # Model training script (synthetic starter or custom CSV)
├── requirements.txt    # Python dependencies
└── .gitignore          # Excludes .venv/, local DB, model artifacts, and CSVs
