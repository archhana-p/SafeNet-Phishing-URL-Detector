import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier

from features import FEATURE_NAMES, explain_reasons, extract_features, normalize_url
from train_model import MODEL_PATH, generate_synthetic_dataset

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "safenet_scans.db"

app = Flask(__name__)

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SafeNet — Real-Time URL Scanner</title>
  <style>
    :root {
      --bg: #0b0f0e;
      --panel: #121917;
      --border: #23322d;
      --text: #eef3f1;
      --muted: #98a8a2;
      --accent: #10b981;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 32px 16px; }
    .wrap { max-width: 860px; margin: 0 auto; }
    .top { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; }
    h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }
    p.sub { margin: 0 0 24px; color: var(--muted); }
    .export-btn {
      color: var(--text); text-decoration: none; border: 1px solid var(--border);
      background: var(--panel); padding: 8px 14px; border-radius: 8px; font-size: 14px;
    }
    form { display: flex; gap: 10px; margin-bottom: 20px; }
    input {
      flex: 1; padding: 12px 14px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--panel); color: var(--text);
      font-size: 15px;
    }
    button {
      padding: 12px 20px; border-radius: 8px; border: 0; cursor: pointer;
      background: var(--accent); color: #052e16; font-weight: 700; font-size: 15px;
    }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 20px; display: none; margin-bottom: 24px;
    }
    .verdict { font-size: 20px; font-weight: 700; margin-bottom: 8px; }
    .danger { color: var(--danger); }
    .safe { color: var(--accent); }
    .reasons { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .tag {
      font-size: 12px; padding: 5px 10px; border-radius: 999px;
      background: var(--bg); border: 1px solid var(--border); color: var(--text);
    }
    .grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
      gap: 10px; margin-top: 16px;
    }
    .feat { background: var(--bg); border: 1px solid var(--border); padding: 10px; border-radius: 6px; }
    .feat span { display: block; font-size: 12px; color: var(--muted); }
    .feat strong { font-size: 15px; }
    h2 { font-size: 18px; margin: 0 0 12px; }
    table { width: 100%; border-collapse: collapse; background: var(--panel); border-radius: 10px; overflow: hidden; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; font-size: 13px; }
    th { color: var(--muted); font-weight: 600; }
    .url-cell { max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1>SafeNet</h1>
        <p class="sub">Real-Time Fake Website &amp; Phishing Detection System</p>
      </div>
      <a class="export-btn" href="/export.csv">Export CSV</a>
    </div>

    <form id="scanForm">
      <input id="urlInput" type="text" placeholder="https://example.com or suspicious-login.xyz/auth" required />
      <button type="submit">Scan URL</button>
    </form>

    <div id="resultCard" class="card">
      <div id="verdict" class="verdict"></div>
      <div id="meta"></div>
      <div id="reasons" class="reasons"></div>
      <div id="features" class="grid"></div>
    </div>

    <h2>Recent Scans</h2>
    <table>
      <thead>
        <tr>
          <th>URL</th>
          <th>Verdict</th>
          <th>Risk</th>
          <th>Top Reason</th>
        </tr>
      </thead>
      <tbody id="historyBody"></tbody>
    </table>
  </div>

  <script>
    const form = document.getElementById("scanForm");
    const card = document.getElementById("resultCard");

    async function loadHistory() {
      const res = await fetch("/api/history?limit=15");
      const rows = await res.json();
      const tbody = document.getElementById("historyBody");
      tbody.innerHTML = rows.map(r => {
        const topReason = (r.reasons && r.reasons[0]) || "-";
        const cls = r.is_phishing ? "danger" : "safe";
        return `<tr>
          <td class="url-cell" title="${r.normalized_url}">${r.normalized_url}</td>
          <td class="${cls}"><strong>${r.verdict}</strong></td>
          <td>${(r.risk_score * 100).toFixed(1)}%</td>
          <td>${topReason}</td>
        </tr>`;
      }).join("");
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const url = document.getElementById("urlInput").value.trim();
      const res = await fetch("/api/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.error || "Scan failed");
        return;
      }
      card.style.display = "block";
      const verdictEl = document.getElementById("verdict");
      verdictEl.textContent = data.verdict;
      verdictEl.className = "verdict " + (data.is_phishing ? "danger" : "safe");
      document.getElementById("meta").textContent =
        `Risk Score: ${(data.risk_score * 100).toFixed(1)}% | Normalized: ${data.normalized_url}`;
      document.getElementById("reasons").innerHTML = (data.reasons || [])
        .map(reason => `<span class="tag">${reason}</span>`).join("");
      document.getElementById("features").innerHTML = Object.entries(data.features)
        .map(([k, v]) => `<div class="feat"><span>${k}</span><strong>${v}</strong></div>`).join("");
      loadHistory();
    });

    loadHistory();
  </script>
</body>
</html>
"""


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                raw_url TEXT NOT NULL,
                normalized_url TEXT NOT NULL,
                is_phishing INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                risk_score REAL NOT NULL,
                reasons_json TEXT NOT NULL
            )
            """
        )


def log_scan(
    raw_url: str,
    normalized_url: str,
    is_phishing: bool,
    verdict: str,
    risk_score: float,
    reasons: list[str],
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO scans (
                scanned_at, raw_url, normalized_url, is_phishing, verdict, risk_score, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                raw_url,
                normalized_url,
                1 if is_phishing else 0,
                verdict,
                risk_score,
                json.dumps(reasons),
            ),
        )


def get_or_train_model() -> RandomForestClassifier:
    if Path(MODEL_PATH).exists():
        return joblib.load(MODEL_PATH)
    urls, labels = generate_synthetic_dataset()
    X = np.array([extract_features(u) for u in urls], dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    clf = RandomForestClassifier(n_estimators=200, max_depth=18, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)
    return clf


init_db()
MODEL = get_or_train_model()


@app.get("/")
def index():
    return render_template_string(HTML_PAGE)


@app.post("/api/scan")
def api_scan():
    payload = request.get_json(silent=True) or {}
    raw_url = (payload.get("url") or "").strip()
    if not raw_url:
        return jsonify({"error": "URL is required."}), 400

    normalized = normalize_url(raw_url)
    vec = extract_features(normalized)
    feature_map = dict(zip(FEATURE_NAMES, vec))
    reasons = explain_reasons(feature_map)

    proba = MODEL.predict_proba(np.array([vec], dtype=np.float32))[0]
    risk_score = round(float(proba[1]), 4)
    is_phishing = risk_score >= 0.5
    verdict = "Phishing / Malicious" if is_phishing else "Legitimate"

    log_scan(raw_url, normalized, is_phishing, verdict, risk_score, reasons)

    return jsonify({
        "url": raw_url,
        "normalized_url": normalized,
        "is_phishing": is_phishing,
        "verdict": verdict,
        "risk_score": risk_score,
        "reasons": reasons,
        "features": feature_map,
    })


@app.get("/api/history")
def api_history():
    limit = min(max(request.args.get("limit", default=25, type=int), 1), 200)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    items = [
        {
            "id": r["id"],
            "scanned_at": r["scanned_at"],
            "raw_url": r["raw_url"],
            "normalized_url": r["normalized_url"],
            "is_phishing": bool(r["is_phishing"]),
            "verdict": r["verdict"],
            "risk_score": r["risk_score"],
            "reasons": json.loads(r["reasons_json"]),
        }
        for r in rows
    ]
    return jsonify(items)


@app.get("/export.csv")
def export_csv():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, scanned_at, normalized_url, verdict, risk_score, reasons_json
            FROM scans ORDER BY id DESC
            """
        ).fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "scanned_at", "normalized_url", "verdict", "risk_score", "reasons"])
    for r in rows:
        reasons_text = " | ".join(json.loads(r[5]))
        writer.writerow([r[0], r[1], r[2], r[3], r[4], reasons_text])

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=safenet_scans.csv"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)