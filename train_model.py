import argparse
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from features import extract_features

MODEL_PATH = Path(__file__).resolve().parent / "safenet_model.joblib"

LEGIT_TEMPLATES = [
    "https://www.google.com/search?q={word}",
    "https://docs.python.org/3/library/{word}.html",
    "https://github.com/{user}/{repo}",
    "https://stackoverflow.com/questions/{num}/{word}",
    "https://en.wikipedia.org/wiki/{Topic}",
    "https://developer.mozilla.org/en-US/docs/Web/{Topic}",
    "https://www.djangoproject.com/start/",
    "https://scikit-learn.org/stable/modules/{word}.html",
    "https://www.bbc.com/news/{word}-{num}",
    "https://portal.edu.org/courses/{code}",
]

PHISHING_TEMPLATES = [
    "http://login-{brand}-verify.xyz/auth/{token}",
    "http://192.168.1.{num}/account/signin?session={token}",
    "http://{brand}.secure-update-billing.tk/confirm",
    "https://www.{brand}.com@malicious-redirect.cf/login",
    "http://bit.ly/{token}",
    "http://xn--gogle-1qa.com/kyc/verify?id={num}",
    "http://support-{brand}-wallet-recovery.gq/update/{num}",
    "https://sub1.sub2.sub3.{brand}-alert.ml/refund",
    "http://invoice-{num}-download.zip/free/bonus",
    "http://banking-suspend-{brand}.pw/verify?user={token}",
]


def generate_synthetic_dataset(n_samples: int = 2400, seed: int = 42) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    words = ["asyncio", "routing", "models", "arrays", "security", "guide", "api"]
    brands = ["paypal", "sbi", "hdfc", "microsoft", "amazon", "apple", "netflix"]
    users = ["archhana-p", "devteam", "oss-lab", "pycore"]
    repos = ["safenet", "triptale", "stylehub", "ml-notes"]
    topics = ["Machine_learning", "HTTP", "Transport_Layer_Security", "Web_browser"]

    urls, labels = [], []
    for _ in range(n_samples // 2):
        tpl = rng.choice(LEGIT_TEMPLATES)
        url = tpl.format(
            word=rng.choice(words),
            user=rng.choice(users),
            repo=rng.choice(repos),
            num=rng.randint(10000, 999999),
            Topic=rng.choice(topics),
            code=f"CS{rng.randint(101, 499)}",
        )
        urls.append(url)
        labels.append(0)

        ptpl = rng.choice(PHISHING_TEMPLATES)
        token = "".join(rng.choices("abcdef0123456789", k=14))
        purl = ptpl.format(
            brand=rng.choice(brands),
            num=rng.randint(10, 254),
            token=token,
        )
        urls.append(purl)
        labels.append(1)

    return urls, labels


def load_csv_dataset(csv_path: Path) -> tuple[list[str], list[int]]:
    import csv

    urls, labels = [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("url") or "").strip()
            raw_label = str(row.get("label") or "").strip().lower()
            if not url:
                continue
            if raw_label in {"1", "phishing", "malicious", "bad"}:
                labels.append(1)
                urls.append(url)
            elif raw_label in {"0", "legitimate", "benign", "safe", "good"}:
                labels.append(0)
                urls.append(url)
    if len(urls) < 20:
        raise ValueError("CSV must contain at least 20 valid 'url' and 'label' rows.")
    return urls, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SafeNet URL classifier.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV with url,label")
    args = parser.parse_args()

    if args.csv:
        urls, labels = load_csv_dataset(args.csv)
    else:
        urls, labels = generate_synthetic_dataset()

    X = np.array([extract_features(u) for u in urls], dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Validation Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["Legitimate", "Phishing"]))

    joblib.dump(clf, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()