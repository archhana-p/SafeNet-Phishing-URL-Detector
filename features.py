import ipaddress
import math
import re
from urllib.parse import urlparse

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "update", "secure", "account", "banking",
    "confirm", "signin", "wallet", "free", "bonus", "suspend",
    "invoice", "auth", "kyc", "upi", "refund",
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly"
}

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "dot_count",
    "hyphen_count",
    "at_count",
    "question_count",
    "percent_count",
    "slash_count",
    "digit_count",
    "digit_ratio",
    "has_ip",
    "is_https",
    "subdomain_count",
    "keyword_hits",
    "is_shortener",
    "entropy",
    "has_punycode",
]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {ch: text.count(ch) / len(text) for ch in set(text)}
    return -sum(p * math.log2(p) for p in freq.values())


def _is_ip_host(host: str) -> int:
    clean_host = host.split(":")[0]
    try:
        ipaddress.ip_address(clean_host)
        return 1
    except ValueError:
        return 0


def normalize_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def extract_features(raw_url: str) -> list[float]:
    url = normalize_url(raw_url)
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    full_lower = url.lower()

    url_len = len(url)
    host_len = len(host)
    path_len = len(path) + len(query)

    dot_count = host.count(".")
    hyphen_count = host.count("-") + path.count("-")
    at_count = url.count("@")
    question_count = url.count("?")
    percent_count = url.count("%")
    slash_count = path.count("/")
    digit_count = sum(ch.isdigit() for ch in url)
    digit_ratio = digit_count / max(url_len, 1)

    has_ip = _is_ip_host(host)
    is_https = 1 if parsed.scheme.lower() == "https" else 0

    host_parts = [p for p in host.split(".") if p]
    subdomain_count = max(len(host_parts) - 2, 0) if not has_ip else 0

    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in full_lower)
    is_shortener = 1 if host in SHORTENERS else 0
    entropy = _shannon_entropy(url)
    has_punycode = 1 if "xn--" in host else 0

    return [
        float(url_len),
        float(host_len),
        float(path_len),
        float(dot_count),
        float(hyphen_count),
        float(at_count),
        float(question_count),
        float(percent_count),
        float(slash_count),
        float(digit_count),
        round(digit_ratio, 4),
        float(has_ip),
        float(is_https),
        float(subdomain_count),
        float(keyword_hits),
        float(is_shortener),
        round(entropy, 4),
        float(has_punycode),
    ]


def explain_reasons(feature_map: dict[str, float]) -> list[str]:
    reasons: list[str] = []

    if feature_map.get("has_ip", 0) >= 1:
        reasons.append("Uses a raw IP address instead of a domain name")
    if feature_map.get("has_punycode", 0) >= 1:
        reasons.append("Contains punycode (xn--) homograph-style host")
    if feature_map.get("at_count", 0) >= 1:
        reasons.append("Contains '@' symbol (potential credential/redirect trick)")
    if feature_map.get("is_shortener", 0) >= 1:
        reasons.append("Uses a URL shortener that masks the destination")
    if feature_map.get("keyword_hits", 0) >= 2:
        reasons.append(f"Multiple phishing keywords detected ({int(feature_map['keyword_hits'])})")
    elif feature_map.get("keyword_hits", 0) == 1:
        reasons.append("Contains 1 phishing-related keyword")
    if feature_map.get("subdomain_count", 0) >= 3:
        reasons.append(f"Deep subdomain chain ({int(feature_map['subdomain_count'])} levels)")
    if feature_map.get("hyphen_count", 0) >= 4:
        reasons.append(f"Heavy hyphen usage ({int(feature_map['hyphen_count'])})")
    if feature_map.get("url_length", 0) >= 100:
        reasons.append(f"Unusually long URL ({int(feature_map['url_length'])} chars)")
    if feature_map.get("entropy", 0) >= 4.6:
        reasons.append(f"High string entropy ({feature_map['entropy']})")
    if feature_map.get("is_https", 0) == 0:
        reasons.append("Not using HTTPS")

    if not reasons:
        reasons.append("No major lexical or structural anomalies detected")
    return reasons