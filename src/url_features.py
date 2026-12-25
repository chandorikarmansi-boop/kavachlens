"""Safe, URL-string-only lexical feature extraction for KavachLens.

No HTTP requests, DNS lookups, or webpage fetches are ever performed,
so suspicious links are never opened.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Iterable
from urllib.parse import urlsplit

import pandas as pd
import tldextract


# Offline tldextract instance: never downloads the Public Suffix List over HTTP.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "tiny.cc",
        "rb.gy",
        "shorturl.at",
        "cutt.ly",
        "s.id",
        "rebrand.ly",
        "lnkd.in",
        "bit.do",
        "soo.gd",
        "clk.sh",
    }
)

SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "verification",
    "kyc",
    "update",
    "bank",
    "banking",
    "secure",
    "security",
    "otp",
    "refund",
    "account",
    "password",
    "confirm",
    "wallet",
    "upi",
    "payment",
    "reward",
    "prize",
    "claim",
    "suspend",
    "blocked",
    "unlock",
    "bonus",
    "cashback",
    "support",
    "helpdesk",
)

SUSPICIOUS_TLDS = frozenset(
    {
        "xyz",
        "top",
        "club",
        "work",
        "click",
        "link",
        "buzz",
        "rest",
        "gq",
        "tk",
        "ml",
        "cf",
        "ga",
        "zip",
        "mov",
        "monster",
        "support",
        "shop",
        "online",
        "site",
        "live",
        "info",
    }
)

FEATURE_COLUMNS: list[str] = [
    "url_length",
    "hostname_length",
    "domain_length",
    "path_length",
    "query_length",
    "fragment_length",
    "subdomain_count",
    "path_depth",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "equal_count",
    "ampersand_count",
    "percent_count",
    "digit_count",
    "special_char_count",
    "digit_ratio",
    "hostname_digit_ratio",
    "uppercase_ratio",
    "is_ip_host",
    "is_https",
    "has_at_symbol",
    "has_double_slash_in_path",
    "has_port",
    "is_shortener",
    "suspicious_keyword_count",
    "url_entropy",
    "domain_entropy",
    "longest_token_length",
    "has_punycode",
    "has_suspicious_tld",
]

_TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return float(
        -sum((count / length) * math.log2(count / length) for count in counts.values())
    )


def _is_ip_address(hostname: str) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _prepare_url(url: str) -> tuple[str, str, bool]:
    """Return (cleaned_raw_url, parseable_url_with_scheme, is_https)."""
    raw = str(url).strip() if url is not None else ""
    if not raw:
        return "", "http://", False

    has_scheme = bool(_SCHEME_RE.match(raw))
    parseable = raw if has_scheme else f"http://{raw}"
    is_https = raw.lower().startswith("https://")
    return raw, parseable, is_https


def normalize_url(url: str) -> str:
    """Normalize a URL string for exact deduplication without network access."""
    raw, parseable, _ = _prepare_url(url)
    if not raw:
        return ""
    parts = urlsplit(parseable)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path
    if path == "/":
        path = ""
    query = parts.query
    normalized = f"{scheme}://{netloc}{path}"
    if query:
        normalized = f"{normalized}?{query}"
    return normalized


def get_registered_domain(url: str) -> str:
    """Extract lowercase registered domain (or hostname/IP fallback)."""
    _, parseable, _ = _prepare_url(url)
    parts = urlsplit(parseable)
    hostname = (parts.hostname or "").lower()
    if not hostname:
        return ""
    if _is_ip_address(hostname):
        return hostname
    ext = _TLD_EXTRACTOR(hostname)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return hostname


def extract_url_features(url: str) -> dict[str, int | float]:
    """Extract safe lexical features from a single URL string."""
    raw, parseable, is_https = _prepare_url(url)
    parts = urlsplit(parseable)

    hostname = (parts.hostname or "").lower()
    path = parts.path or ""
    query = parts.query or ""
    fragment = parts.fragment or ""

    ext = _TLD_EXTRACTOR(hostname) if hostname and not _is_ip_address(hostname) else None
    domain = ext.domain.lower() if ext else hostname
    subdomain = ext.subdomain.lower() if ext else ""
    suffix = ext.suffix.lower() if ext else ""
    registered_domain = f"{domain}.{suffix}" if ext and domain and suffix else hostname

    subdomain_count = len([s for s in subdomain.split(".") if s]) if subdomain else 0
    path_depth = len([seg for seg in path.split("/") if seg])

    url_lower = raw.lower()
    url_len = len(raw)
    host_len = len(hostname)
    digit_count = sum(ch.isdigit() for ch in raw)
    host_digit_count = sum(ch.isdigit() for ch in hostname)
    upper_count = sum(ch.isupper() for ch in raw)
    special_char_count = sum(not ch.isalnum() for ch in raw)

    # Search for suspicious keywords as substrings in lowercased URL text.
    suspicious_keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)

    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(raw) if tok]
    longest_token_length = max((len(tok) for tok in tokens), default=0)

    is_ip = int(_is_ip_address(hostname))
    has_port = 0
    try:
        has_port = int(parts.port is not None)
    except ValueError:
        has_port = 1

    top_tld = suffix.split(".")[-1] if suffix else ""

    return {
        "url_length": url_len,
        "hostname_length": host_len,
        "domain_length": len(domain),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "subdomain_count": subdomain_count,
        "path_depth": path_depth,
        "dot_count": raw.count("."),
        "hyphen_count": raw.count("-"),
        "underscore_count": raw.count("_"),
        "slash_count": raw.count("/"),
        "question_count": raw.count("?"),
        "equal_count": raw.count("="),
        "ampersand_count": raw.count("&"),
        "percent_count": raw.count("%"),
        "digit_count": digit_count,
        "special_char_count": special_char_count,
        "digit_ratio": round(digit_count / url_len, 6) if url_len else 0.0,
        "hostname_digit_ratio": (
            round(host_digit_count / host_len, 6) if host_len else 0.0
        ),
        "uppercase_ratio": round(upper_count / url_len, 6) if url_len else 0.0,
        "is_ip_host": is_ip,
        "is_https": int(is_https),
        "has_at_symbol": int("@" in raw),
        "has_double_slash_in_path": int("//" in path),
        "has_port": has_port,
        "is_shortener": int(registered_domain in SHORTENER_DOMAINS),
        "suspicious_keyword_count": suspicious_keyword_count,
        "url_entropy": round(_shannon_entropy(raw), 6),
        "domain_entropy": round(_shannon_entropy(hostname), 6),
        "longest_token_length": longest_token_length,
        "has_punycode": int("xn--" in hostname),
        "has_suspicious_tld": int(top_tld in SUSPICIOUS_TLDS),
    }


def vectorize_urls(urls: Iterable[str] | pd.Series) -> pd.DataFrame:
    """Convert an iterable/Series of URLs into a feature DataFrame."""
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def explain_url_risk_cues(features: dict[str, int | float]) -> list[str]:
    """Return human-readable lexical risk cues from extracted URL features."""
    cues: list[str] = []
    if features.get("is_ip_host"):
        cues.append("uses raw IP address as host")
    if not features.get("is_https"):
        cues.append("missing HTTPS scheme")
    if features.get("has_at_symbol"):
        cues.append("contains '@' symbol (potential URL masking)")
    if features.get("is_shortener"):
        cues.append("uses URL shortening service")
    if features.get("suspicious_keyword_count", 0) > 0:
        cues.append(
            f"contains {int(features['suspicious_keyword_count'])} suspicious keyword(s)"
        )
    if features.get("has_double_slash_in_path"):
        cues.append("contains '//' redirect sequence in path")
    if features.get("subdomain_count", 0) >= 3:
        cues.append(f"deep subdomains ({int(features['subdomain_count'])})")
    if features.get("has_suspicious_tld"):
        cues.append("uses commonly abused TLD")
    if features.get("has_punycode"):
        cues.append("contains punycode (xn--) domain")
    if features.get("hyphen_count", 0) >= 3:
        cues.append(f"many hyphens ({int(features['hyphen_count'])})")
    if features.get("digit_ratio", 0) >= 0.25:
        cues.append("high digit ratio")
    if features.get("url_length", 0) >= 75:
        cues.append(f"long URL ({int(features['url_length'])} chars)")
    if features.get("has_port"):
        cues.append("specifies explicit port")
    return cues
