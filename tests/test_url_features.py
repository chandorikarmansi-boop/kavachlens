"""Unit tests for URL lexical feature extraction."""

from __future__ import annotations

import pandas as pd

from src.url_features import (
    FEATURE_COLUMNS,
    explain_url_risk_cues,
    extract_url_features,
    get_registered_domain,
    normalize_url,
    vectorize_urls,
)


def test_normal_https_url():
    feats = extract_url_features("https://www.google.com/search?q=kavachlens")
    assert set(feats.keys()) == set(FEATURE_COLUMNS)
    assert feats["is_https"] == 1
    assert feats["is_ip_host"] == 0
    assert feats["has_at_symbol"] == 0
    assert feats["is_shortener"] == 0
    assert feats["subdomain_count"] == 1
    assert feats["suspicious_keyword_count"] == 0
    assert get_registered_domain("https://www.google.com/search") == "google.com"


def test_ip_based_url():
    feats = extract_url_features("http://192.168.1.45:8080/kyc/verify-otp")
    assert feats["is_ip_host"] == 1
    assert feats["is_https"] == 0
    assert feats["has_port"] == 1
    assert feats["suspicious_keyword_count"] >= 2
    assert get_registered_domain("http://192.168.1.45/login") == "192.168.1.45"
    cues = explain_url_risk_cues(feats)
    assert any("IP address" in cue for cue in cues)


def test_url_with_at_symbol_and_double_slash():
    feats = extract_url_features(
        "https://bank.example.com@evil-login.xyz//update/refund"
    )
    assert feats["has_at_symbol"] == 1
    assert feats["has_double_slash_in_path"] == 1
    assert feats["has_suspicious_tld"] == 1
    assert feats["suspicious_keyword_count"] >= 3
    cues = explain_url_risk_cues(feats)
    assert any("'@'" in cue for cue in cues)


def test_missing_scheme_url():
    feats = extract_url_features("bit.ly/claim-refund")
    assert feats["is_https"] == 0
    assert feats["is_shortener"] == 1
    assert feats["suspicious_keyword_count"] >= 2
    assert normalize_url("bit.ly/claim-refund") == "http://bit.ly/claim-refund"


def test_vectorize_urls_returns_expected_dataframe():
    urls = pd.Series(
        [
            "https://github.com",
            "http://10.0.0.1/login",
        ]
    )
    df = vectorize_urls(urls)
    assert list(df.columns) == FEATURE_COLUMNS
    assert len(df) == 2
    assert df.loc[0, "is_https"] == 1
    assert df.loc[1, "is_ip_host"] == 1
