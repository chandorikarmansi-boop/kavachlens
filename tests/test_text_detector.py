"""Unit tests for multilingual rule-based scam text detector."""

from __future__ import annotations

from src.text_detector import analyze_text


class _DummyModel:
    def __init__(self, prob: float):
        self._prob = prob

    def predict_proba(self, texts):
        return [[1.0 - self._prob, self._prob] for _ in texts]


def test_blank_and_whitespace_input():
    for val in ("", "   \n\t  "):
        result = analyze_text(val, model=_DummyModel(0.9))
        assert result["is_blank"] is True
        assert result["risk_level"] == "low"
        assert result["predicted_scam"] is False
        assert result["triggered_cues"] == []


def test_normal_messages_low_risk():
    samples = [
        "Hey, are we still meeting at the library at 4 PM?",
        "Aai, mi 6 vajta ghari yetoy. Bhaji gheun yeu ka?",
        "Yaar kal ke assignment ka PDF bhej dena.",
    ]
    for msg in samples:
        res = analyze_text(msg)
        assert res["risk_level"] == "low"
        assert res["predicted_scam"] is False
        assert res["triggered_cues"] == []


def test_english_otp_kyc_scam():
    msg = (
        "URGENT: Your SBI bank account will be blocked today. Update your KYC "
        "immediately at http://example-kyc.xyz/verify and share OTP."
    )
    res = analyze_text(msg)
    cue_ids = {c["id"] for c in res["triggered_cues"]}
    assert res["risk_level"] == "high"
    assert res["predicted_scam"] is True
    assert "otp_pin_kyc_request" in cue_ids
    assert "disconnection_block_threat" in cue_ids
    assert "urgency_threat" in cue_ids
    assert "suspicious_link_marker" in cue_ids


def test_hinglish_and_marathi_cues():
    hinglish = "Turant KYC update karo warna khata band ho jayega, OTP batao."
    marathi = "Taatkal: Tumche khate aajach band hoil, vij bill bharun OTP pathva."

    res_hi = analyze_text(hinglish)
    res_mr = analyze_text(marathi)

    assert res_hi["risk_level"] == "high"
    assert res_hi["predicted_scam"] is True
    assert "otp_pin_kyc_request" in {c["id"] for c in res_hi["triggered_cues"]}

    assert res_mr["risk_level"] == "high"
    assert res_mr["predicted_scam"] is True
    assert "otp_pin_kyc_request" in {c["id"] for c in res_mr["triggered_cues"]}
    assert "disconnection_block_threat" in {c["id"] for c in res_mr["triggered_cues"]}


def test_qr_receive_money_scam():
    msg = "Refund approved! Scan this QR code and enter your UPI PIN to receive money."
    res = analyze_text(msg)
    cue_ids = {c["id"] for c in res["triggered_cues"]}
    assert "qr_receive_money_trick" in cue_ids
    assert res["risk_level"] in ("medium", "high")
    assert any("UPI PIN" in tip or "QR code" in tip for tip in res["safety_advice"])


def test_safe_informational_otp_alerts_not_flagged():
    alerts = [
        "RBI safety tip: Your bank will never ask for your OTP, CVV, or UPI PIN. Never share them with anyone.",
        "Safety tip: Bank kabhi aapka OTP ya PIN nahi mangta, kisi ko mat batao aur share mat karo.",
    ]
    for alert in alerts:
        res = analyze_text(alert, model=_DummyModel(0.65))
        assert res["advisory_context_detected"] is True
        assert res["risk_level"] == "low"
        assert res["predicted_scam"] is False


def test_ml_probability_elevates_classic_spam():
    res = analyze_text("Call now to claim your special offer", model=_DummyModel(0.95))
    assert res["ml_spam_probability"] == 0.95
    assert res["ml_predicted_spam"] is True
    assert res["risk_level"] == "high"
