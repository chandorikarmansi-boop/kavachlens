"""FastAPI endpoint tests for KavachLens using TestClient."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.api import create_app


client = TestClient(create_app())


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (320, 320)) -> bytes:
    img = Image.new("RGB", size, (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 280, 120], fill=(22, 130, 92))
    draw.text((60, 70), "DEMO RECEIPT", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["url_model_loaded"], bool)
    assert isinstance(data["text_model_loaded"], bool)


def test_analyze_url_homepage_and_bias_and_blank():
    # Blank input -> 400
    blank = client.post("/analyze/url", json={"url": "   "})
    assert blank.status_code == 400

    health = client.get("/health").json()
    if not health["url_model_loaded"]:
        resp = client.post("/analyze/url", json={"url": "https://www.example.com"})
        assert resp.status_code == 503
        return

    # Bare www. homepage should not trigger PhiUSIIL bias warning
    home = client.post("/analyze/url", json={"url": "https://www.example.com"})
    assert home.status_code == 200
    home_data = home.json()
    assert home_data["dataset_bias_warning"] is False
    assert 0.0 <= home_data["phishing_probability"] <= 1.0
    assert home_data["risk_level"] in ("low", "medium", "high")

    # Deep URL triggers honest PhiUSIIL bias warning
    deep = client.post(
        "/analyze/url",
        json={"url": "https://github.com/chandorikarmansi-boop/kavachlens"},
    )
    assert deep.status_code == 200
    deep_data = deep.json()
    assert deep_data["dataset_bias_warning"] is True
    assert "PhiUSIIL" in (deep_data["dataset_bias_message"] or "")


def test_analyze_text_scams_safe_and_blank():
    # Blank input -> safe low-risk response
    blank = client.post("/analyze/text", json={"text": "   "})
    assert blank.status_code == 200
    assert blank.json()["is_blank"] is True
    assert blank.json()["risk_level"] == "low"

    # English OTP/KYC scam
    en_scam = client.post(
        "/analyze/text",
        json={
            "text": (
                "URGENT: Your SBI bank account will be blocked today. Update KYC at "
                "http://example-kyc.xyz/verify and share OTP."
            )
        },
    )
    assert en_scam.status_code == 200
    en_data = en_scam.json()
    assert en_data["risk_level"] == "high"
    assert "domain_shift_note" in en_data
    assert len(en_data["triggered_cues"]) >= 3

    # Hinglish / Marathi scam
    mr_scam = client.post(
        "/analyze/text",
        json={"text": "Taatkal: Tumche bank khate aajach band hoil, OTP pathva."},
    )
    assert mr_scam.status_code == 200
    assert mr_scam.json()["risk_level"] in ("medium", "high")

    # Safe everyday message
    safe = client.post(
        "/analyze/text",
        json={"text": "Are we meeting at the library at 4 PM for project slides?"},
    )
    assert safe.status_code == 200
    assert safe.json()["risk_level"] == "low"


def test_analyze_image_valid_and_invalid_type():
    # Synthetic JPEG upload
    jpg_bytes = _make_image_bytes(fmt="JPEG")
    jpg_resp = client.post(
        "/analyze/image",
        files={"file": ("demo.jpg", jpg_bytes, "image/jpeg")},
    )
    assert jpg_resp.status_code == 200
    jpg_data = jpg_resp.json()
    assert jpg_data["image_format"] == "JPEG"
    assert jpg_data["score_calibrated"] is False
    assert jpg_data["ela_image_base64"]
    assert jpg_data["overlay_image_base64"]

    # Synthetic PNG upload (should warn about non-JPEG format)
    png_bytes = _make_image_bytes(fmt="PNG")
    png_resp = client.post(
        "/analyze/image",
        files={"file": ("demo.png", png_bytes, "image/png")},
    )
    assert png_resp.status_code == 200
    png_data = png_resp.json()
    assert any("non-JPEG" in w for w in png_data["warnings"])

    # Invalid file type -> 400
    bad_resp = client.post(
        "/analyze/image",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_resp.status_code == 400
