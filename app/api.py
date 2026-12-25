"""FastAPI backend for KavachLens.

Exposes endpoints for:
- GET  /health
- POST /analyze/url    (lexical URL-string-only; never fetches submitted URLs)
- POST /analyze/text   (ML SMS spam model + multilingual rule cues)
- POST /analyze/image  (Error Level Analysis screening with base64 PNG previews)
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.image_forensics import analyze_image
from src.text_detector import analyze_text
from src.url_features import (
    FEATURE_COLUMNS,
    _prepare_url,
    explain_url_risk_cues,
    extract_url_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
URL_MODEL_PATH = REPO_ROOT / "models" / "url_model.joblib"
TEXT_MODEL_PATH = REPO_ROOT / "models" / "text_model.joblib"

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
ALLOWED_IMAGE_CONTENT_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/pjpeg"}
)

URL_BIAS_MESSAGE = (
    "Dataset bias warning: the phishing URL model was trained on UCI PhiUSIIL, "
    "where 100% of legitimate (label=1) rows are bare '://www.' homepages with "
    "no path and no query. Because this URL has a path, query string, or lacks a "
    "'www.' prefix, the ML probability may be a false positive — check the lexical "
    "risk cues and verify the domain directly."
)

TEXT_DOMAIN_SHIFT_NOTE = (
    "Domain-shift note: the optional ML spam classifier is trained on the 2012 "
    "UCI SMS Spam Collection (English/UK SMS, CC BY 4.0), not modern Indian "
    "WhatsApp, UPI, Hinglish, or Marathi scams. Multilingual rule-based cues "
    "supplement the ML probability."
)


class URLRequest(BaseModel):
    url: str = Field(..., description="URL string to inspect lexically (never fetched).")


class TextRequest(BaseModel):
    text: str = Field("", description="SMS, WhatsApp, or email message text to screen.")


def _load_joblib_artifact(path: Path) -> tuple[Any | None, str | None, list[str] | None]:
    if not path.exists():
        return None, None, None
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
        return (
            artifact["model"],
            artifact.get("model_name"),
            artifact.get("feature_columns"),
        )
    return artifact, type(artifact).__name__, None


def check_phiusiil_bias(url: str, features: dict[str, int | float]) -> tuple[bool, str | None]:
    """Flag URLs affected by the PhiUSIIL bare-'://www.' homepage shortcut."""
    _, parseable, _ = _prepare_url(url)
    hostname = (urlsplit(parseable).hostname or "").lower()
    has_path = features.get("path_depth", 0) > 0
    has_query = features.get("query_length", 0) > 0
    lacks_www = bool(hostname) and not hostname.startswith("www.")

    if has_path or has_query or lacks_www:
        return True, URL_BIAS_MESSAGE
    return False, None


def risk_level_from_probability(prob: float) -> str:
    if prob >= 0.7:
        return "high"
    if prob >= 0.4:
        return "medium"
    return "low"


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(
    url_model_path: Path = URL_MODEL_PATH,
    text_model_path: Path = TEXT_MODEL_PATH,
) -> FastAPI:
    app = FastAPI(
        title="KavachLens API",
        description=(
            "Screening API for scam messages, phishing URLs (lexical-only, never "
            "fetched), and payment screenshots (uncalibrated ELA heuristic)."
        ),
        version="0.4.0",
    )

    url_model, url_model_name, url_feature_cols = _load_joblib_artifact(url_model_path)
    text_model, text_model_name, _ = _load_joblib_artifact(text_model_path)

    app.state.url_model = url_model
    app.state.url_model_name = url_model_name
    app.state.url_feature_cols = url_feature_cols or FEATURE_COLUMNS
    app.state.text_model = text_model
    app.state.text_model_name = text_model_name

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "url_model_loaded": app.state.url_model is not None,
            "text_model_loaded": app.state.text_model is not None,
            "url_model_name": app.state.url_model_name,
            "text_model_name": app.state.text_model_name,
        }

    @app.post("/analyze/url")
    def analyze_url_endpoint(payload: URLRequest) -> dict[str, Any]:
        raw_url = (payload.url or "").strip()
        if not raw_url:
            raise HTTPException(
                status_code=400,
                detail="Please provide a non-empty URL string.",
            )

        # Safe lexical extraction only — never performs HTTP requests or DNS lookups.
        features = extract_url_features(raw_url)
        risk_cues = explain_url_risk_cues(features)
        bias_warning, bias_message = check_phiusiil_bias(raw_url, features)

        if app.state.url_model is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "URL phishing model (models/url_model.joblib) is not loaded. "
                    "Run 'python src/train_url_model.py' to generate it."
                ),
            )

        cols = app.state.url_feature_cols
        row = pd.DataFrame([features], columns=cols)
        phishing_prob = round(float(app.state.url_model.predict_proba(row)[0, 1]), 4)
        risk_level = risk_level_from_probability(phishing_prob)

        return {
            "url": raw_url,
            "model_loaded": True,
            "model_name": app.state.url_model_name,
            "phishing_probability": phishing_prob,
            "prediction": "phishing" if phishing_prob >= 0.5 else "legitimate",
            "risk_level": risk_level,
            "risk_cues": risk_cues,
            "dataset_bias_warning": bias_warning,
            "dataset_bias_message": bias_message,
            "features": features,
            "note": "Analyzed lexically without fetching or opening the submitted URL.",
        }

    @app.post("/analyze/text")
    def analyze_text_endpoint(payload: TextRequest) -> dict[str, Any]:
        model = app.state.text_model
        result = analyze_text(payload.text, model=model)
        result["model_loaded"] = model is not None
        result["model_name"] = app.state.text_model_name
        result["domain_shift_note"] = TEXT_DOMAIN_SHIFT_NOTE
        if model is None:
            result["fallback_note"] = (
                "text_model.joblib not loaded; showing rule-based multilingual cues only."
            )
        return result

    @app.post("/analyze/image")
    async def analyze_image_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = Path(file.filename or "upload").name
        ext = Path(filename).suffix.lower()
        content_type = (file.content_type or "").lower().split(";", 1)[0].strip()

        if ext not in ALLOWED_IMAGE_EXTENSIONS or (
            content_type and content_type not in ALLOWED_IMAGE_CONTENT_TYPES
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported file type. Upload a PNG, JPG, or JPEG image."
                ),
            )

        data = await file.read(MAX_IMAGE_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB upload limit.",
            )

        # Verify image payload is actually decodable before running ELA.
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupted image file: {exc}",
            ) from exc

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)

            report, ela_img, overlay_img = analyze_image(tmp_path)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not analyze image: {exc}",
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        report_dict = report.to_dict()
        report_dict["image_path"] = filename
        report_dict.pop("hotspot_coords", None)
        report_dict["ela_image_base64"] = _pil_to_base64_png(ela_img)
        report_dict["overlay_image_base64"] = _pil_to_base64_png(overlay_img)
        return report_dict

    return app


app = create_app()
