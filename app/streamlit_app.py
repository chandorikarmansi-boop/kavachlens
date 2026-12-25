"""Streamlit UI for KavachLens — Scam, Phishing Link & Fake Screenshot Checker.

When KAVACHLENS_API_URL is configured (via environment or .env), requests are
sent to the FastAPI backend. Otherwise, the app runs local src/ modules and
models/*.joblib directly so it works cleanly with a single Streamlit command.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.image_forensics import analyze_image, run_demo  # noqa: E402
from src.text_detector import analyze_text  # noqa: E402
from src.url_features import (  # noqa: E402
    FEATURE_COLUMNS,
    _prepare_url,
    explain_url_risk_cues,
    extract_url_features,
)

load_dotenv(REPO_ROOT / ".env")

API_URL = os.getenv("KAVACHLENS_API_URL", "").strip().rstrip("/")
URL_MODEL_PATH = REPO_ROOT / "models" / "url_model.joblib"
TEXT_MODEL_PATH = REPO_ROOT / "models" / "text_model.joblib"
URL_METRICS_PATH = REPO_ROOT / "models" / "url_metrics.json"
TEXT_METRICS_PATH = REPO_ROOT / "models" / "text_metrics.json"
DEMO_OUTPUT_DIR = REPO_ROOT / "outputs"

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

TEXT_SAMPLES: dict[str, str] = {
    "English OTP/KYC scam": (
        "URGENT: Your bank account will be blocked today. Update your KYC "
        "immediately at http://example-kyc-update.xyz/verify or share OTP."
    ),
    "Hinglish electricity bill cut": (
        "Aakhri chetavni: Bijli bill update nahi hua to aaj hi bijli cut ho jayegi. "
        "Turant OTP batao verification ke liye."
    ),
    "Marathi UPI QR trick": (
        "Paise milnyasathi ha QR code scan kara ani refund sathi tumcha UPI PIN taka."
    ),
    "Safe everyday chat": (
        "Hey, are we still meeting at the college library at 4 PM to finish our project slides?"
    ),
}

URL_SAMPLES: dict[str, str] = {
    "Plain homepage (www.)": "https://www.example.com",
    "Safe deep link (bias demo)": "https://github.com/chandorikarmansi-boop/kavachlens",
    "Fake KYC / IP URL": "http://192.168.1.45/sbi-kyc-update/login.php?verify=otp",
}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_url_model_artifact() -> tuple[Any | None, str | None, list[str]]:
    if not URL_MODEL_PATH.exists():
        return None, None, FEATURE_COLUMNS
    artifact = joblib.load(URL_MODEL_PATH)
    if isinstance(artifact, dict) and "model" in artifact:
        return (
            artifact["model"],
            artifact.get("model_name"),
            artifact.get("feature_columns", FEATURE_COLUMNS),
        )
    return artifact, type(artifact).__name__, FEATURE_COLUMNS


@st.cache_resource
def load_text_model_artifact() -> tuple[Any | None, str | None]:
    if not TEXT_MODEL_PATH.exists():
        return None, None
    artifact = joblib.load(TEXT_MODEL_PATH)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact["model"], artifact.get("model_name")
    return artifact, type(artifact).__name__


@st.cache_data
def load_json_metrics(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Local / API analysis helpers
# ---------------------------------------------------------------------------
def _risk_badge(risk_level: str) -> None:
    level = (risk_level or "low").lower()
    if level == "high":
        st.badge("High risk", icon=":material/error:", color="red")
    elif level == "medium":
        st.badge("Medium risk", icon=":material/warning:", color="orange")
    else:
        st.badge("Low risk", icon=":material/check_circle:", color="green")


def _check_phiusiil_bias(url: str, features: dict[str, int | float]) -> tuple[bool, str | None]:
    _, parseable, _ = _prepare_url(url)
    hostname = (urlsplit(parseable).hostname or "").lower()
    if (
        features.get("path_depth", 0) > 0
        or features.get("query_length", 0) > 0
        or (bool(hostname) and not hostname.startswith("www."))
    ):
        return True, URL_BIAS_MESSAGE
    return False, None


def _run_text_check(message: str) -> dict[str, Any]:
    if API_URL:
        try:
            resp = httpx.post(
                f"{API_URL}/analyze/text",
                json={"text": message},
                timeout=15.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            st.warning(
                f"FastAPI backend at {API_URL} was unreachable ({exc}). Running local analysis instead.",
                title="Backend fallback",
            )

    model, model_name = load_text_model_artifact()
    result = analyze_text(message, model=model)
    result["model_loaded"] = model is not None
    result["model_name"] = model_name
    result["domain_shift_note"] = TEXT_DOMAIN_SHIFT_NOTE
    return result


def _run_url_check(url: str) -> dict[str, Any]:
    cleaned = url.strip()
    if not cleaned:
        return {"error": "Please enter a non-empty URL string."}

    if API_URL:
        try:
            resp = httpx.post(
                f"{API_URL}/analyze/url",
                json={"url": cleaned},
                timeout=15.0,
            )
            if resp.status_code in (400, 503):
                return {"error": resp.json().get("detail", resp.text)}
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            st.warning(
                f"FastAPI backend at {API_URL} was unreachable ({exc}). Running local analysis instead.",
                title="Backend fallback",
            )

    features = extract_url_features(cleaned)
    risk_cues = explain_url_risk_cues(features)
    bias_warning, bias_message = _check_phiusiil_bias(cleaned, features)
    model, model_name, feature_cols = load_url_model_artifact()

    if model is None:
        return {
            "url": cleaned,
            "model_loaded": False,
            "model_name": None,
            "phishing_probability": None,
            "prediction": None,
            "risk_level": "medium" if risk_cues else "low",
            "risk_cues": risk_cues,
            "dataset_bias_warning": bias_warning,
            "dataset_bias_message": bias_message,
            "features": features,
            "warning": (
                "models/url_model.joblib was not found. Showing lexical risk cues only. "
                "Run `python src/train_url_model.py` locally to enable ML scoring."
            ),
        }

    row = pd.DataFrame([features], columns=feature_cols)
    prob = round(float(model.predict_proba(row)[0, 1]), 4)
    level = "high" if prob >= 0.7 else "medium" if prob >= 0.4 else "low"
    return {
        "url": cleaned,
        "model_loaded": True,
        "model_name": model_name,
        "phishing_probability": prob,
        "prediction": "phishing" if prob >= 0.5 else "legitimate",
        "risk_level": level,
        "risk_cues": risk_cues,
        "dataset_bias_warning": bias_warning,
        "dataset_bias_message": bias_message,
        "features": features,
    }


def _run_image_check(
    filename: str,
    file_bytes: bytes,
    mime_type: str,
) -> tuple[dict[str, Any] | None, Image.Image | None, Image.Image | None, Image.Image | None, str | None]:
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        return None, None, None, None, "Uploaded file exceeds the 10 MB limit."

    try:
        orig_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        return None, None, None, None, f"Could not decode image: {exc}"

    if API_URL:
        try:
            resp = httpx.post(
                f"{API_URL}/analyze/image",
                files={"file": (filename, file_bytes, mime_type)},
                timeout=30.0,
            )
            if resp.status_code in (400, 413):
                return None, None, None, None, resp.json().get("detail", resp.text)
            resp.raise_for_status()
            payload = resp.json()
            ela_img = Image.open(io.BytesIO(base64.b64decode(payload.pop("ela_image_base64"))))
            overlay_img = Image.open(
                io.BytesIO(base64.b64decode(payload.pop("overlay_image_base64")))
            )
            return payload, orig_img, ela_img, overlay_img, None
        except Exception as exc:
            st.warning(
                f"FastAPI backend at {API_URL} was unreachable ({exc}). Running local analysis instead.",
                title="Backend fallback",
            )

    ext = Path(filename).suffix.lower() or ".png"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)
        report, ela_img, overlay_img = analyze_image(tmp_path)
    except Exception as exc:
        return None, None, None, None, f"Could not analyze image: {exc}"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    report_dict = report.to_dict()
    report_dict["image_path"] = filename
    report_dict.pop("hotspot_coords", None)
    return report_dict, orig_img, ela_img, overlay_img, None


def _metrics_dict_to_df(section: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model_name, m in section.items():
        cm = m.get("confusion_matrix", {})
        rows.append(
            {
                "Model": model_name,
                "Precision": m.get("precision"),
                "Recall": m.get("recall"),
                "F1": m.get("f1"),
                "ROC-AUC": m.get("roc_auc"),
                "PR-AUC": m.get("pr_auc"),
                "TN": cm.get("tn"),
                "FP": cm.get("fp"),
                "FN": cm.get("fn"),
                "TP": cm.get("tp"),
            }
        )
    return pd.DataFrame(rows)


def _set_text_sample(sample_text: str) -> None:
    st.session_state["text_input"] = sample_text
    st.session_state["text_result"] = _run_text_check(sample_text)


def _set_url_sample(sample_url: str) -> None:
    st.session_state["url_input"] = sample_url
    st.session_state["url_result"] = _run_url_check(sample_url)


# ---------------------------------------------------------------------------
# Page setup & state initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="KavachLens — Scam, phishing link & fake screenshot checker",
    page_icon=":material/shield:",
    layout="wide",
)

for key, default in (
    ("text_input", ""),
    ("text_result", None),
    ("url_input", ""),
    ("url_result", None),
    ("demo_results", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

url_model_obj, _, _ = load_url_model_artifact()
text_model_obj, _ = load_text_model_artifact()

with st.sidebar:
    st.subheader("Runtime status", icon=":material/monitor_heart:")
    if API_URL:
        st.caption(f"Mode: FastAPI backend ({API_URL})")
    else:
        st.caption("Mode: Local Python modules")
    st.markdown(
        f"- URL model: {'Loaded' if url_model_obj is not None else 'Missing (lexical only)'}\n"
        f"- Text model: {'Loaded' if text_model_obj is not None else 'Missing (rules only)'}"
    )
    st.caption(
        "Screening aid only. Submitted URLs are inspected lexically and are never "
        "opened or fetched over the network."
    )

st.title("KavachLens — Scam, Phishing Link & Fake Screenshot Checker", icon=":material/shield:")
st.caption(
    "Preliminary screening for suspicious messages, phishing URLs, and payment "
    "screenshots with transparent cues, dataset-bias disclosures, and safety tips."
)

tab_text, tab_url, tab_image, tab_cards = st.tabs(
    [
        ":material/sms: Scam Message Checker",
        ":material/link: Phishing Link Checker",
        ":material/image_search: Screenshot Forensics (ELA)",
        ":material/analytics: Model Cards & Limitations",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Scam Message Checker
# ---------------------------------------------------------------------------
with tab_text:
    st.subheader("Scam message checker")
    st.caption(
        "Screens English, Hinglish, and transliterated Marathi messages using "
        "multilingual social-engineering cues plus the optional SMS spam ML model."
    )

    st.caption("Try a sample message:")
    with st.container(horizontal=True):
        for label, sample in TEXT_SAMPLES.items():
            st.button(
                label,
                key=f"sample_text_{label}",
                on_click=_set_text_sample,
                args=(sample,),
            )

    message = st.text_area(
        "Message text to check",
        key="text_input",
        height=130,
        placeholder="Paste an SMS, WhatsApp forward, or email snippet here...",
    )
    if st.button("Analyze message", type="primary", icon=":material/search:"):
        st.session_state["text_result"] = _run_text_check(message)

    text_res = st.session_state["text_result"]
    if text_res is not None:
        with st.container(border=True):
            _risk_badge(text_res.get("risk_level", "low"))
            col_a, col_b, col_c = st.columns(3)
            ml_prob = text_res.get("ml_spam_probability")
            col_a.metric(
                "ML spam probability",
                "Unavailable" if ml_prob is None else f"{ml_prob:.1%}",
            )
            col_b.metric("Rule cue score", f"{text_res.get('rule_score', 0.0):.2f}")
            col_c.metric("Combined score", f"{text_res.get('combined_score', 0.0):.2f}")

            if text_res.get("is_blank"):
                st.info("Enter a message above to screen it for scam cues.")
            else:
                if not text_res.get("model_loaded", False):
                    st.info(
                        "Text ML model (`models/text_model.joblib`) is not loaded — showing rule-based cues only.",
                        title="Rules-only fallback",
                    )

                cues = text_res.get("triggered_cues", [])
                if cues:
                    st.markdown("**Triggered social-engineering cues**")
                    for cue in cues:
                        matches_str = ", ".join(f"`{m}`" for m in cue.get("matches", []))
                        st.markdown(
                            f"- **{cue['label']}** ({cue['severity']} severity): {matches_str}"
                        )
                elif text_res.get("advisory_context_detected"):
                    st.success(
                        "Detected safety-advisory phrasing (e.g., 'never share OTP') with no active scam pressure.",
                        title="Likely safe reminder",
                    )
                else:
                    st.success("No strong social-engineering cues were triggered.")

                st.markdown("**Safety tips**")
                for tip in text_res.get("safety_advice", []):
                    st.markdown(f"- {tip}")

                st.caption(text_res.get("domain_shift_note", TEXT_DOMAIN_SHIFT_NOTE))


# ---------------------------------------------------------------------------
# Tab 2: Phishing Link Checker
# ---------------------------------------------------------------------------
with tab_url:
    st.subheader("Phishing link checker")
    st.caption(
        "Extracts safe, URL-string-only lexical features. Submitted links are "
        "never opened or fetched over HTTP."
    )

    st.caption("Try a sample URL:")
    with st.container(horizontal=True):
        for label, sample_url in URL_SAMPLES.items():
            st.button(
                label,
                key=f"sample_url_{label}",
                on_click=_set_url_sample,
                args=(sample_url,),
            )

    url_val = st.text_input(
        "URL to inspect",
        key="url_input",
        placeholder="https://www.example.com",
    )
    if st.button("Analyze URL", type="primary", icon=":material/travel_explore:"):
        st.session_state["url_result"] = _run_url_check(url_val)

    url_res = st.session_state["url_result"]
    if url_res is not None:
        if "error" in url_res:
            st.error(url_res["error"], title="Cannot analyze URL")
        else:
            with st.container(border=True):
                _risk_badge(url_res.get("risk_level", "low"))
                if url_res.get("warning"):
                    st.info(url_res["warning"], title="Model unavailable")

                col1, col2, col3 = st.columns(3)
                prob = url_res.get("phishing_probability")
                col1.metric(
                    "Phishing probability",
                    "Unavailable" if prob is None else f"{prob:.1%}",
                )
                col2.metric("Prediction", str(url_res.get("prediction") or "Lexical only").title())
                col3.metric("Lexical cues found", str(len(url_res.get("risk_cues", []))))

                if url_res.get("dataset_bias_warning"):
                    st.warning(
                        url_res.get("dataset_bias_message", URL_BIAS_MESSAGE),
                        title="PhiUSIIL dataset shortcut bias",
                    )

                cues = url_res.get("risk_cues", [])
                if cues:
                    st.markdown("**Lexical risk cues**")
                    for cue in cues:
                        st.markdown(f"- {cue}")
                else:
                    st.markdown("**Lexical risk cues**: None triggered.")

                st.caption(
                    "URLs are evaluated lexically only — no DNS lookups or HTTP requests are made."
                )


# ---------------------------------------------------------------------------
# Tab 3: Screenshot Forensics (ELA)
# ---------------------------------------------------------------------------
with tab_image:
    st.subheader("Screenshot forensics (Error Level Analysis)")
    st.caption(
        "Re-saves the image at JPEG quality 90 in memory and flags 16×16 blocks "
        "with elevated compression residuals. Preliminary screening only."
    )

    uploaded = st.file_uploader(
        "Upload payment screenshot (PNG, JPG, or JPEG, max 10 MB)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        report, orig_img, ela_img, overlay_img, err = _run_image_check(
            uploaded.name, file_bytes, uploaded.type or "image/png"
        )
        if err:
            st.error(err, title="Upload error")
        elif report is not None and orig_img is not None and ela_img is not None and overlay_img is not None:
            with st.container(border=True):
                c1, c2, c3 = st.columns(3)
                c1.image(
                    orig_img,
                    caption="Original image",
                    alt="Uploaded payment screenshot original image",
                    width="stretch",
                )
                c2.image(
                    ela_img,
                    caption="Enhanced ELA heatmap (Q90)",
                    alt="Enhanced error level analysis residual heatmap for uploaded image",
                    width="stretch",
                )
                c3.image(
                    overlay_img,
                    caption="Hotspot overlay (16×16 blocks)",
                    alt="Original image overlaid with red rectangles on high-residual ELA blocks",
                    width="stretch",
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Heuristic score (0–100)", f"{report['ela_risk_score']:.2f}")
                m2.metric("Hotspot ratio", f"{report['hotspot_ratio']:.4f}")
                m3.metric("Hotspot blocks", f"{report['hotspot_blocks']} / {report['num_blocks']}")
                m4.metric("Format", str(report.get("image_format") or "Unknown"))

                for w in report.get("warnings", []):
                    st.warning(w)

                st.info(
                    report.get(
                        "disclaimer",
                        "Uncalibrated heuristic ELA score for screening only. Not proof of tampering.",
                    ),
                    title="Screening disclaimer",
                )

    st.space("small")
    if st.button("Try synthetic demo receipt", icon=":material/science:"):
        with st.spinner("Generating authentic (Q60) vs. edited (Q92) synthetic receipts..."):
            st.session_state["demo_results"] = run_demo(output_dir=DEMO_OUTPUT_DIR)

    demo_results = st.session_state["demo_results"]
    if demo_results is not None:
        st.caption(
            "Comparison of synthetic UPI demo receipts (authentic saved at JPEG Q60 vs. "
            "edited amount region saved at Q92). Note how flat high-contrast UI screenshots "
            "illustrate raw ELA's sensitivity to recompression quality."
        )
        for label in ("authentic", "tampered"):
            item = demo_results[label]
            title_label = "Authentic synthetic receipt (Q60)" if label == "authentic" else "Edited synthetic receipt (Q92)"
            with st.container(border=True):
                st.markdown(f"**{title_label}**")
                col_orig, col_ela, col_ov = st.columns(3)
                col_orig.image(
                    item["image_path"],
                    caption="Original",
                    alt=f"{title_label} original image",
                    width="stretch",
                )
                col_ela.image(
                    item["ela_image_path"],
                    caption="Enhanced ELA heatmap",
                    alt=f"{title_label} enhanced ELA difference map",
                    width="stretch",
                )
                col_ov.image(
                    item["overlay_image_path"],
                    caption="Hotspot overlay",
                    alt=f"{title_label} overlay highlighting 16x16 hotspot blocks",
                    width="stretch",
                )
                dm1, dm2, dm3 = st.columns(3)
                dm1.metric("Heuristic score (0–100)", f"{item['ela_risk_score']:.2f}")
                dm2.metric("Hotspot ratio", f"{item['hotspot_ratio']:.4f}")
                dm3.metric("Mean / max error", f"{item['mean_error']:.2f} / {item['max_error']:.2f}")
                for w in item.get("warnings", []):
                    st.warning(w)
                st.caption(item.get("disclaimer", ""))


# ---------------------------------------------------------------------------
# Tab 4: Model Cards & Limitations
# ---------------------------------------------------------------------------
with tab_cards:
    st.subheader("Model cards & limitations")

    url_metrics = load_json_metrics(str(URL_METRICS_PATH))
    text_metrics = load_json_metrics(str(TEXT_METRICS_PATH))

    with st.container(border=True):
        st.markdown("### 1. Phishing URL model (`models/url_metrics.json`)")
        if url_metrics is None:
            st.info("`models/url_metrics.json` not found.")
        else:
            ds = url_metrics["dataset"]
            st.caption(
                f"Dataset: {ds['name']} (ucimlrepo id={ds['ucimlrepo_id']}) | "
                f"Selected model: **{url_metrics['selected_model']}** | "
                f"Positive class: `{url_metrics['evaluation_positive_class']}`"
            )
            dedup = ds["deduplicated_counts"]
            raw = ds["raw_counts"]
            u1, u2, u3 = st.columns(3)
            u1.metric("Raw rows", f"{raw['total']:,}")
            u2.metric("Deduplicated rows", f"{dedup['total']:,}")
            u3.metric(
                "Domain overlap (stratified)",
                f"{url_metrics['splits']['stratified']['overlapping_test_domain_ratio']:.2%}",
            )

            st.markdown("**Stratified 80/20 split**")
            st.dataframe(
                _metrics_dict_to_df(url_metrics["stratified_metrics"]),
                hide_index=True,
                width="stretch",
                alt="Phishing URL model metrics and confusion matrix counts on stratified 80/20 split",
            )
            st.markdown("**Domain-grouped 80/20 split (0 overlapping domains)**")
            st.dataframe(
                _metrics_dict_to_df(url_metrics["domain_grouped_metrics"]),
                hide_index=True,
                width="stretch",
                alt="Phishing URL model metrics and confusion matrix counts on domain-grouped 80/20 split",
            )
            st.warning(
                ds.get("dataset_bias_notes", URL_BIAS_MESSAGE),
                title="PhiUSIIL legitimate-URL shortcut bias",
            )

    with st.container(border=True):
        st.markdown("### 2. Scam message detector (`models/text_metrics.json`)")
        if text_metrics is None:
            st.info("`models/text_metrics.json` not found.")
        else:
            tds = text_metrics["dataset"]
            st.caption(
                f"Dataset: {tds['name']} ({tds.get('license', 'CC BY 4.0')}) | "
                f"Selected model: **{text_metrics['selected_model']}** | "
                f"Positive class: `{text_metrics['evaluation_positive_class']}`"
            )
            st.markdown("**Held-out UCI SMS Spam Collection test split (80/20)**")
            st.dataframe(
                _metrics_dict_to_df(text_metrics["uci_test_metrics"]),
                hide_index=True,
                width="stretch",
                alt="SMS spam classifier metrics and confusion matrices on held-out UCI test split",
            )

            custom_eval = text_metrics["custom_india_eval"]
            st.markdown("**Out-of-domain synthetic India/Hinglish/Marathi stress test (20 messages)**")
            st.dataframe(
                _metrics_dict_to_df(
                    {
                        "ml_only": custom_eval["ml_only"],
                        "ml_plus_rules": custom_eval["ml_plus_rules"],
                    }
                ),
                hide_index=True,
                width="stretch",
                alt="Comparison of ML-only vs ML plus multilingual rules on 20 synthetic Indian scam examples",
            )

            lang_rows = []
            for lang, stats in custom_eval.get("by_language", {}).items():
                for mode in ("ml_only", "ml_plus_rules"):
                    m = stats[mode]
                    cm = m["confusion_matrix"]
                    lang_rows.append(
                        {
                            "Language": lang.title(),
                            "Mode": mode,
                            "Precision": m["precision"],
                            "Recall": m["recall"],
                            "F1": m["f1"],
                            "ROC-AUC": m.get("roc_auc"),
                            "TN": cm["tn"],
                            "FP": cm["fp"],
                            "FN": cm["fn"],
                            "TP": cm["tp"],
                        }
                    )
            if lang_rows:
                st.markdown("**Per-language breakdown**")
                st.dataframe(
                    pd.DataFrame(lang_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Per-language evaluation breakdown across English, Hinglish, and Marathi",
                )

            st.info(text_metrics.get("dataset_notes", TEXT_DOMAIN_SHIFT_NOTE), title="Domain shift note")
            st.warning(custom_eval.get("eval_caveat", ""), title="Synthetic evaluation caveat")

    with st.container(border=True):
        st.markdown("### 3. Screenshot forensics (raw ELA)")
        st.markdown(
            "- Raw Error Level Analysis (ELA) compares an image against its JPEG quality-90 re-save "
            "and flags high-residual 16×16 blocks.\n"
            "- **Uncalibrated heuristic**: the 0–100 score is a preliminary screening signal, "
            "not a probability of forgery and never definitive proof of tampering.\n"
            "- **High-contrast UI screenshot limitation**: flat white backgrounds paired with crisp "
            "text edges produce uneven edge residuals even on authentic images. Re-saving a Q60 "
            "synthetic receipt at Q90 can therefore score higher than a Q92 edited composite.\n"
            "- **Messaging-app recompression & non-JPEG inputs**: WhatsApp/Telegram recompression "
            "wipes prior compression traces, and PNG/lossless inputs lack JPEG histories."
        )
