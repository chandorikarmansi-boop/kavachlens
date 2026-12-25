"""Train and evaluate SMS spam classifiers on UCI SMS Spam Collection (id=228).

Compares TF-IDF (1-2 grams) + LogisticRegression vs MultinomialNB on a
deduplicated, stratified 80/20 UCI split, then stress-tests ML-only vs
(ML + multilingual rule-based cues) on data/processed/custom_india_scam_eval.csv.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    from src.text_detector import analyze_text
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    from text_detector import analyze_text


DEFAULT_RAW_DIR = Path("data/raw/sms_spam")
DEFAULT_CACHE_CSV = DEFAULT_RAW_DIR / "sms_spam.csv"
DEFAULT_EVAL_CSV = Path("data/processed/custom_india_scam_eval.csv")
DEFAULT_MODEL_PATH = Path("models/text_model.joblib")
DEFAULT_METRICS_PATH = Path("models/text_metrics.json")

UCI_DATASET_PAGE_URL = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
UCI_DIRECT_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_message(text: str) -> str:
    """Normalize whitespace and case for exact duplicate detection."""
    return _WHITESPACE_RE.sub(" ", str(text).strip().lower())


def _parse_sms_tsv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse tab-separated SMSSpamCollection file into (label, text) DataFrame."""
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    rows: list[tuple[str, str]] = []
    for line in decoded.splitlines():
        if not line or "\t" not in line:
            continue
        label, msg = line.split("\t", 1)
        label = label.strip().lower()
        msg = msg.strip()
        if label in ("ham", "spam") and msg:
            rows.append((label, msg))

    if not rows:
        raise ValueError("Parsed 0 valid rows from SMSSpamCollection archive.")
    return pd.DataFrame(rows, columns=["label", "text"])


def _download_archive_and_parse(raw_dir: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "sms_spam_collection.zip"

    urls_to_try = [UCI_DIRECT_ZIP_URL]
    last_err: Exception | None = None
    zip_bytes: bytes | None = None

    for url in urls_to_try:
        try:
            print(f"Downloading SMS Spam Collection archive from {url}...")
            req = urllib.request.Request(
                url, headers={"User-Agent": "KavachLens-Trainer/1.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                zip_bytes = resp.read()
            break
        except Exception as exc:
            last_err = exc

    if zip_bytes is None:
        # Fallback: inspect UCI dataset landing page for zip URL.
        try:
            print(f"Inspecting {UCI_DATASET_PAGE_URL} for download link...")
            req = urllib.request.Request(
                UCI_DATASET_PAGE_URL,
                headers={"User-Agent": "KavachLens-Trainer/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            match = re.search(r'href="([^"]+\.zip)"', html, re.IGNORECASE)
            if match:
                zip_url = match.group(1)
                if zip_url.startswith("/"):
                    zip_url = f"https://archive.ics.uci.edu{zip_url}"
                with urllib.request.urlopen(zip_url, timeout=30) as resp:
                    zip_bytes = resp.read()
        except Exception as exc:
            last_err = exc

    if zip_bytes is None:
        raise RuntimeError(
            f"Failed to download UCI SMS Spam Collection archive: {last_err}"
        )

    zip_path.write_bytes(zip_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        target_name = next(
            (n for n in zf.namelist() if n.endswith("SMSSpamCollection")),
            None,
        )
        if target_name is None:
            raise FileNotFoundError(
                f"SMSSpamCollection not found inside archive: {zf.namelist()}"
            )
        return _parse_sms_tsv_bytes(zf.read(target_name))


def load_sms_spam_dataset(cache_csv: Path = DEFAULT_CACHE_CSV) -> tuple[pd.DataFrame, str]:
    """Load cached UCI SMS Spam Collection or download via ucimlrepo / UCI zip."""
    cache_csv = Path(cache_csv)
    if cache_csv.exists():
        print(f"Loading cached SMS Spam dataset from {cache_csv}")
        df = pd.read_csv(cache_csv)
        source = "local_cache"
    else:
        df = None
        source = ""
        try:
            print("Trying ucimlrepo.fetch_ucirepo(id=228)...")
            from ucimlrepo import fetch_ucirepo

            dataset = fetch_ucirepo(id=228)
            if dataset.data.features is not None and dataset.data.targets is not None:
                feat_df = dataset.data.features
                tgt_df = dataset.data.targets
                text_col = next(
                    (
                        c
                        for c in feat_df.columns
                        if any(k in c.lower() for k in ("text", "message", "sms"))
                    ),
                    None,
                )
                if text_col is not None and len(tgt_df.columns) > 0:
                    df = pd.DataFrame(
                        {
                            "label": tgt_df[tgt_df.columns[0]].astype(str).str.strip().str.lower(),
                            "text": feat_df[text_col].astype(str).str.strip(),
                        }
                    )
                    source = "ucimlrepo_id_228"
                else:
                    print("ucimlrepo(id=228) lacked raw SMS text column; falling back to UCI archive.")
        except Exception as exc:
            print(f"ucimlrepo(id=228) unavailable ({exc}); falling back to UCI archive.")

        if df is None:
            df = _download_archive_and_parse(cache_csv.parent)
            source = "uci_archive_zip"

        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
        print(f"Cached SMS Spam dataset to {cache_csv}")

    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"]) & (df["text"] != "")].reset_index(drop=True)
    df["is_spam"] = (df["label"] == "spam").astype(int)
    return df, source


def _build_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", MultinomialNB()),
            ]
        ),
    }


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result: dict[str, Any] = {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        result["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 4)
    return result


def evaluate_custom_india_set(
    model: Any,
    eval_csv: Path = DEFAULT_EVAL_CSV,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate ML-only vs (ML + rule cues) on synthetic Indian/Hinglish/Marathi set."""
    df_eval = pd.read_csv(eval_csv)
    y_true = df_eval["is_scam"].astype(int).to_numpy()

    ml_probs = model.predict_proba(df_eval["text"].astype(str).tolist())[:, 1]
    ml_preds = (ml_probs >= threshold).astype(int)

    combined_preds: list[int] = []
    combined_scores: list[float] = []
    per_example: list[dict[str, Any]] = []

    for row, prob, ml_p in zip(df_eval.itertuples(index=False), ml_probs, ml_preds):
        analysis = analyze_text(str(row.text), model=model, threshold=threshold)
        comb_pred = int(analysis["predicted_scam"])
        combined_preds.append(comb_pred)
        combined_scores.append(float(analysis["combined_score"]))
        per_example.append(
            {
                "language": row.language,
                "category": row.category,
                "is_scam": int(row.is_scam),
                "ml_prob": round(float(prob), 4),
                "ml_pred": int(ml_p),
                "rule_score": analysis["rule_score"],
                "combined_score": analysis["combined_score"],
                "risk_level": analysis["risk_level"],
                "combined_pred": comb_pred,
                "cue_ids": [c["id"] for c in analysis["triggered_cues"]],
                "text": str(row.text),
            }
        )

    combined_preds_arr = np.asarray(combined_preds, dtype=int)
    combined_scores_arr = np.asarray(combined_scores, dtype=float)

    by_language: dict[str, Any] = {}
    for lang in sorted(df_eval["language"].astype(str).unique()):
        mask = (df_eval["language"].astype(str) == lang).to_numpy()
        by_language[lang] = {
            "count": int(mask.sum()),
            "scam_count": int(y_true[mask].sum()),
            "safe_count": int((y_true[mask] == 0).sum()),
            "ml_only": _compute_binary_metrics(y_true[mask], ml_preds[mask], ml_probs[mask]),
            "ml_plus_rules": _compute_binary_metrics(
                y_true[mask], combined_preds_arr[mask], combined_scores_arr[mask]
            ),
        }

    return {
        "eval_path": Path(eval_csv).as_posix(),
        "eval_caveat": (
            "This 20-message dataset is synthetic, evaluation-only data designed "
            "around common Indian scam patterns, so any 1.0 ml_plus_rules score is "
            "NOT real-world accuracy. On small Hinglish and Marathi slices, ml_only "
            "can show low recall at the default 0.5 threshold (e.g., Hinglish 0.25, "
            "Marathi 0.0) even when roc_auc is 1.0 if scam probabilities rank above "
            "safe messages while staying below 0.5."
        ),
        "total_examples": int(len(df_eval)),
        "scam_examples": int(y_true.sum()),
        "safe_examples": int((y_true == 0).sum()),
        "ml_only": _compute_binary_metrics(y_true, ml_preds, ml_probs),
        "ml_plus_rules": _compute_binary_metrics(
            y_true, combined_preds_arr, combined_scores_arr
        ),
        "by_language": by_language,
        "examples": per_example,
    }


def _print_metrics_table(title: str, results: dict[str, dict[str, Any]]) -> None:
    print(f"\n=== {title} (positive class: spam/scam=1) ===")
    header = f"{'Model':<24} {'Prec':>7} {'Rec':>7} {'F1':>7} {'ROC-AUC':>8} {'PR-AUC':>8}  {'CM (TN,FP,FN,TP)'}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        cm = m["confusion_matrix"]
        cm_str = f"({cm['tn']}, {cm['fp']}, {cm['fn']}, {cm['tp']})"
        print(
            f"{name:<24} {m['precision']:>7.4f} {m['recall']:>7.4f} "
            f"{m['f1']:>7.4f} {m.get('roc_auc', 0.0):>8.4f} {m.get('pr_auc', 0.0):>8.4f}  {cm_str}"
        )


def train_and_evaluate(
    cache_csv: Path = DEFAULT_CACHE_CSV,
    eval_csv: Path = DEFAULT_EVAL_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    df, source = load_sms_spam_dataset(cache_csv)

    raw_counts = {
        "total": int(len(df)),
        "ham_0": int((df["is_spam"] == 0).sum()),
        "spam_1": int((df["is_spam"] == 1).sum()),
    }
    print("\nUCI SMS Spam Collection counts (before deduplication):")
    print(f"  Source:     {source}")
    print(f"  Total rows: {raw_counts['total']:,}")
    print(f"  Ham  (0):   {raw_counts['ham_0']:,}")
    print(f"  Spam (1):   {raw_counts['spam_1']:,}")

    df["norm_text"] = df["text"].map(normalize_message)
    df_dedup = df.drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    dedup_counts = {
        "total": int(len(df_dedup)),
        "removed_duplicates": int(len(df) - len(df_dedup)),
        "ham_0": int((df_dedup["is_spam"] == 0).sum()),
        "spam_1": int((df_dedup["is_spam"] == 1).sum()),
    }
    print("\nUCI SMS Spam Collection counts (after normalized deduplication):")
    print(f"  Total rows:         {dedup_counts['total']:,}")
    print(f"  Duplicates removed: {dedup_counts['removed_duplicates']:,}")
    print(f"  Ham  (0):           {dedup_counts['ham_0']:,}")
    print(f"  Spam (1):           {dedup_counts['spam_1']:,}")

    X = df_dedup["text"].astype(str)
    y = df_dedup["is_spam"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    uci_results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Pipeline] = {}
    for name, pipeline in _build_pipelines(random_state=random_state).items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        uci_results[name] = _compute_binary_metrics(y_test, preds, probs)
        trained_models[name] = pipeline

    best_model_name = max(
        uci_results.keys(),
        key=lambda n: (uci_results[n]["f1"], uci_results[n].get("pr_auc", 0.0)),
    )
    best_model = trained_models[best_model_name]

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_model_name,
            "model": best_model,
        },
        model_path,
    )
    print(f"\nSaved best model ({best_model_name}) to {model_path}")

    _print_metrics_table("UCI SMS Spam Held-Out 80/20 Test", uci_results)

    custom_eval_results = evaluate_custom_india_set(best_model, eval_csv=eval_csv)
    _print_metrics_table(
        "Out-of-Domain Synthetic India/Hinglish/Marathi Eval",
        {
            "ml_only": custom_eval_results["ml_only"],
            "ml_plus_rules": custom_eval_results["ml_plus_rules"],
        },
    )

    # Save concise summary without duplicating verbose example text inside metrics JSON.
    custom_eval_summary = {
        k: v for k, v in custom_eval_results.items() if k != "examples"
    }

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCI SMS Spam Collection",
            "ucimlrepo_id": 228,
            "license": "CC BY 4.0",
            "load_source": source,
            "cache_path": Path(cache_csv).as_posix(),
            "label_coding": "ham -> is_spam=0; spam -> is_spam=1",
            "raw_counts": raw_counts,
            "deduplicated_counts": dedup_counts,
        },
        "dataset_notes": (
            "The UCI SMS Spam Collection consists of 2012-era English/UK SMS messages "
            "(CC BY 4.0) and does NOT represent modern Indian WhatsApp, UPI, Hinglish, "
            "or Marathi scam patterns. To report out-of-domain generalization honestly, "
            "the selected model is also stress-tested on "
            "data/processed/custom_india_scam_eval.csv (20 synthetic, non-personal "
            "evaluation-only examples; never used in training)."
        ),
        "split": {
            "strategy": "stratified 80/20 after normalized message deduplication",
            "random_state": random_state,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "selected_model": best_model_name,
        "evaluation_positive_class": "is_spam=1",
        "uci_test_metrics": uci_results,
        "custom_india_eval": custom_eval_summary,
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics to {metrics_path}")
    return metrics_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run inference with KavachLens SMS/scam text detector."
    )
    parser.add_argument(
        "--predict",
        default=None,
        help="Analyze a single message using the saved ML model + rule cues.",
    )
    parser.add_argument(
        "--cache-csv",
        default=str(DEFAULT_CACHE_CSV),
        help="Path to cached UCI SMS Spam CSV.",
    )
    parser.add_argument(
        "--eval-csv",
        default=str(DEFAULT_EVAL_CSV),
        help="Path to synthetic Indian/Hinglish/Marathi evaluation-only CSV.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to save/load trained text model.",
    )
    parser.add_argument(
        "--metrics-path",
        default=str(DEFAULT_METRICS_PATH),
        help="Path to save evaluation metrics JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.predict is not None:
        model = None
        mp = Path(args.model_path)
        if mp.exists():
            artifact = joblib.load(mp)
            model = artifact["model"]
        result = analyze_text(args.predict, model=model)
        print(json.dumps(result, indent=2))
        return 0

    train_and_evaluate(
        cache_csv=Path(args.cache_csv),
        eval_csv=Path(args.eval_csv),
        model_path=Path(args.model_path),
        metrics_path=Path(args.metrics_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
