"""Train and evaluate URL phishing classifiers on UCI PhiUSIIL (id=967).

Uses ONLY the raw URL string fed through src/url_features.py — never uses
precomputed webpage HTML features or similarity scores from PhiUSIIL.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from src.url_features import (
        FEATURE_COLUMNS,
        explain_url_risk_cues,
        extract_url_features,
        get_registered_domain,
        normalize_url,
        vectorize_urls,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    from url_features import (
        FEATURE_COLUMNS,
        explain_url_risk_cues,
        extract_url_features,
        get_registered_domain,
        normalize_url,
        vectorize_urls,
    )


DEFAULT_CACHE_PATH = Path("data/raw/phiusiil/phiusiil_urls.csv")
DEFAULT_MODEL_PATH = Path("models/url_model.joblib")
DEFAULT_METRICS_PATH = Path("models/url_metrics.json")

SAMPLE_URLS = [
    "https://www.google.com/search?q=python",
    "https://github.com/features",
    "http://192.168.1.45/sbi-kyc-update/login.php?verify=otp",
    "https://secure-bank-kyc-refund.xyz/login@account-verify/update",
    "http://bit.ly/claim-upi-reward-kyc",
]


def load_phiusiil_dataset(cache_path: Path = DEFAULT_CACHE_PATH) -> pd.DataFrame:
    """Load PhiUSIIL (URL + label) from local CSV cache or download via ucimlrepo."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"Loading cached PhiUSIIL dataset from {cache_path}")
        df = pd.read_csv(cache_path)
    else:
        print("Downloading UCI PhiUSIIL Phishing URL dataset (id=967)...")
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=967)
        features_df = dataset.data.features
        targets_df = dataset.data.targets

        # Locate the raw URL column robustly (case-insensitive).
        url_col = next(
            (c for c in features_df.columns if c.lower() == "url"),
            None,
        )
        if url_col is None:
            raise ValueError(
                f"Could not find 'URL' column in PhiUSIIL features: {list(features_df.columns)}"
            )

        label_col = targets_df.columns[0]
        df = pd.DataFrame(
            {
                "URL": features_df[url_col].astype(str),
                "label": targets_df[label_col].astype(int),
            }
        )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        print(f"Cached raw URL + label dataset to {cache_path}")

    # Official UCI PhiUSIIL coding: label=1 is legitimate, label=0 is phishing.
    df = df.dropna(subset=["URL", "label"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df["is_phishing"] = (df["label"] == 0).astype(int)
    return df


def _evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "threshold": threshold,
    }


def _build_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_evaluate(
    cache_path: Path = DEFAULT_CACHE_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    df = load_phiusiil_dataset(cache_path)

    raw_counts = {
        "total": int(len(df)),
        "legitimate_label_1": int((df["label"] == 1).sum()),
        "phishing_label_0": int((df["label"] == 0).sum()),
        "is_phishing_1": int((df["is_phishing"] == 1).sum()),
        "is_phishing_0": int((df["is_phishing"] == 0).sum()),
    }
    print("\nDataset class counts (before deduplication):")
    print(f"  Total rows:               {raw_counts['total']:,}")
    print(f"  Legitimate (label=1 -> 0): {raw_counts['legitimate_label_1']:,}")
    print(f"  Phishing   (label=0 -> 1): {raw_counts['phishing_label_0']:,}")

    # Deduplicate exact normalized URLs.
    df["normalized_url"] = df["URL"].map(normalize_url)
    df_dedup = df.drop_duplicates(subset=["normalized_url"], keep="first").reset_index(
        drop=True
    )
    dedup_counts = {
        "total": int(len(df_dedup)),
        "removed_duplicates": int(len(df) - len(df_dedup)),
        "is_phishing_0_legitimate": int((df_dedup["is_phishing"] == 0).sum()),
        "is_phishing_1_phishing": int((df_dedup["is_phishing"] == 1).sum()),
    }
    print("\nDataset class counts (after normalized URL deduplication):")
    print(f"  Total rows:               {dedup_counts['total']:,}")
    print(f"  Duplicates removed:       {dedup_counts['removed_duplicates']:,}")
    print(f"  Legitimate (is_phishing=0): {dedup_counts['is_phishing_0_legitimate']:,}")
    print(f"  Phishing   (is_phishing=1): {dedup_counts['is_phishing_1_phishing']:,}")

    print("\nExtracting lexical URL-only features...")
    X = vectorize_urls(df_dedup["URL"])
    y = df_dedup["is_phishing"].to_numpy()
    domains = df_dedup["URL"].map(get_registered_domain).to_numpy()

    # 1. Stratified 80/20 train/test split.
    idx = np.arange(len(df_dedup))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=random_state, stratify=y
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_domains = set(domains[train_idx])
    test_domains = set(domains[test_idx])
    overlap_domains = train_domains.intersection(test_domains)
    overlap_ratio = (
        len(overlap_domains) / len(test_domains) if test_domains else 0.0
    )
    print(
        f"\nStratified split domain overlap: {len(overlap_domains):,} / "
        f"{len(test_domains):,} unique test domains ({overlap_ratio:.2%}) also appear in train."
    )

    # 2. Domain-grouped 80/20 evaluation (no shared registered domain across split).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    g_train_idx, g_test_idx = next(gss.split(X, y, groups=domains))
    gX_train, gX_test = X.iloc[g_train_idx], X.iloc[g_test_idx]
    gy_train, gy_test = y[g_train_idx], y[g_test_idx]

    stratified_results: dict[str, dict[str, Any]] = {}
    grouped_results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for name, model in _build_models(random_state=random_state).items():
        print(f"\nTraining {name} (stratified split)...")
        model.fit(X_train, y_train)
        stratified_results[name] = _evaluate_model(model, X_test, y_test)
        trained_models[name] = model

        # Domain-grouped evaluation model.
        print(f"Training {name} (domain-grouped split)...")
        g_model = _build_models(random_state=random_state)[name]
        g_model.fit(gX_train, gy_train)
        grouped_results[name] = _evaluate_model(g_model, gX_test, gy_test)

    # Select best model on stratified test F1 (tie-break by PR-AUC).
    best_model_name = max(
        stratified_results.keys(),
        key=lambda n: (stratified_results[n]["f1"], stratified_results[n]["pr_auc"]),
    )
    best_model = trained_models[best_model_name]

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_model_name,
            "model": best_model,
            "feature_columns": FEATURE_COLUMNS,
        },
        model_path,
    )
    print(f"\nSaved best model ({best_model_name}) to {model_path}")

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCI PhiUSIIL Phishing URL Dataset",
            "ucimlrepo_id": 967,
            "cache_path": Path(cache_path).as_posix(),
            "label_coding": "UCI label=1 (legitimate) -> is_phishing=0; UCI label=0 (phishing) -> is_phishing=1",
            "features_used": "URL-string-only lexical features (no HTML or similarity columns)",
            "dataset_bias_notes": (
                "UCI PhiUSIIL legitimate-URL shortcut: 100% of legitimate "
                "(label=1 / is_phishing=0) rows have has_path=0, has_query=0, "
                "and has_www=1 (bare '://www.' homepages), while phishing rows "
                "include paths (27.19%), queries (6.02%), and non-'www.' hosts "
                "(58.63%). Consequently, real safe URLs containing paths/queries "
                "or lacking a 'www.' prefix (e.g., https://www.google.com/search?q=python "
                "or https://github.com/features) can trigger false positives despite "
                "high in-dataset F1 on both stratified and domain-grouped splits."
            ),
            "raw_counts": raw_counts,
            "deduplicated_counts": dedup_counts,
        },
        "splits": {
            "stratified": {
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "unique_train_domains": int(len(train_domains)),
                "unique_test_domains": int(len(test_domains)),
                "overlapping_test_domains": int(len(overlap_domains)),
                "overlapping_test_domain_ratio": round(float(overlap_ratio), 4),
            },
            "domain_grouped": {
                "train_size": int(len(g_train_idx)),
                "test_size": int(len(g_test_idx)),
                "overlapping_domains": 0,
            },
        },
        "feature_columns": FEATURE_COLUMNS,
        "selected_model": best_model_name,
        "evaluation_positive_class": "is_phishing=1",
        "stratified_metrics": stratified_results,
        "domain_grouped_metrics": grouped_results,
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to {metrics_path}")

    _print_metrics_table("Stratified 80/20 Evaluation", stratified_results)
    _print_metrics_table("Domain-Grouped 80/20 Evaluation", grouped_results)
    return metrics_payload


def _print_metrics_table(title: str, results: dict[str, dict[str, Any]]) -> None:
    print(f"\n=== {title} (positive class: phishing=1) ===")
    header = f"{'Model':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} {'ROC-AUC':>8} {'PR-AUC':>8}  {'CM (TN,FP,FN,TP)'}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        cm = m["confusion_matrix"]
        cm_str = f"({cm['tn']}, {cm['fp']}, {cm['fn']}, {cm['tp']})"
        print(
            f"{name:<22} {m['precision']:>7.4f} {m['recall']:>7.4f} "
            f"{m['f1']:>7.4f} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f}  {cm_str}"
        )


def predict_urls(
    urls: list[str],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[dict[str, Any]]:
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_cols = artifact.get("feature_columns", FEATURE_COLUMNS)

    outputs: list[dict[str, Any]] = []
    for url in urls:
        feats = extract_url_features(url)
        row = pd.DataFrame([feats], columns=feature_cols)
        prob = float(model.predict_proba(row)[0, 1])
        cues = explain_url_risk_cues(feats)
        outputs.append(
            {
                "url": url,
                "phishing_probability": round(prob, 4),
                "prediction": "phishing" if prob >= 0.5 else "legitimate",
                "risk_cues": cues[:5],
            }
        )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run inference with KavachLens URL phishing model."
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Run predictions on 5 sample dummy URLs (or URLs passed via --urls).",
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        default=None,
        help="Optional list of URLs to score when using --predict.",
    )
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_CACHE_PATH),
        help="Path to cached PhiUSIIL CSV file.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to save/load trained URL model.",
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

    if args.predict:
        urls = args.urls if args.urls else SAMPLE_URLS
        preds = predict_urls(urls, model_path=Path(args.model_path))
        print(json.dumps(preds, indent=2))
        return 0

    train_and_evaluate(
        cache_path=Path(args.cache_path),
        model_path=Path(args.model_path),
        metrics_path=Path(args.metrics_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
