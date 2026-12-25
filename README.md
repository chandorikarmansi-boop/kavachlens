# KavachLens — Scam, Phishing Link & Fake Screenshot Checker

KavachLens is an explainable, local-first screening toolkit for everyday digital fraud in India and beyond. It combines three independent analyzers behind both a **FastAPI** backend and an interactive **Streamlit** web interface:

1. **Scam Message Checker** — Multilingual rule-based social-engineering cues (English, Hinglish, transliterated Marathi) paired with a TF-IDF `LogisticRegression` classifier trained on the UCI SMS Spam Collection.
2. **Phishing Link Checker** — Offline, URL-string-only lexical feature extraction (33 features; submitted URLs are **never** fetched or opened) scored by an `XGBoost` classifier trained on UCI PhiUSIIL.
3. **Screenshot Forensics (ELA)** — In-memory JPEG quality-90 Error Level Analysis with `16×16` block hotspot detection, visual heatmaps/overlays, and an uncalibrated `0–100` heuristic screening score.

> **Disclaimer:** KavachLens is a preliminary screening aid only — **not** proof of authenticity or fraud. Always verify suspicious messages, links, or payment screenshots through official apps and phone numbers.

---

## Architecture & Project Structure

```text
kavachlens/
├── app/
│   ├── api.py                   # FastAPI backend (/health, /analyze/url, /analyze/text, /analyze/image)
│   └── streamlit_app.py         # 4-tab Streamlit UI (uses API if configured, else local src/ fallback)
├── src/
│   ├── image_forensics.py       # ELA heatmap, 16x16 hotspot detection, synthetic receipt --demo
│   ├── url_features.py          # Offline lexical URL feature extractor (urllib.parse + offline tldextract)
│   ├── train_url_model.py       # UCI PhiUSIIL (id=967) trainer (stratified + domain-grouped eval)
│   ├── text_detector.py         # Multilingual rule cues, advisory-negation guard, safety tips
│   └── train_text_model.py      # UCI SMS Spam (id=228) trainer + synthetic India/Hinglish/Marathi eval
├── data/
│   ├── raw/                     # Gitignored dataset caches (phiusiil/, sms_spam/, casia2/)
│   └── processed/
│       ├── README.md
│       └── custom_india_scam_eval.csv  # 20 synthetic eval-only messages (never used in training)
├── models/
│   ├── url_metrics.json         # Tracked evaluation metrics & bias notes
│   ├── text_metrics.json        # Tracked evaluation metrics & caveats
│   ├── url_model.joblib         # Gitignored local model binary
│   └── text_model.joblib        # Gitignored local model binary
├── tests/
│   ├── test_url_features.py
│   ├── test_text_detector.py
│   └── test_api.py
├── outputs/                     # Gitignored ELA demo PNGs and artifacts
├── .env.example
├── requirements.txt
└── README.md
```

---

## Windows Setup (`.venv`)

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

### Train local models (optional; caches datasets into `data/raw/` and writes `models/*.joblib`)

```powershell
python src/train_url_model.py
python src/train_text_model.py
```

### Run tests & demos

```powershell
pytest -v
python src/image_forensics.py --demo
python src/train_url_model.py --predict
python src/train_text_model.py --predict "Taatkal: Tumche bank khate aajach band hoil, OTP pathva"
```

### Launch the Streamlit app

```powershell
streamlit run app/streamlit_app.py
```

### Launch the FastAPI backend (optional)

```powershell
uvicorn app.api:app --reload
```

To route the Streamlit UI through FastAPI, copy `.env.example` to `.env` and uncomment `KAVACHLENS_API_URL=http://127.0.0.1:8000`.

---

## Key Evaluation Metrics

All figures below come directly from [models/url_metrics.json](models/url_metrics.json) and [models/text_metrics.json](models/text_metrics.json).

### Phishing URL Model (`XGBoost`, UCI PhiUSIIL id=967)
- **Dataset:** `235,795` raw rows → `234,690` after normalized URL deduplication (`134,849` legitimate, `99,841` phishing; UCI polarity corrected so `is_phishing = (label == 0)`).
- **Stratified domain overlap:** `2,753 / 36,826` unique test domains (`7.48%`) also appear in train.

| Split | Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | CM (TN, FP, FN, TP) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Stratified 80/20 | `logistic_regression` | 0.9988 | 0.9904 | 0.9946 | 0.9976 | 0.9983 | `(26946, 24, 191, 19777)` |
| Stratified 80/20 | `xgboost` *(selected)* | 0.9993 | 0.9940 | 0.9967 | 0.9985 | 0.9988 | `(26956, 14, 119, 19849)` |
| Domain-grouped 80/20 | `logistic_regression` | 0.9983 | 0.9884 | 0.9933 | 0.9970 | 0.9975 | `(26921, 25, 172, 14663)` |
| Domain-grouped 80/20 | `xgboost` | 0.9989 | 0.9927 | 0.9958 | 0.9981 | 0.9983 | `(26930, 16, 109, 14726)` |

### Scam Text Detector (`TF-IDF (1,2) + LogisticRegression`, UCI SMS Spam id=228)
- **Dataset:** `5,574` raw rows (CC BY 4.0) → `5,159` after normalized message deduplication (`4,517` ham, `642` spam).

| Benchmark | Model / Mode | Precision | Recall | F1 | ROC-AUC | PR-AUC | CM (TN, FP, FN, TP) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| UCI 80/20 test | `logistic_regression` *(selected)* | 0.9160 | 0.9375 | 0.9266 | 0.9963 | 0.9797 | `(893, 11, 8, 120)` |
| UCI 80/20 test | `multinomial_nb` | 1.0000 | 0.5234 | 0.6872 | 0.9646 | 0.9222 | `(904, 0, 61, 67)` |
| Synthetic India eval (20) | `ml_only` | 0.7143 | 0.4167 | 0.5263 | 0.7396 | 0.7033 | `(6, 2, 7, 5)` |
| Synthetic India eval (20) | `ml_plus_rules` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `(8, 0, 0, 12)` |

---

## Honest Limitations & Bias Findings

1. **PhiUSIIL legitimate-URL shortcut bias:** In UCI PhiUSIIL, **100%** of legitimate (`label=1`) URLs are bare `://www.` homepages with `has_path=0` and `has_query=0`, whereas phishing URLs include paths (`27.19%`), queries (`6.02%`), and non-`www.` hosts (`58.63%`). Real safe deep links (e.g., `https://github.com/chandorikarmansi-boop/kavachlens`) can therefore trigger false positives. Both the API and UI explicitly surface a bias warning whenever this pattern appears.
2. **2012 UK/English SMS domain shift:** The UCI SMS Spam Collection does not represent modern Indian WhatsApp, UPI, Hinglish, or Marathi scams. On the synthetic stress test, `ml_only` drops to recall `0.25` (Hinglish) and `0.00` (Marathi) at the `0.5` threshold despite `roc_auc: 1.0` (scam probabilities ranked above safe chats but stayed below `0.5`).
3. **Synthetic evaluation caveat:** `data/processed/custom_india_scam_eval.csv` contains 20 synthetic, non-personal evaluation-only messages written around representative Indian scam phrasing. The `1.0` `ml_plus_rules` score is **not** real-world accuracy.
4. **Raw ELA screenshot limitations:** ELA residuals are uncalibrated screening signals, not proof of tampering. On high-contrast flat UI receipts, re-saving a Q60 authentic receipt at Q90 can yield higher residuals along crisp text edges than a Q92 edited composite. Messaging-app recompression (e.g., WhatsApp) and lossless PNG inputs further limit ELA reliability.
