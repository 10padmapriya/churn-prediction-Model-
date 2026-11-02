# Churn Prediction + Business Impact Dashboard

![CI](https://github.com/10padmapriya/churn-prediction-Model/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-68%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

An end-to-end ML system that predicts customer churn using **cost-sensitive classification**, served by a **FastAPI backend** with a **React dashboard** showing live business impact in dollar terms.

> **Summary:** Churn is framed as a cost-sensitive problem: a missed churner costs $500 and a false alarm costs $20. The decision threshold is tuned for that cost matrix on out-of-fold training predictions and applied once to the test set, which moves recall from 80% to 99%. At an assumed 30% retention success rate, net value on the 1,409 test customers is about $152K. Contacting everyone would earn about $147K, so the threshold adds only about $5K at these costs.

---

## Results

The model is selected on CV AUC. Each threshold comes from out-of-fold training predictions, and the test set (1,409 customers) is scored once per model.

| Model | CV AUC (5-fold) | Test AUC | CV-to-test gap | Threshold | Recall | Precision | Net value* |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.847 ± 0.012** | **0.846** | **0.001** | **0.110** | **98.7%** | **35.4%** | **$151,852** |
| XGBoost | 0.842 ± 0.010 | 0.838 | 0.004 | 0.100 | 96.5% | 37.0% | $149,428 |
| LightGBM | 0.838 ± 0.008 | 0.832 | 0.006 | 0.100 | 94.7% | 37.6% | $146,852 |

\*At an assumed `retention_success_rate` of 30%. This dataset cannot measure that rate.

The CV differences are within one fold standard deviation, so Logistic Regression's lead is not decisive. The XGBoost and LightGBM thresholds sit on the search grid's 0.10 floor.

### Net value depends on the retention assumption

Logistic Regression on the test set at a fixed threshold of 0.110:

| Retention success rate | Model net value | Contact everyone | Model minus contact everyone |
|---|---|---|---|
| 10% | $36,724 | $30,164 | $6,560 |
| 20% | $94,288 | $88,508 | $5,780 |
| **30% (assumed)** | **$151,852** | **$146,852** | **$5,000** |
| 50% | $266,980 | $263,540 | $3,440 |
| 70% | $382,108 | $380,228 | $1,880 |
| 100% | $554,800 | $555,260 | -$460 |

The policy breaks even at a 3.6% retention rate. At $20 per contact, almost every customer is worth contacting, and this threshold flags 74% of them. Most of the dollar figure therefore comes from the assumptions, not from the model. The model's ranking would matter more with a higher contact cost or limited outreach capacity.

### Corrections to earlier results

Earlier versions of this README reported $555K net value, a 0.006 gap and 0.880 tree-model CV AUC. Those came from three problems, now fixed:

- **Threshold:** it was tuned on test labels.
- **Net value:** it assumed every contacted churner stays.
- **SMOTE:** it ran before cross-validation, which inflated tree-model CV AUC by about 0.04. This also produced the false conclusion that XGBoost overfit by 0.044.

### Latency

`POST /predict` takes **2.2 ms p50 and 2.4 ms p99**, measured by `scripts/measure_latency.py` with 2,000 sequential requests to one uvicorn worker over localhost on an Apple M5 laptop. This is single-request service time, not latency under concurrent load or on server hardware. `predict_proba` accounts for 0.013 ms of it; pandas feature engineering and preprocessing take most of the rest.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│            React Dashboard (Vite + Recharts)        │
│  Business Impact · Model Perf · Live Predict · Batch│
└────────────────────┬────────────────────────────────┘
                     │ HTTP/JSON
┌────────────────────▼────────────────────────────────┐
│              FastAPI Backend (Python 3.12)           │
│  /predict  /explain  /predict/batch  /health        │
│  /model/performance                                  │
└────────────────────┬────────────────────────────────┘
                     │ joblib artifacts
┌────────────────────▼────────────────────────────────┐
│              ML Pipeline                             │
│  Ingestion → Feature Eng. → SMOTE → Models → SHAP  │
│  Cost-matrix threshold optimisation → Monitor (PSI) │
└─────────────────────────────────────────────────────┘
```

---

## Project Structure

```
churn-prediction-Model/
├── .github/workflows/ci.yml       # 6-stage CI: lint → test → train → API → Docker → Frontend
├── configs/config.yaml            # All hyperparameters, cost matrix, paths
├── data/
│   ├── raw/                       # Original Telco CSV (gitignored)
│   └── processed/                 # Model artifacts + SHAP charts (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb               # Business-framed EDA
│   ├── 02_shap_analysis.ipynb     # Global + per-customer SHAP
│   └── 03_model_selection.ipynb   # CV vs holdout, calibration, scorecard
├── src/
│   ├── data/ingestion.py          # Load, clean, validate
│   ├── features/engineering.py    # ChurnFeatureEngineer + sklearn pipeline
│   ├── models/train.py            # Multi-model + cost-sensitive threshold
│   ├── models/explain.py          # SHAP per-customer explanations
│   ├── models/monitor.py          # PSI drift detection
│   └── api/main.py                # FastAPI (5 endpoints)
├── frontend/
│   ├── src/
│   │   ├── api.js                 # Centralised fetch client
│   │   ├── hooks.js               # React hooks for each endpoint
│   │   └── ChurnDashboard.jsx     # 4-tab dashboard (fully wired)
│   ├── Dockerfile                 # nginx production build
│   └── package.json
├── tests/
│   ├── test_pipeline.py           # 26 tests: ingestion, features, threshold, leakage, value, config
│   ├── test_api.py                # 27 tests: all 5 API endpoints
│   └── test_monitor.py            # 15 tests: PSI + prediction drift
├── scripts/measure_latency.py     # /predict latency benchmark
├── train_pipeline.py              # Master script: runs full pipeline end-to-end
├── MODEL_CARD.md                  # Mitchell et al. (2019) framework
├── Dockerfile                     # API container
└── docker-compose.yml             # API + frontend services
```

---

## Quickstart

### 1. Install & train

```bash
git clone https://github.com/10padmapriya/churn-prediction-Model
cd churn-prediction-Model

pip install -r requirements.txt

# Trains 3 models on data/raw/telco_churn.csv, writes the chosen threshold to config
python train_pipeline.py
```

### 2. Run the API

```bash
uvicorn src.api.main:app --reload --port 8000
# → http://localhost:8000/docs  (interactive Swagger UI)
```

### 3. Run the dashboard

```bash
cd frontend
cp .env.example .env.local        # VITE_API_URL=http://localhost:8000
npm install
npm run dev
# → http://localhost:5173
```

### 4. Docker (full stack)

```bash
docker-compose up --build
# API  → http://localhost:8000
# UI   → http://localhost:5173
```

### 5. Run tests

```bash
pytest tests/ -v                  # 68 tests
```

---

## API Reference

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 3, "Contract": "Month-to-month", "MonthlyCharges": 89.5, ...}'
```

```json
{
  "churn_probability": 0.8821,
  "churn_prediction": true,
  "risk_tier": "High",
  "threshold_used": 0.110127,
  "estimated_clv_at_risk": 1376.08
}
```

### `POST /explain`
Returns SHAP-based top-10 feature drivers for one customer. Powers the waterfall chart in the dashboard.

### `POST /predict/batch`
Accepts CSV upload. Returns aggregate stats + per-row risk scores.

### `GET /model/performance`
Returns stored evaluation metrics including confusion matrix, business impact figures, and all three model comparisons.

### `GET /health`
Returns model load status, feature count, and current threshold.

---

## Key Engineering Decisions

### Cost-sensitive threshold optimisation
Default classifiers use threshold=0.5 (optimises accuracy). This project minimises:

```
Total cost = (FN × $500) + (FP × $20)
```

The threshold is **0.11**, found by grid search over [0.10, 0.90] on out-of-fold predictions from the training set. On the test set, this moves recall from 80% at the default 0.5 threshold to 99%, and precision to 35%. `evaluate_model` requires a threshold argument, and `tests/test_pipeline.py` checks that inverting the test labels changes neither the threshold nor the selected model.

The unconstrained out-of-fold optimum for Logistic Regression is about 0.08, below the grid's floor. The grid was left unchanged so that it wasn't adjusted after seeing test results.

### No-leakage feature engineering
`ChurnFeatureEngineer` is a proper sklearn transformer. It's fit exclusively on training data and **persisted to `data/processed/engineer.joblib`**. The API loads this artifact — it does not refit on single-customer inputs (which would make `is_high_value` always 0).

### SMOTE: inside each CV fold
SMOTE is the first step of an `imblearn` pipeline with `sampling_strategy=0.5`, so it refits on the training part of each fold. Validation folds and the test set contain only real customers.

The scaler and encoder are fit once on the full training set before CV. Refitting them inside each fold changed CV AUC by at most 0.0002 in a one-off check.

### Probabilities are for ranking
SMOTE and class weighting inflate the scores: mean prediction on the test set is 41% against 27% actual churn. `estimated_clv_at_risk` in the API multiplies that score by CLV, so it is overstated until the model is recalibrated.

### Threshold written to config after training
`train_pipeline.py` writes the chosen threshold back to `configs/config.yaml`. The API reads from there. Single source of truth.

---

## Monitoring

```bash
python src/models/monitor.py \
  --reference data/processed/telco_processed.csv \
  --current data/new_batch.csv
```

Reports PSI (Population Stability Index) per feature and prediction distribution drift. PSI > 0.20 triggers a retraining recommendation.

---

## Skills Demonstrated

| Skill | Where |
|---|---|
| Cost-sensitive ML | `src/models/train.py` — `optimize_threshold()` |
| sklearn custom transformer | `src/features/engineering.py` — `ChurnFeatureEngineer` |
| SHAP explainability | `src/models/explain.py` + `/explain` endpoint |
| FastAPI + Pydantic v2 | `src/api/main.py` — 5 endpoints, lifespan pattern |
| React + custom hooks | `frontend/src/hooks.js` — no mock data |
| PSI drift monitoring | `src/models/monitor.py` |
| CI/CD with quality gates | `.github/workflows/ci.yml` — 6 jobs |
| Docker multi-stage build | `frontend/Dockerfile` — node build → nginx |
| Model card | `MODEL_CARD.md` — Mitchell et al. framework |

---

*Dataset: IBM Telco Customer Churn (public domain)*  
*Author: Padmapriya · NYU Center for Data Science · 2026*
