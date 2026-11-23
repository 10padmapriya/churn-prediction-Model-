# Churn Prediction + Business Impact Dashboard

![CI](https://github.com/10padmapriya/churn-prediction-Model/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-92%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

An end-to-end ML system that predicts customer churn using **cost-sensitive classification**, served by a **FastAPI backend** with a **React dashboard** showing live business impact in dollar terms.

> **Summary:** Churn is framed as a cost-sensitive problem: a missed churner costs $500 and a false alarm costs $20. Probabilities are calibrated and the decision threshold is tuned for that cost matrix on out-of-fold training predictions. At $20 per contact, the threshold flags 79% of customers and adds only about $4K over contacting everyone. The model's real value is ranking under limited capacity: contacting the top 20% of customers catches 50.8% of churners, a lift of 2.55 over random targeting.

---

## Results

The model is selected on CV AUC. Each calibrator and threshold comes from out-of-fold training predictions, and the test set (1,409 customers) is scored once per model.

| Model | CV AUC (5-fold) | Test AUC | CV-to-test gap | Threshold | Recall | Precision | Net value* |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.847 ± 0.012** | **0.846** | **0.001** | **0.037** | **99.2%** | **33.2%** | **$151,288** |
| XGBoost | 0.842 ± 0.010 | 0.838 | 0.004 | 0.049 | 98.1% | 34.3% | $150,376 |
| LightGBM | 0.838 ± 0.008 | 0.832 | 0.006 | 0.046 | 97.6% | 33.1% | $148,740 |

\*At an assumed `retention_success_rate` of 30%. This dataset cannot measure that rate.

The CV differences are within one fold standard deviation, so Logistic Regression's lead is not decisive.

### Targeting under limited capacity

Logistic Regression on the test set, at 30% assumed retention. Rows come from `business.targeting_shares` in the config and are written to `capacity_targeting` in `data/processed/eval_metrics.json` by `python train_pipeline.py`.

| Contacted | Customers | Churners caught | Recall | Precision | Lift | Net value | Random targeting net | Over random |
|---|---|---|---|---|---|---|---|---|
| Top 10% | 140 | 108 | 28.9% | 77.1% | 2.91 | $47,744 | $14,591 | $33,153 |
| Top 20% | 281 | 190 | 50.8% | 67.6% | 2.55 | $83,300 | $29,287 | $54,013 |
| Top 30% | 422 | 245 | 65.5% | 58.1% | 2.19 | $106,220 | $43,983 | $62,237 |
| Top 50% | 704 | 328 | 87.7% | 46.6% | 1.76 | $139,424 | $73,374 | $66,050 |

Random targeting has an expected recall equal to the share contacted and an expected precision equal to the 26.5% base rate. Recall and lift do not depend on the retention or cost assumptions, but the dollar columns do. In a one-off bootstrap of the test set, the 95% interval is 46.6% to 54.5% for top-20% recall and 2.34 to 2.73 for top-20% lift.

With no capacity limit, wider outreach still wins at these costs: every row above earns less than contacting everyone ($146,852).

### Calibration

SMOTE and class weighting inflate raw scores. Platt scaling, fit on out-of-fold training scores, corrects them. On the test set:

| Model | Actual churn | Mean prediction before | Mean prediction after | Brier before | Brier after |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **26.5%** | **41.2%** | **26.9%** | **0.1648** | **0.1357** |
| XGBoost | 26.5% | 38.8% | 27.1% | 0.1638 | 0.1383 |
| LightGBM | 26.5% | 35.6% | 27.0% | 0.1556 | 0.1398 |

Platt scaling is strictly increasing, so AUC and the targeting table above do not change. Platt also beat isotonic regression on both Brier score and log loss for all three models in a one-off cross-fit on training data. The risk tiers now mean roughly what they say on the test set:

| Tier | Share, raw scores | Observed churn, raw | Share, calibrated | Observed churn, calibrated |
|---|---|---|---|---|
| Low (< 35%) | 46.5% | 5.0% | 65.9% | 11.4% |
| Medium (35% to 65%) | 23.9% | 28.8% | 24.6% | 47.7% |
| High (≥ 65%) | 29.6% | 58.5% | 9.5% | 76.9% |

Summed over the test set, `estimated_clv_at_risk` falls from $905K to $590K, against $583K of CLV among actual churners. The "raw" columns and this sum come from a one-off check. The calibrated tier figures are in `eval_metrics.json`.

### Net value depends on the retention assumption

Logistic Regression on the test set at a fixed threshold of 0.037:

| Retention success rate | Model net value | Contact everyone | Model minus contact everyone |
|---|---|---|---|
| 10% | $35,536 | $30,164 | $5,372 |
| 20% | $93,412 | $88,508 | $4,904 |
| **30% (assumed)** | **$151,288** | **$146,852** | **$4,436** |
| 50% | $267,040 | $263,540 | $3,500 |
| 70% | $382,792 | $380,228 | $2,564 |
| 100% | $556,420 | $555,260 | $1,160 |

The policy breaks even at a 3.9% retention rate. At $20 per contact, almost every customer is worth contacting, and this threshold flags 79% of them. Most of the dollar figure therefore comes from the assumptions, not from the model.

### Corrections to earlier results

Earlier versions of this README reported $555K net value, a 0.006 gap and 0.880 tree-model CV AUC. Those came from three problems, now fixed. Two more problems were fixed later:

- **Threshold:** it was tuned on test labels.
- **Net value:** it assumed every contacted churner stays.
- **SMOTE:** it ran before cross-validation, which inflated tree-model CV AUC by about 0.04. This also produced the false conclusion that XGBoost overfit by 0.044.
- **Probabilities:** mean prediction was 41% against 27% actual churn, which overstated `estimated_clv_at_risk` and the High tier.
- **`/explain`:** for Logistic Regression, every SHAP value it returned was 0, because each customer served as their own background. It now compares against the training-set mean.

### Latency

`POST /predict` took **2.2 ms p50 and 2.4 ms p99** when measured before calibration was added, by `scripts/measure_latency.py` with 2,000 sequential requests to one uvicorn worker over localhost on an idle Apple M5 laptop. This is single-request service time, not latency under concurrent load or on server hardware. Pandas feature engineering and preprocessing take most of it.

Calibration moved `predict_proba` from 0.025 ms to 0.032 ms in a back-to-back run of both versions. That run was on a busy machine, where both versions took about 4.5 ms p50, so this figure moves with machine load. `data/processed/latency.json` still holds the pre-calibration measurement.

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
│   ├── models/train.py            # Multi-model, threshold, capacity-limited targeting
│   ├── models/calibration.py      # Platt scaling and the saved CalibratedModel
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
│   ├── test_pipeline.py           # 46 tests: ingestion, features, threshold, leakage, value, targeting, calibration, SHAP, config
│   ├── test_api.py                # 31 tests: all 5 API endpoints, saved artifact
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
pytest tests/ -v                  # 92 tests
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
  "churn_probability": 0.807,
  "churn_prediction": true,
  "risk_tier": "High",
  "threshold_used": 0.037,
  "estimated_clv_at_risk": 1258.86
}
```

`churn_probability` is calibrated. `churn_prediction` means "worth contacting at the configured costs", not "more likely than not to churn", so most flagged customers are in the Low tier.

### `POST /explain`
Returns SHAP-based top-10 feature drivers for one customer. Powers the waterfall chart in the dashboard. Values are in calibrated log-odds relative to the average training customer: `base_value` plus the SHAP values of all 38 features equals the log-odds of `churn_probability`.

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

The threshold is **0.037**, found by grid search over [0.01, 0.90] on calibrated out-of-fold predictions from the training set. It agrees with the analytic optimum for calibrated probabilities, `FP / (FP + FN)` = 20 / 520 = 0.038. On the test set it gives 99.2% recall at 33.2% precision. Recall at a 0.5 threshold is 51.3%; the 80% in earlier versions was 0.5 on the inflated scores, so the two are not comparable. `evaluate_model` requires a threshold argument, and `tests/test_pipeline.py` checks that inverting the test labels changes neither the calibrator, the threshold nor the selected model.

The earlier grid stopped at 0.10. Calibration moves the optimum well below that, so the floor would have set the threshold on its own. The new grid was justified from the training data and the analytic optimum, and it lowers test net value slightly, from $151,852 at the old 0.110 raw threshold to $151,288.

### No-leakage feature engineering
`ChurnFeatureEngineer` is a proper sklearn transformer. It's fit exclusively on training data and **persisted to `data/processed/engineer.joblib`**. The API loads this artifact — it does not refit on single-customer inputs (which would make `is_high_value` always 0).

### SMOTE: inside each CV fold
SMOTE is the first step of an `imblearn` pipeline with `sampling_strategy=0.5`, so it refits on the training part of each fold. Validation folds and the test set contain only real customers.

The scaler and encoder are fit once on the full training set before CV. Refitting them inside each fold changed CV AUC by at most 0.0002 in a one-off check.

### Platt scaling, saved as a wrapper
`best_model.joblib` holds a `CalibratedModel`: the fitted classifier, its Platt slope and intercept, and the training-set feature means. `predict_proba` returns calibrated probabilities, and SHAP explains the inner classifier. Because Platt scaling is linear in log-odds, multiplying SHAP values by the slope gives an exact explanation on the calibrated scale, which isotonic regression could not offer. The calibrator is fit on models trained on 80% of the data and applied to one trained on 100%, a common and small mismatch.

### Threshold written to config after training
`train_pipeline.py` writes the chosen threshold back to `configs/config.yaml`. The API reads from there. Single source of truth.

---

## Monitoring

```bash
python -m src.models.monitor \
  --reference data/processed/telco_processed.csv \
  --current data/new_batch.csv
```

Reports PSI (Population Stability Index) per feature and prediction distribution drift. PSI > 0.20 triggers a retraining recommendation.

---

## Skills Demonstrated

| Skill | Where |
|---|---|
| Cost-sensitive ML | `src/models/train.py` — `optimize_threshold()` |
| Calibration | `src/models/calibration.py` — Platt scaling on out-of-fold scores |
| Capacity-limited targeting | `src/models/train.py` — `capacity_targeting()` |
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
