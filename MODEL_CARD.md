# Model Card — Telco Customer Churn Predictor

**Version:** 1.2.0  
**Date:** November 2026  
**Author:** Padmapriya — NYU Center for Data Science

---

## Model Summary

A cost-sensitive binary classifier that predicts the probability of customer churn for a telecom company. The primary business goal is to identify at-risk customers *before* they cancel, enabling proactive retention outreach with measurable ROI.

---

## Model Details

| Attribute | Value |
|---|---|
| Model type | Logistic Regression (L2 regularization) with Platt scaling |
| Input features | 38 (after engineering from 19 raw features) |
| Output | Calibrated churn probability ∈ [0, 1] + binary contact decision |
| Decision threshold | 0.037 (cost-optimized on calibrated out-of-fold training predictions; see below) |
| Calibration | Platt scaling on out-of-fold training scores: slope 0.944, intercept -0.978 |
| Training data | IBM Telco Customer Churn — 5,634 training samples |
| Test data | 1,409 held-out samples (stratified split) |
| Framework | scikit-learn 1.5.2, imbalanced-learn 0.12.4, Python 3.12 |

---

## Intended Use

**Primary use case:** Internal retention team tooling. Flag customers with high churn probability for targeted outreach before they cancel.

**Appropriate uses:**
- Prioritizing which customers receive retention calls or discount offers
- Monthly/weekly churn risk reports for retention managers
- Input signal for downstream customer lifetime value modeling

**Out-of-scope uses:**
- Real-time pricing decisions
- Credit scoring or credit-adjacent decisions
- Any legally regulated use case (FCRA, ECOA, etc.)
- Customer-facing communications (do not tell a customer they are flagged)

---

## Performance Metrics

| Metric | Value | Context |
|---|---|---|
| ROC-AUC | 0.846 | Test set, threshold-independent |
| Recall | 99.2% | At threshold 0.037, vs 51.3% at 0.5 on calibrated probabilities |
| Precision | 33.2% | ~1 in 3 flagged customers actually churns |
| Share of customers flagged | 79% | 1,117 of 1,409 |
| CV AUC (5-fold) | 0.847 ± 0.012 | SMOTE inside each fold; used for model selection |
| CV-to-test AUC gap | 0.001 | Far smaller than the fold std, so treat as "no detectable gap" |
| Churners caught | 371 / 374 | On test set |
| Net business value | $151,288 | Test set, at an assumed 30% retention success rate |
| Brier score | 0.1648 → 0.1357 | Test set, before → after calibration |
| Mean prediction | 41.2% → 26.9% | Test set, before → after, vs 26.5% actual churn |

The calibrator, threshold and model choice use only training data. The test set is scored once per model.

### Targeting under limited capacity

This is the recommended way to use the model when outreach is limited. Test set, at the assumed 30% retention rate:

| Contacted | Customers | Recall | Precision | Lift | Net value | Random targeting net |
|---|---|---|---|---|---|---|
| Top 10% | 140 | 28.9% | 77.1% | 2.91 | $47,744 | $14,591 |
| Top 20% | 281 | 50.8% | 67.6% | 2.55 | $83,300 | $29,287 |
| Top 30% | 422 | 65.5% | 58.1% | 2.19 | $106,220 | $43,983 |
| Top 50% | 704 | 87.7% | 46.6% | 1.76 | $139,424 | $73,374 |

Recall and lift depend only on the ranking. The net-value columns depend on the retention and cost assumptions. In a one-off bootstrap of the test set, the 95% interval for top-20% lift is 2.34 to 2.73.

### Calibration and risk tiers

SMOTE and class weighting inflate raw scores, so the Platt calibrator is fit on out-of-fold training scores. It is strictly increasing, so ranking and AUC do not change. Test-set risk tiers with calibrated probabilities:

| Tier | Share of customers | Observed churn |
|---|---|---|
| Low (< 35%) | 65.9% | 11.4% |
| Medium (35% to 65%) | 24.6% | 47.7% |
| High (≥ 65%) | 9.5% | 76.9% |

### Sensitivity to the retention assumption

`business.retention_success_rate` is the share of contacted churners who stay because of the outreach. This dataset has no campaign outcomes, so the 30% default is an assumption, not an estimate.

| Retention success rate | Model net value | Contact everyone | Difference |
|---|---|---|---|
| 10% | $35,536 | $30,164 | $5,372 |
| 20% | $93,412 | $88,508 | $4,904 |
| **30% (assumed)** | **$151,288** | **$146,852** | **$4,436** |
| 50% | $267,040 | $263,540 | $3,500 |
| 70% | $382,792 | $380,228 | $2,564 |
| 100% | $556,420 | $555,260 | $1,160 |

The policy breaks even at a 3.9% retention rate. **It adds little over contacting every customer**, because a $20 contact is cheap compared with the expected value of a save. The threshold stays fixed in this table and is not re-tuned per rate. Validate the rate with a holdout campaign before quoting these dollar figures as a forecast.

### Why precision is low by design

The cost matrix used to optimize this model:
- **False Negative** (missed churner): **$500** — set by hand. It is about 32% of the $1,560 CLV (24 months × $65), roughly in line with the 30% retention assumption
- **False Positive** (false alarm): **$20** — cost of one proactive retention call/email

A false negative is **25× more costly** than a false positive. Therefore the model is deliberately tuned for high recall (catch almost all churners) at the expense of precision. Retention teams should expect to contact roughly 3 customers for every 1 actual churner.

The 0.037 threshold agrees with the analytic optimum for calibrated probabilities, 20 / (20 + 500) = 0.038. So `churn_prediction` means "worth contacting at these costs", not "likely to churn", and most flagged customers are in the Low risk tier.

---

## Training Data

- **Source:** IBM Telco Customer Churn dataset (public, research use)
- **Size:** 7,043 customer records, 21 raw features
- **Churn rate:** 26.5% (1,869 churned / 5,174 retained)
- **Class imbalance handling:** SMOTE (`sampling_strategy=0.5`) runs inside an `imblearn` pipeline, so it is refit on the training part of each CV fold and on the full training set for the final fit. Validation folds and the test set contain only real customers. Logistic Regression also uses `class_weight=balanced`.
- **Geography:** US telecom customers (generalization to other markets not validated)

### Known data limitations
- Missing TotalCharges for 11 tenure=0 customers, imputed as MonthlyCharges
- No timestamp data — this is a cross-sectional snapshot, not longitudinal
- No customer support interaction data, which is often predictive of churn

---

## Feature Engineering

Six domain-driven features were engineered based on EDA findings:

| Feature | Logic | Motivation |
|---|---|---|
| `contract_risk_score` | Month-to-month=2, One year=1, Two year=0 | Month-to-month customers churn at 43% vs 11% for two-year |
| `tenure_group` | Bucketed into new/growing/loyal/veteran | First-year churn rate of 48% justifies non-linear treatment |
| `service_count` | Count of 6 add-on services subscribed | 0 services → 36% churn; 6 services → 8% churn |
| `avg_monthly_spend` | TotalCharges / (tenure + 1) | Decorrelates TotalCharges from tenure (Pearson r = 0.83) |
| `is_high_value` | MonthlyCharges > 75th percentile | High-value Fiber optic customers simultaneously at-risk |
| `has_online_services` | OnlineSecurity OR OnlineBackup = Yes | Protective compound feature |

All engineered features are computed inside `ChurnFeatureEngineer`, a proper sklearn transformer that is fit exclusively on training data to prevent leakage.

---

## SHAP Feature Importance (Top 5)

| Feature | Mean |SHAP| | Direction |
|---|---|---|
| avg_monthly_spend | 0.888 | Higher spend → higher risk |
| InternetService_Fiber optic | 0.795 | Fiber optic → higher risk |
| tenure | 0.754 | Longer tenure → lower risk |
| contract_risk_score | 0.509 | Month-to-month → higher risk |
| TotalCharges | 0.354 | Higher total → context-dependent |

SHAP values are computed using `LinearExplainer` (exact, no sampling), against the training-set feature means. The table is in the classifier's uncalibrated log-odds. The `/explain` endpoint multiplies by the Platt slope (0.944), so `base_value` plus the SHAP values of all 38 features equals the log-odds of the calibrated probability. Earlier versions of `/explain` returned all-zero values for this model.

---

## Ethical Considerations

### Demographic features
`gender` and `SeniorCitizen` are included as features. Their SHAP importances are low (gender: <0.05 mean |SHAP|), but they should be audited for disparate impact before any production deployment.

**Recommended pre-deployment step:** Run disparate impact analysis segmented by gender and senior citizen status. If churn predictions correlate with protected attributes in a way that leads to differential service quality, remove those features.

### Retention offer equity
If this model is used to offer discounts to at-risk customers, audit whether high-risk customers (who get offers) systematically differ from low-risk customers (who don't) along demographic lines.

---

## Model Limitations

1. **Cross-sectional data:** No temporal signals. The model does not see whether a customer's behavior is worsening over time.
2. **No external signals:** Competitive pricing, outage history, and support tickets are not included.
3. **US telecom only:** Not validated on non-US markets or different product structures.
4. **Precision trade-off:** 66.8% of retention outreach goes to customers who would not have churned. This is acceptable given the cost matrix but should be monitored.
5. **Calibration is global:** one slope and intercept, checked by overall mean, Brier score and risk tier. It was not checked within demographic or contract segments. `estimated_clv_at_risk` also still uses one average CLV of $1,560 for every customer.
6. **Calibrator and final model differ slightly:** the calibrator is fit on models trained on 80% of the training data and applied to the model trained on all of it.
7. **Model drift:** Customer behavior may shift over time. Recommend retraining quarterly and monitoring precision/recall on live outcomes.

---

## Deployment Information

- **API:** FastAPI, `POST /predict` returns probability + risk tier + CLV at risk
- **Latency:** `POST /predict` took 2.2 ms p50 and 2.4 ms p99 (Logistic Regression, before calibration was added). Measured by `scripts/measure_latency.py` with 2,000 sequential requests to one uvicorn worker over localhost on an idle Apple M5 laptop. Nearly all of it is pandas feature engineering and preprocessing. Calibration moved `predict_proba` from 0.025 ms to 0.032 ms in a back-to-back run, where both versions took about 4.5 ms p50 because the machine was busy, so this figure moves with machine load. This does not cover concurrent load, server hardware or `/explain`. `/predict` runs CPU work on the event loop, so concurrent requests queue. The ~15 ms in earlier versions of this card had no benchmark behind it and did not reproduce here
- **Batch support:** `POST /predict/batch` accepts CSV files for bulk scoring
- **Explainability:** `POST /explain` returns SHAP waterfall for any single customer
- **Infrastructure:** Docker-containerized, deployable on any cloud provider

---

## Monitoring Recommendations

| Metric | Check frequency | Alert threshold |
|---|---|---|
| Churn rate in new data | Weekly | ±5pp from training baseline (26.5%) |
| Model AUC on labeled outcomes | Monthly (with 30-day lag) | < 0.78 |
| Feature distribution drift | Monthly | PSI > 0.2 on top 5 features |
| Retention campaign conversion rate | Weekly | < 10% (precision proxy) |

---

*This model card follows the Mitchell et al. (2019) model card framework.*
