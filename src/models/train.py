"""
src/models/train.py

Train multiple models, calibrate them and optimize the decision threshold for the
business cost matrix on out-of-fold predictions, evaluate once on the test set, and
save the best model + preprocessor.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.models.calibration import CalibratedModel, fit_platt, platt_transform

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)


# Calibrated optima sit near cost_fp / (cost_fp + cost_fn), about 0.04 at $20 / $500,
# so the grid has to reach well below that and be fine enough to resolve it.
THRESHOLD_GRID = np.linspace(0.01, 0.90, 891)


# ─────────────────────────────────────────────
# Cost-sensitive threshold optimization
# ─────────────────────────────────────────────


def optimize_threshold(
    y_true, y_prob, cost_fn: float, cost_fp: float
) -> tuple[float, float]:
    """
    Find the decision threshold that minimizes total business cost.

    Total cost = (FN × cost_FN) + (FP × cost_FP)

    This is the key insight that separates ML engineers from data analysts:
    default threshold of 0.5 optimizes accuracy, not business outcomes.
    """
    y_true = np.asarray(y_true)
    thresholds = THRESHOLD_GRID
    costs = [
        ((y_prob < t) & (y_true == 1)).sum() * cost_fn
        + ((y_prob >= t) & (y_true == 0)).sum() * cost_fp
        for t in thresholds
    ]

    best_idx = np.argmin(costs)
    best_threshold = thresholds[best_idx]
    best_cost = costs[best_idx]

    logger.info(
        f"Optimal threshold: {best_threshold:.3f} | Min cost: ${best_cost:,.0f}"
    )
    return best_threshold, best_cost


# ─────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────


def get_models(config: dict) -> dict:
    cfg = config["models"]
    return {
        "LogisticRegression": LogisticRegression(**cfg["logistic_regression"]),
        "XGBoost": XGBClassifier(**cfg["xgboost"], verbosity=0),
        "LightGBM": LGBMClassifier(**cfg["lightgbm"], verbose=-1),
    }


# ─────────────────────────────────────────────
# Business value
# ─────────────────────────────────────────────


def business_value(tp: int, fp: int, config: dict, retention_rate=None) -> dict:
    """
    Net value of contacting (tp + fp) customers.

    Only the share of contacted churners who actually stay is revenue saved.
    retention_success_rate is an assumption, not something this dataset measures.
    """
    business = config["business"]
    if retention_rate is None:
        retention_rate = business["retention_success_rate"]

    avg_clv = business["avg_monthly_revenue"] * business["avg_clv_months"]
    revenue_saved = tp * retention_rate * avg_clv
    retention_cost = (tp + fp) * business["cost_false_positive"]
    return {
        "revenue_saved_usd": float(revenue_saved),
        "retention_cost_usd": float(retention_cost),
        "net_value_usd": float(revenue_saved - retention_cost),
    }


def retention_sensitivity(tp: int, fp: int, fn: int, tn: int, config: dict) -> dict:
    """
    Net value across retention_success_rate assumptions, at a fixed threshold.

    Includes the contact-everyone policy, which needs no model, so the value the
    model adds over the trivial alternative is visible at every rate.
    """
    business = config["business"]
    avg_clv = business["avg_monthly_revenue"] * business["avg_clv_months"]
    rows = []
    for rate in business["retention_sensitivity_rates"]:
        model_net = business_value(tp, fp, config, rate)["net_value_usd"]
        contact_all_net = business_value(tp + fn, fp + tn, config, rate)[
            "net_value_usd"
        ]
        rows.append(
            {
                "retention_success_rate": rate,
                "net_value_usd": model_net,
                "contact_all_net_value_usd": contact_all_net,
                "value_over_contact_all_usd": model_net - contact_all_net,
            }
        )
    break_even = (
        (tp + fp) * business["cost_false_positive"] / (tp * avg_clv) if tp > 0 else None
    )
    return {"break_even_retention_rate": break_even, "rates": rows}


def capacity_targeting(y_true, y_prob, config: dict) -> list[dict]:
    """
    Results of contacting only the highest-scored share of customers.

    Each row compares the model with random targeting of the same number of
    customers, whose expected precision is the base churn rate. Ranking uses only
    the scores; the labels are used only to count outcomes.
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    churners = int(y_true.sum())
    base_rate = churners / n
    ranked = y_true[np.argsort(-np.asarray(y_prob), kind="stable")]

    rows = []
    for share in config["business"]["targeting_shares"]:
        if not 0 < share <= 1:
            raise ValueError(f"targeting share must be in (0, 1], got {share}")
        # The small offset stops float error dropping a customer (0.29 * 100 < 29)
        k = max(1, int(share * n + 1e-9))
        tp = int(ranked[:k].sum())
        random_tp = base_rate * k
        net = business_value(tp, k - tp, config)["net_value_usd"]
        random_net = business_value(random_tp, k - random_tp, config)["net_value_usd"]
        rows.append(
            {
                "share": share,
                "contacted": k,
                "churners_caught": tp,
                "recall": tp / churners,
                "precision": tp / k,
                "lift": (tp / k) / base_rate,
                "net_value_usd": net,
                "random_recall": k / n,
                "random_precision": base_rate,
                "random_net_value_usd": random_net,
                "value_over_random_usd": net - random_net,
            }
        )
    return rows


# ─────────────────────────────────────────────
# Calibration and risk tiers
# ─────────────────────────────────────────────


def calibration_report(y_true, raw_prob, calibrated_prob) -> dict:
    """Brier score and mean prediction vs. actual churn, before and after."""
    return {
        "actual_churn_rate": float(np.mean(y_true)),
        "mean_prediction_before": float(np.mean(raw_prob)),
        "mean_prediction_after": float(np.mean(calibrated_prob)),
        "brier_before": float(brier_score_loss(y_true, raw_prob)),
        "brier_after": float(brier_score_loss(y_true, calibrated_prob)),
    }


def risk_tier_summary(y_true, y_prob, config: dict) -> dict:
    """Share of customers and observed churn in each API risk tier."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    cutoffs = config["business"]["risk_tier_cutoffs"]
    masks = {
        "Low": y_prob < cutoffs["low"],
        "Medium": (y_prob >= cutoffs["low"]) & (y_prob < cutoffs["high"]),
        "High": y_prob >= cutoffs["high"],
    }
    return {
        tier: {
            "share": float(mask.mean()),
            "mean_prediction": float(y_prob[mask].mean()) if mask.any() else None,
            "observed_churn": float(y_true[mask].mean()) if mask.any() else None,
        }
        for tier, mask in masks.items()
    }


# ─────────────────────────────────────────────
# Full evaluation report
# ─────────────────────────────────────────────


def evaluate_model(model, X_test, y_test, threshold: float, config: dict) -> dict:
    """
    Returns a full dict of metrics for one model at an already-chosen threshold.

    threshold is required: it must come from training data, because tuning it
    here would use the test labels.
    """
    y_prob = model.predict_proba(X_test)[:, 1]

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Recall at the default threshold, as the comparison point for tuning
    _, _, fn_default, tp_default = confusion_matrix(
        y_test, (y_prob >= 0.5).astype(int)
    ).ravel()

    # Business impact calculations
    actual_churners = y_test.sum()
    value = business_value(tp, fp, config)

    calibration = {}
    if isinstance(model, CalibratedModel):
        raw_prob = model.base_model.predict_proba(X_test)[:, 1]
        calibration = {
            "calibration": {
                "slope": model.slope,
                "intercept": model.intercept,
                **calibration_report(y_test, raw_prob, y_prob),
            }
        }

    return {
        # Standard ML metrics
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "avg_precision": float(average_precision_score(y_test, y_prob)),
        "threshold": float(threshold),
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "recall_at_default_threshold": float(tp_default / (tp_default + fn_default)),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0,
        "flagged_share": float((tp + fp) / len(y_pred)),
        # Confusion matrix
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        # Business impact
        "actual_churners": int(actual_churners),
        "caught_churners": int(tp),
        "missed_churners": int(fn),
        "false_alarms": int(fp),
        "retention_success_rate": config["business"]["retention_success_rate"],
        **value,
        "retention_sensitivity": retention_sensitivity(tp, fp, fn, tn, config),
        "capacity_targeting": capacity_targeting(y_test, y_prob, config),
        "risk_tiers": risk_tier_summary(y_test, y_prob, config),
        **calibration,
        # Curves (for dashboard plotting)
        "roc_curve": roc_curve(y_test, y_prob),
        "pr_curve": precision_recall_curve(y_test, y_prob),
    }


# ─────────────────────────────────────────────
# Training pipeline
# ─────────────────────────────────────────────


def build_pipeline(model, config: dict) -> ImbPipeline:
    """Wrap a model so SMOTE is refit on the training part of every CV fold."""
    steps = []
    if config["training"]["use_smote"]:
        steps.append(
            (
                "smote",
                SMOTE(
                    sampling_strategy=config["training"]["smote_sampling_strategy"],
                    random_state=42,
                ),
            )
        )
    steps.append(("clf", model))
    return ImbPipeline(steps)


def out_of_fold_predictions(pipeline, X, y, cv) -> tuple[np.ndarray, list[float]]:
    """
    Score each training row with a model that never saw it.

    Returns the out-of-fold probabilities and the AUC of each fold. Validation
    folds hold only real rows, since the pipeline resamples just the fold's
    training part.
    """
    y = np.asarray(y)
    oof = np.zeros(len(y), dtype=float)
    fold_aucs = []
    for fit_idx, val_idx in cv.split(X, y):
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X[fit_idx], y[fit_idx])
        oof[val_idx] = fold_pipeline.predict_proba(X[val_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[val_idx], oof[val_idx]))
    return oof, fold_aucs


def train_all_models(
    X_train,
    y_train,
    X_test,
    y_test,
    config: dict,
    feature_names: list[str],
) -> tuple[object, str, dict]:
    """
    Train all models and return the best one + all results.

    The calibrator, threshold and model choice all come from out-of-fold predictions
    on the training set. The test set is only scored afterwards, once per model.
    """
    models = get_models(config)
    results = {}
    fitted = {}
    cv = StratifiedKFold(
        n_splits=config["training"]["cv_folds"], shuffle=True, random_state=42
    )
    cost_fn = config["business"]["cost_false_negative"]
    cost_fp = config["business"]["cost_false_positive"]

    for name, model in models.items():
        logger.info(f"\nTraining {name}...")
        pipeline = build_pipeline(model, config)

        oof_prob, fold_aucs = out_of_fold_predictions(pipeline, X_train, y_train, cv)
        cv_auc_mean = float(np.mean(fold_aucs))
        cv_auc_std = float(np.std(fold_aucs))
        logger.info(f"  CV AUC: {cv_auc_mean:.4f} ± {cv_auc_std:.4f}")

        slope, intercept = fit_platt(y_train, oof_prob)
        oof_calibrated = platt_transform(oof_prob, slope, intercept)
        threshold, _ = optimize_threshold(y_train, oof_calibrated, cost_fn, cost_fp)

        # Final fit on the full training set; SMOTE resamples inside fit only.
        # SHAP explains the classifier inside the saved CalibratedModel.
        pipeline.fit(X_train, np.asarray(y_train))
        fitted[name] = CalibratedModel(
            pipeline.named_steps["clf"],
            slope,
            intercept,
            background=np.mean(X_train, axis=0, keepdims=True),
        )

        # Evaluate on held-out test set (no SMOTE applied here)
        metrics = evaluate_model(fitted[name], X_test, y_test, threshold, config)
        metrics["cv_auc_mean"] = cv_auc_mean
        metrics["cv_auc_std"] = cv_auc_std
        metrics["cv_test_auc_gap"] = cv_auc_mean - metrics["roc_auc"]
        metrics["analytic_threshold"] = cost_fp / (cost_fp + cost_fn)
        metrics["risk_tiers_oof"] = risk_tier_summary(y_train, oof_calibrated, config)
        results[name] = metrics

        logger.info(
            f"  Test AUC: {metrics['roc_auc']:.4f} | "
            f"Recall: {metrics['recall']:.3f} | "
            f"Precision: {metrics['precision']:.3f} | "
            f"Net value: ${metrics['net_value_usd']:,.0f}"
        )

    best_model_name = max(results, key=lambda name: results[name]["cv_auc_mean"])
    logger.info(
        f"\n🏆 Best model: {best_model_name} "
        f"(CV AUC={results[best_model_name]['cv_auc_mean']:.4f})"
    )
    return fitted[best_model_name], best_model_name, results


def save_artifacts(model, preprocessor, feature_names, config, engineer=None):
    """Save model + preprocessor + engineer for the API to load."""
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "best_model.joblib")
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    joblib.dump(feature_names, out / "feature_names.joblib")
    if engineer is not None:
        joblib.dump(engineer, out / "engineer.joblib")
        logger.info(
            f"Engineer persisted (monthly_charges_75th_={engineer.monthly_charges_75th_:.2f})"
        )
    logger.info("Artifacts saved → data/processed/")
