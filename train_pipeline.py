"""
train_pipeline.py

Master script: runs the full ML pipeline end-to-end.
Usage:
    python train_pipeline.py

Outputs (saved to data/processed/):
    - best_model.joblib
    - preprocessor.joblib
    - feature_names.joblib
    - eval_metrics.json
"""

import json
import logging
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data.ingestion import load_config, run_ingestion
from src.features.engineering import prepare_features
from src.models.train import save_artifacts, train_all_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("CHURN PREDICTION PIPELINE — START")
    logger.info("=" * 60)

    # ── 1. Load config ───────────────────────────────────────────
    config = load_config("configs/config.yaml")

    # ── 2. Ingest & clean raw data ───────────────────────────────
    logger.info("\n[1/5] DATA INGESTION")
    df = run_ingestion("configs/config.yaml")

    # ── 3. Train/test split (stratified) ────────────────────────
    logger.info("\n[2/5] TRAIN/TEST SPLIT")
    df_train, df_test = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=df[config["data"]["target_column"]],
    )
    logger.info(f"Train: {len(df_train):,} | Test: {len(df_test):,}")

    # ── 4. Feature engineering ───────────────────────────────────
    logger.info("\n[3/5] FEATURE ENGINEERING")
    X_train, y_train, preprocessor, feature_names, engineer = prepare_features(
        df_train, config, fit=True
    )
    X_test, y_test, _, _, _ = prepare_features(
        df_test, config, fit=False, preprocessor=preprocessor, engineer=engineer
    )

    # ── 5. Train & evaluate all models ──────────────────────────
    logger.info("\n[4/5] MODEL TRAINING")
    best_model, best_name, all_results = train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
        config,
        feature_names,
    )

    # ── 6. Save artifacts ────────────────────────────────────────
    logger.info("\n[5/5] SAVING ARTIFACTS")
    save_artifacts(best_model, preprocessor, feature_names, config, engineer=engineer)

    # ── Write optimal threshold back to config ────────────────────
    import yaml as _yaml

    best_threshold = all_results[best_name]["threshold"]
    config["training"]["default_threshold"] = round(float(best_threshold), 6)
    with open("configs/config.yaml", "w") as _f:
        _yaml.dump(config, _f, default_flow_style=False, sort_keys=False)
    logger.info(
        f"Optimal threshold {best_threshold:.4f} written to configs/config.yaml"
    )

    # Save metrics (strip non-serializable curve data)
    serializable_results = {}
    for model_name, metrics in all_results.items():
        clean = {k: v for k, v in metrics.items() if k not in ("roc_curve", "pr_curve")}
        serializable_results[model_name] = clean

    metrics_out = Path("data/processed/eval_metrics.json")
    with open(metrics_out, "w") as f:
        json.dump(
            {"best_model": best_name, "models": serializable_results}, f, indent=2
        )
    logger.info(f"Metrics saved → {metrics_out}")

    # ── Print summary ────────────────────────────────────────────
    best = all_results[best_name]
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE — RESULTS SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Best Model       : {best_name}")
    logger.info(f"ROC-AUC          : {best['roc_auc']:.4f}")
    logger.info(f"Recall           : {best['recall']:.4f}")
    logger.info(f"Precision        : {best['precision']:.4f}")
    logger.info(f"Decision Threshold: {best['threshold']:.3f}")
    logger.info(
        f"Churners caught  : {best['caught_churners']} / {best['actual_churners']}"
    )
    logger.info(f"Revenue saved    : ${best['revenue_saved_usd']:>10,.0f}")
    logger.info(f"Retention cost   : ${best['retention_cost_usd']:>10,.0f}")
    logger.info(f"Net value        : ${best['net_value_usd']:>10,.0f}")
    logger.info(f"CV-to-test gap   : {best['cv_test_auc_gap']:.4f}")
    logger.info(
        f"Net value at the assumed "
        f"{best['retention_success_rate']:.0%} retention success rate:"
    )
    for row in best["retention_sensitivity"]["rates"]:
        logger.info(
            f"  retention {row['retention_success_rate']:>4.0%}: "
            f"model ${row['net_value_usd']:>10,.0f} | "
            f"contact everyone ${row['contact_all_net_value_usd']:>10,.0f}"
        )
    calibration = best["calibration"]
    logger.info("Calibration on the test set (fit on training data only):")
    logger.info(
        f"  Actual churn rate : {calibration['actual_churn_rate']:.1%} | "
        f"mean prediction {calibration['mean_prediction_before']:.1%} -> "
        f"{calibration['mean_prediction_after']:.1%}"
    )
    logger.info(
        f"  Brier score       : {calibration['brier_before']:.4f} -> "
        f"{calibration['brier_after']:.4f}"
    )
    logger.info("Risk tiers on the test set:")
    for tier, row in best["risk_tiers"].items():
        logger.info(
            f"  {tier:<6}: {row['share']:>6.1%} of customers | "
            f"observed churn {row['observed_churn']:>6.1%}"
        )
    logger.info(
        f"Capacity-limited targeting on the test set, at "
        f"{best['retention_success_rate']:.0%} retention:"
    )
    for row in best["capacity_targeting"]:
        logger.info(
            f"  top {row['share']:>4.0%} ({row['contacted']:>4} customers): "
            f"recall {row['recall']:>6.1%} | precision {row['precision']:>6.1%} | "
            f"lift {row['lift']:.2f} | net ${row['net_value_usd']:>8,.0f} | "
            f"random ${row['random_net_value_usd']:>8,.0f}"
        )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
