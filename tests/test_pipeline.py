"""
tests/test_pipeline.py

Tests for ingestion, feature engineering, and API logic.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ingestion import clean_data, load_config, validate_data
from src.features.engineering import ChurnFeatureEngineer, prepare_features
from src.models import train as train_module
from src.models.train import (
    build_pipeline,
    business_value,
    evaluate_model,
    optimize_threshold,
    out_of_fold_predictions,
    retention_sensitivity,
    train_all_models,
)

# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def raw_df():
    return pd.read_csv("data/raw/telco_churn.csv")


@pytest.fixture
def clean_df(raw_df):
    return clean_data(raw_df)


@pytest.fixture
def config():
    return load_config("configs/config.yaml")


# ── Data ingestion tests ──────────────────────────────────────────


class TestIngestion:
    def test_shape(self, raw_df):
        assert raw_df.shape == (7043, 21)

    def test_clean_no_nulls(self, clean_df):
        assert clean_df.isnull().sum().sum() == 0

    def test_target_is_binary(self, clean_df):
        assert set(clean_df["Churn"].unique()) == {0, 1}

    def test_churn_rate(self, clean_df):
        rate = clean_df["Churn"].mean()
        assert 0.25 < rate < 0.28, f"Churn rate {rate:.3f} out of expected range"

    def test_total_charges_imputed(self, clean_df):
        assert clean_df["TotalCharges"].isnull().sum() == 0
        assert (clean_df["TotalCharges"] >= 0).all()

    def test_validate_passes(self, clean_df):
        # Should not raise
        validate_data(clean_df)


# ── Feature engineering tests ─────────────────────────────────────


class TestFeatureEngineering:
    def test_engineer_adds_columns(self, clean_df):
        df = clean_df.drop(columns=["Churn"])
        eng = ChurnFeatureEngineer()
        out = eng.fit_transform(df)
        for col in [
            "tenure_group",
            "service_count",
            "is_high_value",
            "contract_risk_score",
            "avg_monthly_spend",
            "has_online_services",
        ]:
            assert col in out.columns, f"Missing engineered column: {col}"

    def test_service_count_range(self, clean_df):
        df = clean_df.drop(columns=["Churn"])
        eng = ChurnFeatureEngineer()
        out = eng.fit_transform(df)
        assert out["service_count"].between(0, 6).all()

    def test_contract_risk_score_values(self, clean_df):
        df = clean_df.drop(columns=["Churn"])
        eng = ChurnFeatureEngineer()
        out = eng.fit_transform(df)
        assert set(out["contract_risk_score"].unique()).issubset({0, 1, 2})

    def test_prepare_features_shape(self, clean_df, config):
        X, y, _prep, names, _eng = prepare_features(clean_df, config, fit=True)
        assert X.shape[0] == len(clean_df)
        assert X.shape[1] == len(names)
        assert len(y) == len(clean_df)

    def test_no_nulls_in_processed(self, clean_df, config):
        X, _y, _, _, _ = prepare_features(clean_df, config, fit=True)
        assert not np.isnan(X).any()


# ── Threshold optimization tests ──────────────────────────────────


class TestThresholdOptimization:
    def test_threshold_in_valid_range(self):
        np.random.seed(42)
        y_true = np.random.binomial(1, 0.3, 500)
        y_prob = np.clip(y_true + np.random.normal(0, 0.3, 500), 0, 1)
        t, cost = optimize_threshold(y_true, y_prob, cost_fn=500, cost_fp=20)
        assert 0.05 <= t <= 0.95
        assert cost >= 0

    def test_high_fn_cost_lowers_threshold(self):
        """High FN cost should push threshold down (more aggressive recall)."""
        np.random.seed(42)
        y_true = np.random.binomial(1, 0.3, 1000)
        y_prob = np.clip(y_true * 0.7 + np.random.uniform(0, 0.3, 1000), 0, 1)
        t_high_fn, _ = optimize_threshold(y_true, y_prob, cost_fn=1000, cost_fp=20)
        t_low_fn, _ = optimize_threshold(y_true, y_prob, cost_fn=50, cost_fp=20)
        assert t_high_fn <= t_low_fn


# ── Evaluation integrity tests ────────────────────────────────────


@pytest.fixture
def split_data():
    X, y = make_classification(
        n_samples=500, n_features=8, weights=[0.75], flip_y=0.1, random_state=0
    )
    return X[:400], y[:400], X[400:], y[400:]


@pytest.fixture
def fast_config(config):
    """The real config with smaller models, so training takes under a second."""
    models = config["models"]
    models["xgboost"]["n_estimators"] = 20
    models["lightgbm"]["n_estimators"] = 20
    return config


class TestNoTestSetLeakage:
    def test_threshold_ignores_test_labels(self, split_data, fast_config):
        """Inverting every test label must not move any threshold or the pick."""
        X_train, y_train, X_test, y_test = split_data
        args = (X_train, y_train, X_test)

        _, best, results = train_all_models(*args, y_test, fast_config, [])
        _, best_flip, results_flip = train_all_models(
            *args, 1 - y_test, fast_config, []
        )

        assert best == best_flip
        for name in results:
            assert results[name]["threshold"] == results_flip[name]["threshold"]
            assert results[name]["cv_auc_mean"] == results_flip[name]["cv_auc_mean"]
            # The flip did reach the evaluation, so the checks above have teeth
            assert results[name]["roc_auc"] != results_flip[name]["roc_auc"]

    def test_threshold_only_sees_training_labels(
        self, split_data, fast_config, monkeypatch
    ):
        X_train, y_train, X_test, y_test = split_data
        seen = []
        real = train_module.optimize_threshold

        def spy(y_true, y_prob, cost_fn, cost_fp):
            seen.append(np.asarray(y_true))
            return real(y_true, y_prob, cost_fn, cost_fp)

        monkeypatch.setattr(train_module, "optimize_threshold", spy)
        train_all_models(X_train, y_train, X_test, y_test, fast_config, [])

        assert len(seen) == 3
        for y_seen in seen:
            assert np.array_equal(y_seen, y_train)

    def test_evaluate_model_requires_a_threshold(self, split_data, fast_config):
        X_train, y_train, X_test, y_test = split_data
        model = build_pipeline(
            train_module.get_models(fast_config)["LogisticRegression"], fast_config
        ).fit(X_train, y_train)
        with pytest.raises(TypeError):
            evaluate_model(model, X_test, y_test, config=fast_config)

    def test_selection_uses_cv_not_test_auc(self, split_data, fast_config):
        X_train, y_train, X_test, y_test = split_data
        _, best, results = train_all_models(
            X_train, y_train, X_test, y_test, fast_config, []
        )
        assert results[best]["cv_auc_mean"] == max(
            m["cv_auc_mean"] for m in results.values()
        )

    def test_smote_stays_inside_cv_folds(self, split_data, fast_config, monkeypatch):
        """Validation folds are real rows only, and SMOTE fits on fold data only."""
        X_train, y_train, _, _ = split_data
        fit_sizes = []
        real_fit_resample = train_module.SMOTE.fit_resample

        def spy(self, X, y):
            fit_sizes.append(len(y))
            return real_fit_resample(self, X, y)

        monkeypatch.setattr(train_module.SMOTE, "fit_resample", spy)
        pipeline = build_pipeline(
            train_module.get_models(fast_config)["LogisticRegression"], fast_config
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof, fold_aucs = out_of_fold_predictions(pipeline, X_train, y_train, cv)

        assert fit_sizes == [len(y_train) * 4 // 5] * 5
        assert len(oof) == len(y_train)
        assert len(fold_aucs) == 5


class TestBusinessValue:
    def test_retention_rate_scales_revenue_not_cost(self, config):
        config["business"].update(avg_monthly_revenue=100, avg_clv_months=10)
        config["business"]["cost_false_positive"] = 20
        value = business_value(tp=10, fp=5, config=config, retention_rate=0.5)
        assert value["revenue_saved_usd"] == 5000
        assert value["retention_cost_usd"] == 300
        assert value["net_value_usd"] == 4700

    def test_default_rate_comes_from_config(self, config):
        config["business"]["retention_success_rate"] = 0.25
        assert business_value(10, 5, config) == business_value(10, 5, config, 0.25)

    def test_sensitivity_break_even_is_zero_net_value(self, config):
        sens = retention_sensitivity(tp=100, fp=200, fn=20, tn=680, config=config)
        rate = sens["break_even_retention_rate"]
        assert business_value(100, 200, config, rate)["net_value_usd"] == (
            pytest.approx(0)
        )
        rates = [r["retention_success_rate"] for r in sens["rates"]]
        assert rates == config["business"]["retention_sensitivity_rates"]

    def test_contact_all_baseline_contacts_everyone(self, config):
        sens = retention_sensitivity(tp=100, fp=200, fn=20, tn=680, config=config)
        row = sens["rates"][0]
        expected = business_value(120, 880, config, row["retention_success_rate"])
        assert row["contact_all_net_value_usd"] == expected["net_value_usd"]


# ── Config tests ──────────────────────────────────────────────────


class TestConfig:
    def test_config_loads(self, config):
        assert "data" in config
        assert "models" in config
        assert "business" in config
        assert "features" in config

    def test_cost_matrix_sensible(self, config):
        assert (
            config["business"]["cost_false_negative"]
            > config["business"]["cost_false_positive"]
        )

    def test_retention_rate_is_an_explicit_probability(self, config):
        assert 0 < config["business"]["retention_success_rate"] <= 1

    def test_data_paths_defined(self, config):
        assert "raw_path" in config["data"]
        assert "processed_path" in config["data"]
