"""
src/models/calibration.py

Platt scaling for the churn classifiers.

SMOTE and class weighting inflate raw scores, so they rank customers well but
overstate churn rates. The calibrator is a logistic regression on the logit of
out-of-fold training scores. Because it is strictly increasing, it leaves customer
ranking and AUC unchanged. Because it is linear in log-odds, SHAP values for the
base model convert exactly to the calibrated scale.
"""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


def fit_platt(y_true, raw_prob) -> tuple[float, float]:
    """Fit calibrated log-odds = slope * raw log-odds + intercept."""
    z = logit(np.clip(raw_prob, _EPS, 1 - _EPS)).reshape(-1, 1)
    # Effectively unregularized: two parameters on thousands of rows
    platt = LogisticRegression(C=1e6).fit(z, np.asarray(y_true))
    return float(platt.coef_[0, 0]), float(platt.intercept_[0])


def platt_transform(raw_prob, slope: float, intercept: float) -> np.ndarray:
    """Map raw probabilities to calibrated probabilities."""
    z = logit(np.clip(raw_prob, _EPS, 1 - _EPS))
    return expit(slope * z + intercept)


class CalibratedModel:
    """
    A fitted classifier plus its Platt parameters. This is what the API loads.

    predict_proba returns calibrated probabilities. SHAP needs the underlying
    classifier, so base_model stays available, along with the training-set
    feature means that LinearExplainer uses as its background.
    """

    def __init__(self, base_model, slope: float, intercept: float, background=None):
        self.base_model = base_model
        self.slope = slope
        self.intercept = intercept
        self.background = background

    @property
    def classes_(self):
        return self.base_model.classes_

    def predict_proba(self, X) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        calibrated = platt_transform(raw, self.slope, self.intercept)
        return np.column_stack([1 - calibrated, calibrated])
