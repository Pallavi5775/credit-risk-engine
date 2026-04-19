from dataclasses import dataclass

import numpy as np
import pandas as pd

from services.model_loader import load_model


@dataclass
class PDInput:
    income: float
    loan_amount: float
    credit_score: int
    utilization: float
    delinquency_count: int


_PD_MODEL = None


def _get_pd_model():
    global _PD_MODEL
    if _PD_MODEL is None:
        _PD_MODEL = load_model("pd_model.joblib")
    return _PD_MODEL


def predict_pd(features: PDInput) -> float:
    """Predict PD and optionally return feature contributions."""
    model = _get_pd_model()
    x = pd.DataFrame(
        [[features.income, features.loan_amount, features.credit_score, features.utilization, features.delinquency_count]],
        columns=["income", "loan_amount", "credit_score", "utilization", "delinquency_count"],
    )
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x)[0][1])
    else:
        prob = float(model.predict(x)[0])
    prob = max(0.01, min(prob, 0.95))

    # Feature contributions (SHAP)
    try:
        import shap
        explainer = shap.LinearExplainer(model, x)
        shap_values = explainer(x)
        contrib = dict(zip(x.columns, shap_values.values[0]))
        # Flag top 2 risk drivers by absolute SHAP value
        sorted_features = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
        risk_drivers = [name for name, value in sorted_features[:2]]
        import logging
        logging.basicConfig(level=logging.INFO)
        logging.info(f"SHAP raw values: {shap_values.values}")
        logging.info(f"Feature contrib dict: {contrib}")
        logging.info(f"Top risk drivers: {risk_drivers}")
    except Exception as e:
        import logging
        logging.basicConfig(level=logging.INFO)
        logging.error(f"SHAP error: {e}")
        contrib = {col: 0.0 for col in x.columns}
        risk_drivers = []
    return prob, contrib, risk_drivers
