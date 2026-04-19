"""Training service – trains PD / LGD / EAD models from user-supplied data."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

PD_FEATURES = ["income", "loan_amount", "credit_score", "utilization", "delinquency_count"]
PD_TARGET = "default_flag"

LGD_FEATURES = ["collateral_value", "exposure", "recovery_cost_ratio"]
LGD_TARGET = "lgd"

EAD_FEATURES = ["current_balance", "undrawn_limit", "ccf"]
EAD_TARGET = "ead"


def _validate_columns(df: pd.DataFrame, required: list[str], target: str) -> None:
    missing = [c for c in required + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def train_pd(df: pd.DataFrame) -> dict:
    """Train PD (Logistic Regression) and save model artifact. Returns metrics."""
    _validate_columns(df, PD_FEATURES, PD_TARGET)

    X = df[PD_FEATURES]
    y = df[PD_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y,
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "pd_model.joblib"
    joblib.dump(model, out_path)

    # Save uploaded data for audit
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "pd_training_data.csv", index=False)

    # Invalidate cached model so next prediction uses the new one
    import services.pd_service as ps
    ps._PD_MODEL = None

    return {
        "model": "PD (Logistic Regression)",
        "rows": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "roc_auc": round(auc, 4),
    }


def train_lgd(df: pd.DataFrame) -> dict:
    """Train LGD (Random Forest Regressor) and save model artifact."""
    _validate_columns(df, LGD_FEATURES, LGD_TARGET)

    X = df[LGD_FEATURES]
    y = df[LGD_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=5)
    model.fit(X_train, y_train)

    pred = np.clip(model.predict(X_test), 0.0, 1.0)
    mae = mean_absolute_error(y_test, pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "lgd_model.joblib")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "lgd_training_data.csv", index=False)

    import services.lgd_service as ls
    ls._LGD_MODEL = None

    return {
        "model": "LGD (Random Forest)",
        "rows": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "mae": round(mae, 4),
    }


def train_ead(df: pd.DataFrame) -> dict:
    """Train EAD (Gradient Boosting Regressor) and save model artifact."""
    _validate_columns(df, EAD_FEATURES, EAD_TARGET)

    X = df[EAD_FEATURES]
    y = df[EAD_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    model = GradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)

    pred = np.maximum(model.predict(X_test), 0)
    mae = mean_absolute_error(y_test, pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "ead_model.joblib")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "ead_training_data.csv", index=False)

    import services.ead_service as es
    es._EAD_MODEL = None

    return {
        "model": "EAD (Gradient Boosting)",
        "rows": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "mae": round(mae, 2),
    }
