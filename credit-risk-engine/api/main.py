from fastapi import FastAPI
import pandas as pd
import numpy as np
import joblib
import os
import sys
import __main__
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin

# Make API runnable from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.lgd_model import calculate_lgd
from models.pd_model import calculate_ead
from risk.var_model import simulate_credit_var
from features.feature_engineering import generate_features
from monitoring.logging import log_prediction
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

app = FastAPI()


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Compatibility transformer for legacy bundles pickled from train.py __main__."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


class SafeLog1p(BaseEstimator, TransformerMixin):
    """Compatibility transformer for legacy bundles pickled from train.py __main__."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        arr = np.clip(arr, 0.0, None)
        return np.log1p(arr)


# Backward-compatibility: older joblib bundles reference these classes as __main__.ClassName.
setattr(__main__, "QuantileClipper", QuantileClipper)
setattr(__main__, "SafeLog1p", SafeLog1p)


def predict_pd(
    model,
    X: pd.DataFrame,
    feature_bounds: dict | None = None,
    use_preprocessing_pipeline: bool = False,
) -> pd.Series:
    X_infer = X.copy()

    if not use_preprocessing_pipeline:
        X_num = X_infer.apply(pd.to_numeric, errors="coerce")
        if X_num.isnull().any().any():
            bad_rows = X_num[X_num.isnull().any(axis=1)].index.tolist()
            raise ValueError(f"Non-numeric or missing feature values in rows: {bad_rows}")

        if feature_bounds:
            for col, limits in feature_bounds.items():
                if col not in X_num.columns:
                    continue
                col_min = limits.get("min")
                col_max = limits.get("max")
                before = X_num[col].copy()
                X_num[col] = X_num[col].clip(lower=col_min, upper=col_max)
                clipped_count = int((before != X_num[col]).sum())
                if clipped_count > 0:
                    logging.warning(
                        f"Clipped {clipped_count} values in '{col}' to training bounds [{col_min}, {col_max}]"
                    )
        X_infer = X_num

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_infer)
        if hasattr(model, "classes_") and len(getattr(model, "classes_", [])) == 1:
            only_class = int(model.classes_[0])
            if only_class == 1:
                return pd.Series([1.0] * len(X_infer), index=X_infer.index)
            return pd.Series([0.0] * len(X_infer), index=X_infer.index)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return pd.Series(proba[:, 1], index=X_infer.index)
        if proba.ndim == 2 and proba.shape[1] == 1:
            return pd.Series(proba[:, 0], index=X_infer.index)
        raise ValueError(f"Unexpected predict_proba output shape: {getattr(proba, 'shape', None)}")

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_infer)
        return pd.Series(1.0 / (1.0 + np.exp(-scores)), index=X_infer.index)

    if hasattr(model, "predict"):
        preds = model.predict(X_infer)
        return pd.Series(preds, index=X_infer.index).astype(float)

    raise ValueError("Model has no supported prediction method (predict_proba/decision_function/predict)")


def build_feature_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in features:
        out[col] = df[col] if col in df.columns else np.nan
    return out

bundle_path = os.path.abspath("models/saved/pd_bundle.pkl")
model_path = os.path.abspath("models/saved/pd_model.pkl")
feature_bounds = None
model_features = ["income", "DTI", "score"]
use_preprocessing_pipeline = False

if os.path.exists(bundle_path):
    logging.info(f"Loading model bundle from: {bundle_path}")
    print(f"--- DIAGNOSTIC: Loading model bundle from: {bundle_path}")
    bundle = joblib.load(bundle_path)
    model = bundle.get("model", bundle)
    feature_bounds = bundle.get("feature_bounds")
    model_features = bundle.get("features", model_features)
    metadata = bundle.get("metadata", {})
    use_preprocessing_pipeline = bool(metadata.get("use_preprocessing_pipeline", False))
else:
    if not os.path.exists(model_path):
        logging.error(f"Model file does not exist at: {model_path}")
        print(f"ERROR: Model file does not exist at: {model_path}")
    else:
        logging.info(f"Loading model from: {model_path}")
        print(f"--- DIAGNOSTIC: Loading model from: {model_path}")
    model = joblib.load(model_path)

@app.post("/score")
def score(data: dict):
    logging.info(f"/score endpoint called with data: {data}")
    df = pd.DataFrame([data])
    logging.info(f"DataFrame created: {df}")
    df = generate_features(df)
    logging.info(f"Features generated: {df}")

    X = build_feature_frame(df, model_features)
    logging.info(f"Features selected for model: {model_features}")

    df["PD"] = predict_pd(
        model,
        X,
        feature_bounds=feature_bounds,
        use_preprocessing_pipeline=use_preprocessing_pipeline,
    )
    df["LGD"] = calculate_lgd(df)
    df["EAD"] = calculate_ead(df)
    df["EL"] = df["PD"] * df["LGD"] * df["EAD"]
    logging.info(f"Model outputs: PD={df['PD'].tolist()}, LGD={df['LGD'].tolist()}, EAD={df['EAD'].tolist()}, EL={df['EL'].tolist()}")

    log_prediction(df.to_dict(orient="records")[0])
    logging.info(f"Prediction logged: {df.to_dict(orient='records')[0]}")

    result = df.to_dict(orient="records")[0]
    logging.info(f"Returning result: {result}")
    return result


@app.post("/portfolio")
def portfolio(file_path: str, sims: int = 20000, rho: float = 0.2, confidence: float = 0.99):
    logging.info(f"/portfolio endpoint called with file_path: {file_path}")
    df = pd.read_csv(file_path)
    logging.info(f"Portfolio DataFrame loaded: {df.head().to_dict()}")

    # Map alternative column names to expected ones
    column_map = {
        "Loan": "loan_amount",
        "Income": "annual_income",
        "Score": "credit_bureau_score",
        "DTI": "DTI",
        "LDG": "LGD",
        "EAD": "EAD",
        "Collateral": "collateral_value",
        "Rating": "rating",
        "Customer": "customer_id",
        "Expected Loss": "EL",
        "PD": "PD",
        "Correlation": "Correlation",
        # Add more mappings as needed
    }
    for old, new in column_map.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)
    logging.info(f"Columns after mapping: {df.columns.tolist()}")

    df = generate_features(df)
    logging.info(f"Features generated: {df.head().to_dict()}")

    X = build_feature_frame(df, model_features)
    logging.info(f"Features selected for model: {model_features}")
    logging.info(f"Feature matrix X (head): {X.head().to_dict()}")
    print("--- DIAGNOSTIC: Feature matrix X (head) ---")
    print(X.head())
    logging.info(f"Feature matrix X dtypes: {X.dtypes.to_dict()}")
    print("--- DIAGNOSTIC: Feature matrix X dtypes ---")
    print(X.dtypes)
    logging.info(f"Model object: {model}")
    print("--- DIAGNOSTIC: Model object ---")
    print(model)
    # Always overwrite PD with model predictions
    df["PD"] = predict_pd(
        model,
        X,
        feature_bounds=feature_bounds,
        use_preprocessing_pipeline=use_preprocessing_pipeline,
    )
    logging.info(f"Overwriting PD column with model predictions: {df['PD'].tolist()}")
    # Preserve provided LGD values and only backfill missing/non-numeric entries.
    provided_lgd = pd.to_numeric(df.get("LGD"), errors="coerce") if "LGD" in df.columns else None
    model_lgd = calculate_lgd(df)
    if provided_lgd is not None:
        df["LGD"] = provided_lgd.fillna(model_lgd)
        logging.info("Used provided LGD where available; filled missing LGD with model LGD")
    else:
        df["LGD"] = model_lgd
        logging.info("No LGD provided in input; used model LGD for all rows")

    df["LGD"] = pd.to_numeric(df["LGD"], errors="coerce").fillna(0.45).clip(lower=0.0, upper=1.0)
    df["EAD"] = calculate_ead(df)
    df["EL"] = df["PD"] * df["LGD"] * df["EAD"]
    logging.info(f"Model outputs: PD={df['PD'].tolist()}, LGD={df['LGD'].tolist()}, EAD={df['EAD'].tolist()}, EL={df['EL'].tolist()}")
    print("--- DIAGNOSTIC ---")
    print("PD:", df['PD'].values)
    print("LGD:", df['LGD'].values)
    print("EAD:", df['EAD'].values)
    print("EL:", df['EL'].values)

    # Use per-loan correlation if available
    print("PD before simulation:", df["PD"].values)
    logging.info(f"PD before simulation: {df['PD'].tolist()}")
    correlation_col = None
    for col in ["Correlation", "correlation", "correlation_col"]:
        if col in df.columns:
            correlation_col = col
            break

    VaR, ES, _ = simulate_credit_var(
        df,
        rho=rho,
        sims=int(sims),
        correlation_col=correlation_col,
        confidence=confidence,
    )
    logging.info(f"Simulated VaR: {VaR}, ES: {ES}")
    print(f"VaR: {VaR}, ES: {ES}")

    import math
    def safe_float(val):
        try:
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return 0.0
            return f
        except Exception:
            return 0.0

    result = {
        "Total Exposure": safe_float(df["EAD"].sum()),
        "Expected Loss": safe_float(df["EL"].sum()),
        "VaR": safe_float(VaR),
        "ES": safe_float(ES)
    }
    print("--- METRICS ---")
    print(result)
    logging.info(f"Returning result: {result}")
    return result
