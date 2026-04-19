import logging
import argparse
import sys
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict

# Make script runnable from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.feature_engineering import generate_features


logging.basicConfig(
    filename="train_debug.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clips each numeric feature using fitted quantile bounds."""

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
    """Applies log1p to non-negative inputs after clipping negatives to zero."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        arr = np.clip(arr, 0.0, None)
        return np.log1p(arr)


@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def safe_metric(fn, y_true, y_score):
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(fn(y_true, y_score))
    except Exception:
        return np.nan


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict:
    return {
        "roc_auc": safe_metric(roc_auc_score, y_true, y_prob),
        "pr_auc": safe_metric(average_precision_score, y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def compute_cv_metrics(estimator, X: pd.DataFrame, y: pd.Series) -> dict | None:
    """Compute out-of-fold metrics for small datasets where holdout splits are unstable."""
    unique_classes, class_counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        return None

    min_class = int(class_counts.min())
    n_splits = min(5, min_class)
    if n_splits < 2:
        return None

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_prob = cross_val_predict(
        estimator,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=None,
    )[:, 1]
    return compute_metrics(y, oof_prob)


def pick_date_column(df: pd.DataFrame) -> str | None:
    candidates = [
        "issue_date",
        "origination_date",
        "application_date",
        "loan_date",
        "date",
        "timestamp",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def split_train_val_test(X: pd.DataFrame, y: pd.Series, df_raw: pd.DataFrame) -> SplitData:
    date_col = pick_date_column(df_raw)

    if date_col is not None:
        temp = pd.DataFrame(index=X.index)
        temp["date"] = pd.to_datetime(df_raw.loc[X.index, date_col], errors="coerce")
        temp["date"] = temp["date"].fillna(pd.Timestamp("1900-01-01"))
        ordered_idx = temp.sort_values("date").index

        X_ord = X.loc[ordered_idx]
        y_ord = y.loc[ordered_idx]

        n = len(X_ord)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        return SplitData(
            X_train=X_ord.iloc[:train_end],
            y_train=y_ord.iloc[:train_end],
            X_val=X_ord.iloc[train_end:val_end],
            y_val=y_ord.iloc[train_end:val_end],
            X_test=X_ord.iloc[val_end:],
            y_test=y_ord.iloc[val_end:],
        )

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=0.50,
        random_state=42,
        stratify=y_tmp if len(np.unique(y_tmp)) > 1 else None,
    )

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )


def create_ood_mask(df: pd.DataFrame) -> pd.Series:
    income = pd.to_numeric(df.get("income"), errors="coerce") if "income" in df.columns else pd.Series(False, index=df.index)
    dti = pd.to_numeric(df.get("DTI"), errors="coerce") if "DTI" in df.columns else pd.Series(False, index=df.index)
    score = pd.to_numeric(df.get("score"), errors="coerce") if "score" in df.columns else pd.Series(False, index=df.index)
    loan_amount = pd.to_numeric(df.get("loan_amount"), errors="coerce") if "loan_amount" in df.columns else pd.Series(False, index=df.index)

    mask = (
        (income > 150000)
        | (dti > 0.60)
        | ((score < 580) & (loan_amount > 300000))
    ).fillna(False)

    # Fallback for small datasets where absolute thresholds can produce no OOD rows.
    # Uses percentile-based extremes to keep OOD validation possible.
    if int(mask.sum()) == 0 and len(df) >= 10:
        percentile_masks = []
        if "income" in df.columns:
            income_num = pd.to_numeric(df["income"], errors="coerce")
            percentile_masks.append((income_num >= income_num.quantile(0.90)).fillna(False))
        if "DTI" in df.columns:
            dti_num = pd.to_numeric(df["DTI"], errors="coerce")
            percentile_masks.append((dti_num >= dti_num.quantile(0.90)).fillna(False))
        if "score" in df.columns:
            score_num = pd.to_numeric(df["score"], errors="coerce")
            percentile_masks.append((score_num <= score_num.quantile(0.10)).fillna(False))
        if "loan_amount" in df.columns:
            loan_num = pd.to_numeric(df["loan_amount"], errors="coerce")
            percentile_masks.append((loan_num >= loan_num.quantile(0.90)).fillna(False))

        if percentile_masks:
            percentile_mask = percentile_masks[0].copy()
            for m in percentile_masks[1:]:
                percentile_mask = percentile_mask | m
            mask = percentile_mask.fillna(False)

    return mask


def build_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str], list[str]]:
    numeric_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    log_cols = [c for c in ["income", "loan_amount", "annual_income"] if c in numeric_cols]
    non_log_numeric_cols = [c for c in numeric_cols if c not in log_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper(lower_q=0.01, upper_q=0.99)),
            ("scaler", RobustScaler()),
        ]
    )

    log_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper(lower_q=0.01, upper_q=0.99)),
            ("log", SafeLog1p()),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if non_log_numeric_cols:
        transformers.append(("num", numeric_pipe, non_log_numeric_cols))
    if log_cols:
        transformers.append(("log_num", log_numeric_pipe, log_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols, log_cols


def maybe_calibrate(estimator, X_train, y_train):
    class_counts = np.bincount(y_train.astype(int)) if len(np.unique(y_train)) > 1 else np.array([len(y_train)])
    min_class_count = int(class_counts.min()) if len(class_counts) > 1 else 0

    if min_class_count < 3:
        logging.warning("Skipping calibration: insufficient class samples for reliable CV.")
        return estimator, False

    cv_folds = min(3, min_class_count)
    calibrated = CalibratedClassifierCV(estimator, method="sigmoid", cv=cv_folds)
    calibrated.fit(X_train, y_train)
    return calibrated, True


def choose_features(df: pd.DataFrame) -> list[str]:
    preferred = ["income", "DTI", "score"]
    risk_flags = [
        "high_dti_low_score",
        "large_loan_vs_income",
        "dti_above_95pct",
        "income_above_95pct",
        "score_below_5pct",
        "loan_to_income_above_95pct",
    ]

    if all(col in df.columns for col in preferred):
        return preferred + [c for c in risk_flags if c in df.columns]

    fallback = [
        "loan_amount",
        "interest_rate",
        "term",
        "customer_age",
        "annual_income",
        "monthly_income",
        "total_debt",
        "DTI",
        "credit_bureau_score",
        "number_of_open_accounts",
        "delinquencies_last_12m",
    ]
    available = [c for c in fallback if c in df.columns]
    if available:
        return available + [c for c in risk_flags if c in df.columns]
    return preferred


def build_candidates(diversify: bool = False) -> dict[str, BaseEstimator]:
    candidates: dict[str, BaseEstimator] = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "hgbt": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42),
    }

    if diversify:
        candidates.update(
            {
                "logreg_l1": LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    penalty="l1",
                    solver="saga",
                    C=0.6,
                ),
                "hgbt_alt": HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.03,
                    max_iter=500,
                    random_state=7,
                ),
                "hgbt_fast": HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.08,
                    max_iter=220,
                    random_state=91,
                ),
            }
        )

    return candidates


def load_training_dataframe(
    training_data_path: str,
    recent_data_path: str | None = None,
    rolling_window_rows: int = 0,
) -> pd.DataFrame:
    base_path = Path(training_data_path)
    if not base_path.exists():
        fallback = Path("data/sample_data.csv")
        if fallback.exists():
            logging.warning(
                "Training data path '%s' not found. Falling back to '%s'.",
                base_path,
                fallback,
            )
            base_path = fallback
        else:
            raise FileNotFoundError(f"Training data path does not exist: {training_data_path}")

    base_df = pd.read_csv(base_path)
    merged_df = base_df.copy()

    if recent_data_path:
        recent_path = Path(recent_data_path)
        if recent_path.exists():
            recent_df = pd.read_csv(recent_path)
            # Normalize common portfolio aliases into canonical training columns.
            alias_to_canonical = {
                "Customer": "customer_id",
                "Income": "annual_income",
                "Score": "credit_bureau_score",
                "Loan": "loan_amount",
                "Collateral": "collateral_value",
                "Rating": "rating",
            }
            for alias, canonical in alias_to_canonical.items():
                if alias not in recent_df.columns:
                    continue
                if canonical in recent_df.columns:
                    recent_df[canonical] = recent_df[canonical].combine_first(recent_df[alias])
                    recent_df = recent_df.drop(columns=[alias])
                else:
                    recent_df = recent_df.rename(columns={alias: canonical})

            merged_df = pd.concat([base_df, recent_df], ignore_index=True, sort=False)
            logging.info(
                "Merged reference (%s rows) + recent (%s rows) for retraining.",
                len(base_df),
                len(recent_df),
            )
        else:
            logging.warning("Recent data path does not exist. Continuing with reference only: %s", recent_path)

    if rolling_window_rows > 0 and len(merged_df) > rolling_window_rows:
        date_col = pick_date_column(merged_df)
        if date_col is not None:
            temp = merged_df.copy()
            temp["_rolling_date"] = pd.to_datetime(temp[date_col], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
            merged_df = temp.sort_values("_rolling_date").tail(rolling_window_rows).drop(columns=["_rolling_date"])
        else:
            merged_df = merged_df.tail(rolling_window_rows).copy()

        logging.info(
            "Applied rolling window: using most recent %s rows for training.",
            rolling_window_rows,
        )

    logging.info(
        "Final training frame rows=%s columns=%s",
        len(merged_df),
        list(merged_df.columns),
    )
    return merged_df


def snapshot_training_baseline(
    training_data_path: str,
    snapshot_dir: str,
    recent_data_path: str | None,
    rolling_window_rows: int,
) -> dict | None:
    source = Path(training_data_path)
    if not source.exists():
        fallback = Path("data/sample_data.csv")
        if fallback.exists():
            source = fallback
        else:
            logging.warning("Baseline snapshot skipped: training source path not found.")
            return None

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir = Path(snapshot_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_csv = target_dir / f"baseline_{ts}.csv"
    snapshot_meta = target_dir / f"baseline_{ts}.meta.json"

    shutil.copy2(source, snapshot_csv)

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "baseline_source": str(source.resolve()),
        "snapshot_csv": str(snapshot_csv.resolve()),
        "snapshot_meta": str(snapshot_meta.resolve()),
        "recent_data": str(Path(recent_data_path).resolve()) if recent_data_path else None,
        "rolling_window_rows": int(rolling_window_rows),
    }
    snapshot_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logging.info("Baseline snapshot saved: %s", snapshot_csv)
    logging.info("Baseline snapshot metadata saved: %s", snapshot_meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train PD model with optional rolling recent-data window.")
    parser.add_argument("--training-data", default="data/sample_data_v2.csv", help="Reference training CSV path")
    parser.add_argument("--recent-data", default=None, help="Optional recent CSV to append before retraining")
    parser.add_argument("--rolling-window-rows", type=int, default=0, help="Keep only the latest N rows after merge (0 disables)")
    parser.add_argument("--snapshot-baseline", action="store_true", help="Save baseline CSV snapshot and metadata before training")
    parser.add_argument("--snapshot-dir", default="data/baselines", help="Directory for baseline snapshots")
    parser.add_argument("--challenger-diversity", action="store_true", help="Use diversified challenger candidates/hyperparameters")
    args = parser.parse_args()

    snapshot_meta = None
    if args.snapshot_baseline:
        snapshot_meta = snapshot_training_baseline(
            training_data_path=args.training_data,
            snapshot_dir=args.snapshot_dir,
            recent_data_path=args.recent_data,
            rolling_window_rows=max(0, int(args.rolling_window_rows)),
        )

    logging.info("Loading training data from %s", args.training_data)
    df = load_training_dataframe(
        training_data_path=args.training_data,
        recent_data_path=args.recent_data,
        rolling_window_rows=max(0, int(args.rolling_window_rows)),
    )

    if "loan_status" not in df.columns:
        raise ValueError("Expected 'loan_status' column is missing in training data.")

    raw_status = df["loan_status"]
    status_norm = raw_status.astype(str).str.strip().str.lower()
    labeled_mask = raw_status.notna() & status_norm.ne("nan")
    dropped_unlabeled = int((~labeled_mask).sum())
    if dropped_unlabeled > 0:
        logging.info("Dropping %s rows without labels (loan_status) before supervised training.", dropped_unlabeled)
        df = df[labeled_mask].copy()
        status_norm = df["loan_status"].astype(str).str.strip().str.lower()

    df["default"] = status_norm.isin(["charged off", "default"]).astype(int)

    logging.info(f"Training data loaded: {df.shape[0]} rows, columns: {df.columns.tolist()}")
    df = generate_features(df)

    features = choose_features(df)
    for col in features:
        if col not in df.columns:
            df[col] = np.nan

    X_all = df[features].copy()
    y_all = df["default"].astype(int)

    ood_mask = create_ood_mask(df)
    X_ood = X_all[ood_mask].copy()
    y_ood = y_all[ood_mask].copy()

    X_main = X_all[~ood_mask].copy()
    y_main = y_all[~ood_mask].copy()

    # Only fallback when too small for stable training, not just because data is small.
    if len(X_main) < 8 or y_main.nunique() < 2:
        logging.warning("Main dataset too small after OOD split; training on full dataset without OOD holdout.")
        X_main, y_main = X_all, y_all
        X_ood = X_all.iloc[0:0].copy()
        y_ood = y_all.iloc[0:0].copy()

    split = split_train_val_test(X_main, y_main, df.loc[X_main.index])

    preprocessor, numeric_cols, categorical_cols, log_cols = build_preprocessor(split.X_train)

    candidates = build_candidates(diversify=bool(args.challenger_diversity))

    results = {}

    use_cv_selection = len(X_main) < 50

    for name, estimator in candidates.items():
        base_pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
        base_pipe.fit(split.X_train, split.y_train)

        calibrated_model, calibrated = maybe_calibrate(base_pipe, split.X_train, split.y_train)

        val_prob = calibrated_model.predict_proba(split.X_val)[:, 1]
        test_prob = calibrated_model.predict_proba(split.X_test)[:, 1]

        val_metrics = compute_metrics(split.y_val, val_prob)
        test_metrics = compute_metrics(split.y_test, test_prob)

        ood_metrics = None
        if len(X_ood) > 0:
            ood_prob = calibrated_model.predict_proba(X_ood)[:, 1]
            ood_metrics = compute_metrics(y_ood, ood_prob)

        cv_metrics = None
        if use_cv_selection:
            cv_metrics = compute_cv_metrics(clone(base_pipe), X_main, y_main)

        results[name] = {
            "model": calibrated_model,
            "calibrated": calibrated,
            "val": val_metrics,
            "test": test_metrics,
            "ood": ood_metrics,
            "cv": cv_metrics,
        }

        logging.info(
            f"Candidate={name}, calibrated={calibrated}, val={val_metrics}, test={test_metrics}, ood={ood_metrics}, cv={cv_metrics}"
        )

    def rank_key(item):
        metrics = item[1].get("cv") if use_cv_selection and item[1].get("cv") else item[1]["val"]
        brier = metrics.get("brier") if metrics else np.inf
        roc = metrics.get("roc_auc") if metrics else -np.inf
        brier_score = brier if np.isfinite(brier) else np.inf
        roc_score = roc if np.isfinite(roc) else -np.inf
        return (brier_score, -roc_score)

    best_name, best_payload = sorted(results.items(), key=rank_key)[0]
    best_model = best_payload["model"]

    train_feature_bounds = {
        col: {
            "min": float(pd.to_numeric(split.X_train[col], errors="coerce").min()),
            "max": float(pd.to_numeric(split.X_train[col], errors="coerce").max()),
        }
        for col in features
        if col in split.X_train.columns
    }

    bundle = {
        "model": best_model,
        "features": features,
        "feature_bounds": train_feature_bounds,
        "metadata": {
            "best_model_name": best_name,
            "candidate_results": {
                k: {
                    "calibrated": v["calibrated"],
                    "val": v["val"],
                    "test": v["test"],
                    "ood": v["ood"],
                    "cv": v["cv"],
                }
                for k, v in results.items()
            },
            "split_counts": {
                "train": int(len(split.X_train)),
                "val": int(len(split.X_val)),
                "test": int(len(split.X_test)),
                "ood": int(len(X_ood)),
            },
            "preprocessing": {
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "log_transformed_cols": log_cols,
                "quantile_clip": {"lower": 0.01, "upper": 0.99},
            },
            "use_preprocessing_pipeline": True,
            "selection_strategy": "cross_validation" if use_cv_selection else "validation_holdout",
            "baseline_snapshot": snapshot_meta,
            "challenger_diversity": bool(args.challenger_diversity),
            "candidate_names": list(candidates.keys()),
        },
    }

    joblib.dump(best_model, "models/saved/pd_model.pkl")
    joblib.dump(bundle, "models/saved/pd_bundle.pkl")

    class_balance = {int(k): int(v) for k, v in pd.Series(y_all).value_counts().sort_index().items()}
    print("Class balance (default):", class_balance)
    print("Chosen features:", features)
    print("OOD rows:", len(X_ood))
    print("Best model:", best_name)
    if use_cv_selection:
        print("Selection strategy: cross-validation (dataset is small)")
        print("CV metrics:", best_payload.get("cv"))
    print("Validation metrics:", best_payload["val"])
    print("Test metrics:", best_payload["test"])
    print("OOD metrics:", best_payload["ood"])
    print("Saved: models/saved/pd_model.pkl and models/saved/pd_bundle.pkl")


if __name__ == "__main__":
    main()
