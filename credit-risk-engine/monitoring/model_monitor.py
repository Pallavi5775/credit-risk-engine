import argparse
import json
import logging
import __main__
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Make monitor runnable from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.feature_engineering import generate_features
from monitoring.drift import drift_summary


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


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


def load_model_features(bundle_path: Path) -> list[str]:
    if not bundle_path.exists():
        return ["income", "DTI", "score"]
    bundle = joblib.load(bundle_path)
    return bundle.get("features", ["income", "DTI", "score"])


def main():
    parser = argparse.ArgumentParser(description="Run drift checks between reference and recent datasets.")
    parser.add_argument("--reference", required=True, help="Path to reference CSV (typically training window).")
    parser.add_argument("--recent", required=True, help="Path to recent CSV for monitoring.")
    parser.add_argument("--bundle", default="models/saved/pd_bundle.pkl", help="Model bundle path.")
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    parser.add_argument("--ks-p-threshold", type=float, default=0.05)
    parser.add_argument("--output", default="monitoring/latest_drift_report.json")
    args = parser.parse_args()

    ref_path = Path(args.reference)
    recent_path = Path(args.recent)
    bundle_path = Path(args.bundle)

    if not ref_path.exists() or not recent_path.exists():
        raise FileNotFoundError("Reference or recent CSV path does not exist.")

    ref_df = pd.read_csv(ref_path)
    recent_df = pd.read_csv(recent_path)

    ref_df = generate_features(ref_df)
    recent_df = generate_features(recent_df)

    features = load_model_features(bundle_path)
    report = drift_summary(
        train_df=ref_df,
        new_df=recent_df,
        features=features,
        psi_threshold=args.psi_threshold,
        ks_p_threshold=args.ks_p_threshold,
    )

    report.update(
        {
            "reference_rows": int(len(ref_df)),
            "recent_rows": int(len(recent_df)),
            "features_checked": features,
        }
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logging.info(f"Drift report written to {output_path}")
    print(json.dumps(report, indent=2))

    # Exit code convention for automation pipelines:
    # 0 = no drift, 2 = drift detected.
    if report.get("is_drift", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
