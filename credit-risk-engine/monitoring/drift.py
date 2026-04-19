from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def detect_drift(train_df: pd.DataFrame, new_df: pd.DataFrame, column: str, p_threshold: float = 0.05) -> bool:
    """Backwards-compatible KS-test drift flag for a single numeric column."""
    train = pd.to_numeric(train_df[column], errors="coerce").dropna()
    new = pd.to_numeric(new_df[column], errors="coerce").dropna()
    if len(train) == 0 or len(new) == 0:
        return False
    _stat, p_value = ks_2samp(train, new)
    return bool(p_value < p_threshold)


def psi_score(
    expected: pd.Series,
    actual: pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Population Stability Index (PSI) on quantile buckets from expected data."""
    e = pd.to_numeric(expected, errors="coerce").dropna()
    a = pd.to_numeric(actual, errors="coerce").dropna()
    if len(e) == 0 or len(a) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(e, quantiles))
    if len(edges) < 3:
        return 0.0

    e_counts, _ = np.histogram(e, bins=edges)
    a_counts, _ = np.histogram(a, bins=edges)

    e_pct = e_counts / max(e_counts.sum(), 1)
    a_pct = a_counts / max(a_counts.sum(), 1)

    e_pct = np.clip(e_pct, eps, None)
    a_pct = np.clip(a_pct, eps, None)

    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def drift_summary(
    train_df: pd.DataFrame,
    new_df: pd.DataFrame,
    features: list[str],
    psi_threshold: float = 0.20,
    ks_p_threshold: float = 0.05,
) -> dict:
    """Returns per-feature drift metrics and aggregate flag."""
    per_feature = {}
    drifted = []

    for col in features:
        if col not in train_df.columns or col not in new_df.columns:
            continue

        train_col = pd.to_numeric(train_df[col], errors="coerce").dropna()
        new_col = pd.to_numeric(new_df[col], errors="coerce").dropna()
        if len(train_col) == 0 or len(new_col) == 0:
            continue

        stat, p_value = ks_2samp(train_col, new_col)
        psi = psi_score(train_col, new_col)
        is_drift = bool((p_value < ks_p_threshold) or (psi >= psi_threshold))
        if is_drift:
            drifted.append(col)

        per_feature[col] = {
            "ks_stat": float(stat),
            "ks_p_value": float(p_value),
            "psi": float(psi),
            "is_drift": is_drift,
        }

    return {
        "is_drift": len(drifted) > 0,
        "drifted_features": drifted,
        "feature_metrics": per_feature,
        "thresholds": {
            "psi": psi_threshold,
            "ks_p_value": ks_p_threshold,
        },
    }
