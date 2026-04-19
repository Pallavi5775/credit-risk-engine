import logging
import json
import io
import subprocess
import sys
import time
import __main__
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# Make app runnable from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.feature_engineering import generate_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MIN_RECENT_LABELED_ROWS = 200

st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")
st.title("Credit Risk Dashboard")
st.caption("Compact one-screen view")
logging.info("Dashboard started")


def run_command(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=str(cwd) if cwd else None)
    return proc.returncode, proc.stdout, proc.stderr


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


# Backward-compatibility for loading older joblib bundles in Streamlit process.
setattr(__main__, "QuantileClipper", QuantileClipper)
setattr(__main__, "SafeLog1p", SafeLog1p)


def safe_metric(fn, y_true, y_score):
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(fn(y_true, y_score))
    except Exception:
        return np.nan


def derive_default_target(df: pd.DataFrame) -> pd.Series | None:
    if "loan_status" not in df.columns:
        return None
    return df["loan_status"].astype(str).str.strip().str.lower().isin(["charged off", "default"]).astype(int)


def build_feature_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in features:
        out[col] = df[col] if col in df.columns else np.nan
    return out


def predict_pd_bundle(bundle: dict, raw_df: pd.DataFrame) -> pd.Series:
    model = bundle.get("model", bundle)
    features = bundle.get("features", ["income", "DTI", "score"])
    feature_bounds = bundle.get("feature_bounds")
    metadata = bundle.get("metadata", {})
    use_preprocessing_pipeline = bool(metadata.get("use_preprocessing_pipeline", False))

    df_feat = generate_features(raw_df.copy())
    X = build_feature_frame(df_feat, features)

    if not use_preprocessing_pipeline:
        X_num = X.apply(pd.to_numeric, errors="coerce")
        if feature_bounds:
            for col, limits in feature_bounds.items():
                if col not in X_num.columns:
                    continue
                X_num[col] = X_num[col].clip(lower=limits.get("min"), upper=limits.get("max"))
        X = X_num

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return pd.Series(proba[:, 1], index=X.index)
        if proba.ndim == 2 and proba.shape[1] == 1:
            return pd.Series(proba[:, 0], index=X.index)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return pd.Series(1.0 / (1.0 + np.exp(-scores)), index=X.index)
    if hasattr(model, "predict"):
        return pd.Series(model.predict(X), index=X.index).astype(float)
    raise ValueError("Bundle model has no supported prediction method")


def evaluate_bundle(bundle_path: Path, eval_df: pd.DataFrame) -> dict:
    bundle = joblib.load(bundle_path)
    y_true = derive_default_target(eval_df)
    y_pred = predict_pd_bundle(bundle, eval_df)

    if y_true is None:
        return {"ok": False, "reason": "missing_loan_status_labels"}

    metrics = {
        "roc_auc": safe_metric(roc_auc_score, y_true, y_pred),
        "pr_auc": safe_metric(average_precision_score, y_true, y_pred),
        "brier": float(brier_score_loss(y_true, y_pred)),
    }
    return {"ok": True, "metrics": metrics, "rows": int(len(eval_df))}


def build_ab_report(champion_path: Path, challenger_path: Path, eval_path: Path) -> dict:
    eval_df = pd.read_csv(eval_path)
    champion_eval = evaluate_bundle(champion_path, eval_df)
    challenger_eval = evaluate_bundle(challenger_path, eval_df)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "evaluation_path": str(eval_path),
        "champion": champion_eval,
        "challenger": challenger_eval,
        "decision": "",
        "recommended_winner": "",
        "promotion_confirmed": False,
        "tie_epsilon": 1e-6,
    }

    if not champion_eval.get("ok") or not challenger_eval.get("ok"):
        report["decision"] = "ab_test_not_possible"
        report["recommended_winner"] = "none"
        return report

    champ_brier = champion_eval["metrics"].get("brier", np.inf)
    chall_brier = challenger_eval["metrics"].get("brier", np.inf)
    delta = chall_brier - champ_brier
    report["brier_delta"] = float(delta)

    tie_epsilon = float(report["tie_epsilon"])
    if abs(delta) < tie_epsilon:
        report["decision"] = "tie_keep_champion"
        report["recommended_winner"] = "champion"
    elif chall_brier < champ_brier:
        report["decision"] = "challenger_wins"
        report["recommended_winner"] = "challenger"
    else:
        report["decision"] = "champion_wins"
        report["recommended_winner"] = "champion"
    return report


def render_ab_metrics(report: dict) -> None:
    if not report.get("champion", {}).get("ok") or not report.get("challenger", {}).get("ok"):
        return

    st.markdown("#### A/B Metrics")
    a1, a2, a3 = st.columns(3)
    champion_brier = report["champion"]["metrics"]["brier"]
    challenger_brier = report["challenger"]["metrics"]["brier"]
    a1.metric("Champion Brier", f"{champion_brier:.5f}")
    a2.metric("Challenger Brier", f"{challenger_brier:.5f}")
    a3.metric("Delta (Challenger-Champion)", f"{challenger_brier - champion_brier:+.5f}")


def load_json_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def has_labeled_default_data(csv_path: Path) -> bool:
    if not csv_path.exists():
        return False
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return False
    if "loan_status" not in df.columns:
        return False
    status = df["loan_status"]
    return bool(status.notna().any() and status.astype(str).str.strip().str.lower().ne("nan").any())


def labeled_default_row_count(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return 0
    if "loan_status" not in df.columns:
        return 0
    status = df["loan_status"].astype(str).str.strip().str.lower()
    return int((status.ne("nan") & status.ne("")).sum())


def recent_ab_eligibility(recent_path: Path, drift_report_path: Path, min_rows: int) -> tuple[bool, str, int]:
    labeled_rows = labeled_default_row_count(recent_path)
    if labeled_rows < min_rows:
        return False, f"Recent labeled rows are too low: {labeled_rows} (minimum required: {min_rows}).", labeled_rows

    drift_report = load_json_report(drift_report_path) or {}
    if not drift_report.get("is_drift", False):
        return False, "Latest drift report does not indicate drift for the recent window.", labeled_rows

    return True, "eligible", labeled_rows


def drift_feature_severity(metric: dict, psi_threshold: float, ks_p_threshold: float) -> str:
    psi = float(metric.get("psi", 0.0))
    ks_p = float(metric.get("ks_p_value", 1.0))
    if psi >= max(0.5, psi_threshold * 2) or ks_p <= min(0.01, ks_p_threshold / 5):
        return "High"
    if psi >= psi_threshold or ks_p <= ks_p_threshold:
        return "Medium"
    return "Low"


def drift_ui_table(report: dict) -> tuple[str, pd.DataFrame]:
    feature_metrics = report.get("feature_metrics", {})
    thresholds = report.get("thresholds", {})
    psi_threshold = float(thresholds.get("psi", 0.2))
    ks_p_threshold = float(thresholds.get("ks_p_value", 0.05))

    rows = []
    for feat, metric in feature_metrics.items():
        severity = drift_feature_severity(metric, psi_threshold, ks_p_threshold)
        rows.append(
            {
                "feature": feat,
                "severity": severity,
                "is_drift": bool(metric.get("is_drift", False)),
                "psi": float(metric.get("psi", 0.0)),
                "ks_p_value": float(metric.get("ks_p_value", 1.0)),
                "ks_stat": float(metric.get("ks_stat", 0.0)),
            }
        )

    if not rows:
        return "Low", pd.DataFrame(columns=["feature", "severity", "is_drift", "psi", "ks_p_value", "ks_stat"])

    table = pd.DataFrame(rows)
    severity_order = {"High": 3, "Medium": 2, "Low": 1}
    table["_sev_rank"] = table["severity"].map(severity_order).fillna(0)
    table = table.sort_values(["is_drift", "_sev_rank", "psi"], ascending=[False, False, False]).drop(columns=["_sev_rank"])

    flagged = table[table["is_drift"]]
    if not flagged.empty and (flagged["severity"] == "High").any():
        overall = "High"
    elif not flagged.empty:
        overall = "Medium"
    else:
        overall = "Low"
    return overall, table


def report_timestamp(path: Path, report: dict | None) -> str:
    if report:
        for key in ["promotion_confirmed_at", "generated_at", "checked_at"]:
            if report.get(key):
                return str(report[key])
    if path.exists():
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    return "n/a"


def portfolio_status_snapshot(ab_report_path: Path, drift_report_path: Path, pending_report: dict | None) -> dict[str, str]:
    report = pending_report or load_json_report(ab_report_path) or {}
    drift_report = load_json_report(drift_report_path) or {}
    pending = bool(pending_report)

    if pending:
        active_model = "challenger"
        pending_state = f"yes ({report.get('recommended_winner', 'unknown')} recommended)"
    elif drift_report.get("is_drift"):
        active_model = str(report.get("promoted", "active bundle")) if report else "active bundle"
        pending_state = "drift detected"
    else:
        active_model = str(report.get("promoted", "active bundle")) if report else "active bundle"
        pending_state = "no"

    last_winner = str(
        report.get("promoted")
        or report.get("recommended_winner")
        or "n/a"
    )
    timestamp = report_timestamp(ab_report_path, report)
    if timestamp == "n/a":
        timestamp = report_timestamp(drift_report_path, drift_report)

    return {
        "active_model": active_model,
        "pending_state": pending_state,
        "last_winner": last_winner,
        "timestamp": timestamp,
    }


def parse_default_rate(df: pd.DataFrame) -> float:
    if "loan_status" not in df.columns:
        return 0.0
    return float(df["loan_status"].astype(str).str.lower().isin(["charged off", "default"]).mean())


def risk_flag_metrics(df: pd.DataFrame) -> dict[str, float]:
    dti = pd.to_numeric(df.get("DTI"), errors="coerce") if "DTI" in df.columns else pd.Series(index=df.index, dtype=float)
    score = pd.to_numeric(df.get("score", df.get("credit_bureau_score")), errors="coerce")
    income = pd.to_numeric(df.get("income", df.get("annual_income")), errors="coerce")
    loan = pd.to_numeric(df.get("loan", df.get("loan_amount")), errors="coerce")

    if len(df) == 0:
        return {
            "high_dti_low_score": 0.0,
            "large_loan_vs_income": 0.0,
            "dti_above_95pct": 0.0,
            "income_above_95pct": 0.0,
            "score_below_5pct": 0.0,
            "loan_to_income_above_95pct": 0.0,
        }

    high_dti_low_score = ((dti > 0.4) & (score < 650)).fillna(False)
    large_loan_vs_income = (loan > 0.5 * income).fillna(False)
    dti_above_95 = (dti >= dti.quantile(0.95)).fillna(False)
    income_above_95 = (income >= income.quantile(0.95)).fillna(False)
    score_below_5 = (score <= score.quantile(0.05)).fillna(False)
    loan_to_income = loan / income.replace({0: pd.NA})
    lti_above_95 = (loan_to_income >= loan_to_income.quantile(0.95)).fillna(False)

    denom = float(len(df))
    return {
        "high_dti_low_score": float(high_dti_low_score.sum() / denom),
        "large_loan_vs_income": float(large_loan_vs_income.sum() / denom),
        "dti_above_95pct": float(dti_above_95.sum() / denom),
        "income_above_95pct": float(income_above_95.sum() / denom),
        "score_below_5pct": float(score_below_5.sum() / denom),
        "loan_to_income_above_95pct": float(lti_above_95.sum() / denom),
    }

st.markdown(
    """
    <style>
    * {
        background-color: transparent !important;
        color: #f0e6ff !important;
    }
    .stApp {
        background: linear-gradient(135deg, #1a0a3f 0%, #2d1555 25%, #3a1f6f 50%, #1f0d4a 75%, #1a0a3f 100%);
        color: #ffffff;
    }
    .block-container {
        padding-top: 0.7rem;
        padding-bottom: 0.4rem;
        max-width: 98%;
        background: linear-gradient(135deg, #1a0a3f 0%, #2d1555 25%, #3a1f6f 50%, #1f0d4a 75%, #1a0a3f 100%) !important;
    }
    html, body {
        background: linear-gradient(135deg, #1a0a3f 0%, #2d1555 25%, #3a1f6f 50%, #1f0d4a 75%, #1a0a3f 100%) !important;
    }
    h1 {
        margin-bottom: 0.1rem;
        font-size: 1.55rem !important;
        color: #ffffff !important;
    }
    h3, h4 {
        margin-top: 0.25rem;
        margin-bottom: 0.25rem;
        color: #f0e6ff !important;
    }
    p, label, span, div, button {
        color: #f0e6ff !important;
    }
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, rgba(61, 31, 111, 0.5) 0%, rgba(26, 10, 63, 0.4) 100%) !important;
        border: 2px solid #7a4fa0;
        border-radius: 12px;
        padding: 8px;
        box-shadow: 0 0 15px rgba(157, 111, 209, 0.3), inset 0 1px 2px rgba(255, 255, 255, 0.1);
    }
    [data-testid="metric-container"] * {
        color: #ffffff !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1f0d4a 0%, #1a0a3f 100%) !important;
    }
    section.main {
        background: linear-gradient(135deg, #1a0a3f 0%, #2d1555 25%, #3a1f6f 50%, #1f0d4a 75%, #1a0a3f 100%) !important;
    }
    section.main h1, section.main h2, section.main h3, section.main h4,
    section.main p, section.main label, section.main span, section.main div {
        color: #f0f0ff !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, rgba(61, 31, 111, 0.3) 0%, rgba(26, 10, 63, 0.25) 100%) !important;
        border: 2px dashed #7a4fa0 !important;
    }
    [data-testid="stExpander"] {
        background: linear-gradient(135deg, rgba(58, 31, 111, 0.5) 0%, rgba(26, 10, 63, 0.4) 100%) !important;
        border: 1px solid #6a3f90 !important;
        border-radius: 10px;
    }
    [data-testid="stExpanderDetails"] {
        background: linear-gradient(135deg, rgba(58, 31, 111, 0.6) 0%, rgba(26, 10, 63, 0.5) 100%) !important;
    }
    .stAlert {
        background: linear-gradient(135deg, rgba(61, 31, 111, 0.4) 0%, rgba(26, 10, 63, 0.3) 100%) !important;
        color: #ffffff !important;
        border: 1px solid #7a4fa0 !important;
    }
    div.stButton > button {
        background: linear-gradient(180deg, #ff6b7a 0%, #e63946 50%, #d8223c 100%) !important;
        color: #ffffff !important;
        border: 2px solid #ff9eaa !important;
        font-weight: 700;
        width: 100%;
        height: 2.2rem;
        box-shadow: 0 6px 18px rgba(230, 57, 70, 0.4);
    }
    div.stButton > button:hover {
        border: 2px solid #ffc0c8 !important;
        filter: brightness(1.1);
    }
    input, textarea, select {
        background: linear-gradient(135deg, rgba(58, 31, 111, 0.6) 0%, rgba(26, 10, 63, 0.5) 100%) !important;
        color: #f0e6ff !important;
        border: 1px solid #7a4fa0 !important;
    }
    input::placeholder, textarea::placeholder {
        color: #d9a3ff !important;
    }
    .stSlider {
        background: transparent !important;
    }
    [data-testid="stNumberInput"] {
        background: transparent !important;
    }
    canvas, svg {
        background: transparent !important;
    }
    iframe {
        background: transparent !important;
    }
    th, td {
        color: #f0e6ff !important;
        background: rgba(58, 31, 111, 0.4) !important;
        border-color: #7a4fa0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

view_mode = st.sidebar.radio("View", ["Portfolio", "Training Ops"], index=0)

if view_mode == "Training Ops":
    st.markdown("### Training Operations")
    st.caption("Run training and drift workflows directly from Streamlit")

    project_root = Path(__file__).resolve().parent.parent
    training_data_path = project_root / "data" / "sample_data_v2.csv"
    recent_data_path = project_root / "temp.csv"
    monitor_output_path = project_root / "monitoring" / "latest_drift_report.json"

    # Always-visible current dataset and drift health metrics.
    if training_data_path.exists():
        train_df = pd.read_csv(training_data_path)
        default_rate = parse_default_rate(train_df)
    else:
        train_df = pd.DataFrame()
        default_rate = 0.0

    drift_exists = monitor_output_path.exists()
    drift_json = {}
    if drift_exists:
        try:
            drift_json = json.loads(monitor_output_path.read_text(encoding="utf-8"))
        except Exception:
            drift_json = {}

    health_1, health_2, health_3, health_4 = st.columns(4)
    health_1.metric("Training Rows", f"{len(train_df):,}")
    health_2.metric("Default Rate", f"{default_rate * 100:.2f}%")
    health_3.metric("Drift Status", "Detected" if drift_json.get("is_drift") else "Stable")
    health_4.metric("Drifted Features", f"{len(drift_json.get('drifted_features', []))}")

    st.markdown("#### Risk Flags (highlighted)")
    flags = risk_flag_metrics(train_df)
    f1, f2, f3 = st.columns(3)
    f4, f5, f6 = st.columns(3)
    f1.metric("High DTI + Low Score", f"{flags['high_dti_low_score'] * 100:.2f}%")
    f2.metric("Large Loan vs Income", f"{flags['large_loan_vs_income'] * 100:.2f}%")
    f3.metric("DTI Above 95pct", f"{flags['dti_above_95pct'] * 100:.2f}%")
    f4.metric("Income Above 95pct", f"{flags['income_above_95pct'] * 100:.2f}%")
    f5.metric("Score Below 5pct", f"{flags['score_below_5pct'] * 100:.2f}%")
    f6.metric("Loan/Income Above 95pct", f"{flags['loan_to_income_above_95pct'] * 100:.2f}%")

    st.markdown("#### Training Data Upload")
    st.caption("Upload a new training CSV and make it the active training dataset.")
    uploaded_train = st.file_uploader("Upload Training CSV", type=["csv"], key="training_csv_upload")
    if uploaded_train is not None:
        preview_df = pd.read_csv(uploaded_train)
        st.write(f"Rows: {len(preview_df)}, Columns: {len(preview_df.columns)}")
        st.dataframe(preview_df.head(5), use_container_width=True)
        if st.button("Use Uploaded File as Training Data"):
            training_data_path.parent.mkdir(parents=True, exist_ok=True)
            preview_df.to_csv(training_data_path, index=False)
            backup_path = project_root / "data" / "sample_data_uploaded.csv"
            preview_df.to_csv(backup_path, index=False)
            st.success(f"Training dataset updated: {training_data_path}")
            st.caption(f"Backup copy saved: {backup_path}")

    st.caption(f"Reference CSV: {training_data_path}")
    st.caption(f"Recent CSV: {recent_data_path}")
    st.caption(f"Drift report: {monitor_output_path}")

    st.markdown("#### Continuous Running")
    auto_run = st.checkbox("Enable continuous monitor/retrain loop", value=False)
    interval_seconds = st.number_input("Loop interval (seconds)", min_value=10, max_value=86400, value=300, step=10)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Run Training Now"):
            code, out, err = run_command([sys.executable, "models/train.py"], cwd=project_root)
            st.write(f"Exit code: {code}")
            if out:
                st.code(out[:8000], language="text")
            if err:
                st.code(err[:4000], language="text")

        if st.button("Run Drift Check"):
            code, out, err = run_command([
                sys.executable,
                "-m",
                "monitoring.model_monitor",
                "--reference",
                str(training_data_path),
                "--recent",
                str(recent_data_path),
                "--output",
                str(monitor_output_path),
            ], cwd=project_root)
            st.write(f"Exit code: {code} (2 means drift detected)")
            if out:
                st.code(out[:8000], language="json")
            if err:
                st.code(err[:4000], language="text")

    with c2:
        if st.button("Retrain If Drift"):
            code, out, err = run_command([
                sys.executable,
                "models/retrain_if_drift.py",
                "--reference",
                str(training_data_path),
                "--recent",
                str(recent_data_path),
                "--monitor-output",
                str(monitor_output_path),
            ], cwd=project_root)
            st.write(f"Exit code: {code}")
            if out:
                st.code(out[:8000], language="text")
            if err:
                st.code(err[:4000], language="text")

        if st.button("Force Retrain"):
            code, out, err = run_command([
                sys.executable,
                "models/retrain_if_drift.py",
                "--reference",
                str(training_data_path),
                "--recent",
                str(recent_data_path),
                "--monitor-output",
                str(monitor_output_path),
                "--force",
            ], cwd=project_root)
            st.write(f"Exit code: {code}")
            if out:
                st.code(out[:8000], language="text")
            if err:
                st.code(err[:4000], language="text")

    if auto_run:
        st.info(f"Continuous mode active. Next cycle in {int(interval_seconds)} seconds.")
        code, out, err = run_command([
            sys.executable,
            "models/retrain_if_drift.py",
            "--reference",
            str(training_data_path),
            "--recent",
            str(recent_data_path),
            "--monitor-output",
            str(monitor_output_path),
        ], cwd=project_root)
        st.write(f"Last auto-run exit code: {code}")
        if out:
            st.code(out[:4000], language="text")
        if err:
            st.code(err[:2000], language="text")
        time.sleep(int(interval_seconds))
        st.rerun()

    st.markdown("#### Automation Mode")
    st.caption("Terminal/scheduler command for continuous checks")
    st.code(
        f'{sys.executable} models/retrain_if_drift.py --reference "{training_data_path}" --recent "{recent_data_path}" --monitor-output "{monitor_output_path}" --loop --interval-seconds 3600',
        language="bash",
    )

    st.stop()

left_col, right_col = st.columns([0.62, 3.38], gap="small")

with left_col:
    st.markdown("### Controls")
    file = st.file_uploader("Upload CSV", type=["csv"])
    uploaded_bytes = file.getvalue() if file else None
    selected_scenarios = []
    if uploaded_bytes:
        try:
            preview_df = pd.read_csv(io.BytesIO(uploaded_bytes))
            if "Scenario" in preview_df.columns:
                scenario_options = sorted(preview_df["Scenario"].astype(str).dropna().unique().tolist())
                selected_scenarios = st.multiselect("Scenario Filter", scenario_options, default=scenario_options)
        except Exception:
            pass
    sims = st.number_input("Simulations", min_value=1000, max_value=200000, value=12000, step=1000)
    confidence = st.slider("Confidence", min_value=0.90, max_value=0.999, value=0.99, step=0.005)
    rho = st.slider("Rho", min_value=0.01, max_value=0.95, value=0.20, step=0.01)
    analyze_clicked = st.button("Analyze Portfolio")
    drift_check_clicked = st.button("Check Drift (Portfolio vs Training)")
    retrain_clicked = st.button("Start Retrain + Evaluate Challenger")
    st.caption("Single-screen compact mode")

logging.info("Dashboard controls rendered")

project_root = Path(__file__).resolve().parent.parent
training_data_path = project_root / "data" / "sample_data_v2.csv"
current_portfolio_path = project_root / "temp.csv"
monitor_output_path = project_root / "monitoring" / "latest_drift_report.json"
bundle_active_path = project_root / "models" / "saved" / "pd_bundle.pkl"
model_active_path = project_root / "models" / "saved" / "pd_model.pkl"
bundle_champion_path = project_root / "models" / "saved" / "pd_bundle_champion.pkl"
model_champion_path = project_root / "models" / "saved" / "pd_model_champion.pkl"
ab_report_path = project_root / "models" / "saved" / "ab_test_report.json"

if "pending_ab_report" not in st.session_state:
    st.session_state.pending_ab_report = None

if drift_check_clicked:
    if not current_portfolio_path.exists():
        st.warning("No current portfolio file found yet. Upload and analyze first.")
    else:
        code, out, err = run_command(
            [
                sys.executable,
                "-m",
                "monitoring.model_monitor",
                "--reference",
                str(training_data_path),
                "--recent",
                str(current_portfolio_path),
                "--output",
                str(monitor_output_path),
            ],
            cwd=project_root,
        )
        if monitor_output_path.exists():
            report = json.loads(monitor_output_path.read_text(encoding="utf-8"))
            report["checked_at"] = datetime.now().isoformat(timespec="seconds")
            monitor_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            overall_severity, drift_table = drift_ui_table(report)
            if report.get("is_drift"):
                st.warning(
                    "Drift detected for portfolio input. "
                    f"Drifted features: {', '.join(report.get('drifted_features', []))}"
                )
            else:
                st.success("No drift detected.")

            d1, d2, d3 = st.columns(3)
            d1.metric("Overall Drift Severity", overall_severity)
            d2.metric("Flagged Features", f"{int(drift_table['is_drift'].sum())}")
            d3.metric("Total Features Checked", f"{len(drift_table)}")

            st.markdown("#### Drift Feature Severity")
            st.dataframe(drift_table, use_container_width=True)
            with st.expander("Drift Report", expanded=False):
                st.json(report)
        else:
            st.error("Drift report was not generated.")
        if out:
            st.code(out[:3000], language="json")
        if err:
            st.code(err[:2000], language="text")
        st.caption(f"Monitor exit code: {code} (2 means drift detected)")

if retrain_clicked:
    if not bundle_active_path.exists() or not model_active_path.exists():
        st.error("Active model artifacts not found. Train once before retraining.")
    else:
        bundle_champion_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_active_path, bundle_champion_path)
        shutil.copy2(model_active_path, model_champion_path)
        st.info("Champion backup created. Starting retraining...")
        train_cmd = [
            sys.executable,
            "models/train.py",
            "--training-data",
            str(training_data_path),
            "--rolling-window-rows",
            "5000",
            "--snapshot-baseline",
            "--snapshot-dir",
            str(project_root / "data" / "baselines"),
            "--challenger-diversity",
        ]
        if current_portfolio_path.exists():
            train_cmd.extend(["--recent-data", str(current_portfolio_path)])
        code, out, err = run_command(train_cmd, cwd=project_root)
        if code == 0:
            eligible, reason, labeled_rows = recent_ab_eligibility(
                current_portfolio_path,
                monitor_output_path,
                MIN_RECENT_LABELED_ROWS,
            )
            if eligible:
                eval_path = current_portfolio_path
                st.info(
                    f"A/B evaluation dataset: recent drift-window portfolio (labeled rows: {labeled_rows})."
                )
            else:
                eval_path = None
                st.warning(
                    "A/B evaluation blocked: recent-window validation requirements not met. "
                    + reason
                )
            if eval_path is not None and eval_path.exists():
                report = build_ab_report(bundle_champion_path, bundle_active_path, eval_path)
                st.session_state.pending_ab_report = report
                ab_report_path.parent.mkdir(parents=True, exist_ok=True)
                ab_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                if report["decision"] == "ab_test_not_possible":
                    st.error(
                        "Retraining finished, but automatic A/B test needs labeled data (loan_status). "
                        "No promotion recommendation was produced."
                    )
                else:
                    st.success(
                        "Retraining finished and challenger evaluation completed. "
                        f"Recommended winner: {report['recommended_winner']}."
                    )
                    render_ab_metrics(report)
            else:
                st.warning(
                    "Retraining finished. A/B decision was not generated because recent labeled drift-window data is insufficient."
                )
        else:
            st.error(f"Retraining failed with exit code {code}.")
        if out:
            st.code(out[:6000], language="text")
        if err:
            st.code(err[:3000], language="text")

pending_ab_report = st.session_state.pending_ab_report
status_snapshot = portfolio_status_snapshot(ab_report_path, monitor_output_path, pending_ab_report)

with right_col:
    st.markdown("#### Model Lifecycle Status")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Active Model", status_snapshot["active_model"])
    s2.metric("Drift / Promotion State", status_snapshot["pending_state"])
    s3.metric("Last Promotion Winner", status_snapshot["last_winner"])
    s4.metric("Last Lifecycle Update", status_snapshot["timestamp"])

if pending_ab_report:
    st.markdown("#### Pending Promotion Decision")
    if pending_ab_report["decision"] == "ab_test_not_possible":
        st.error(
            "A/B correctness test could not run because the evaluation data does not include loan_status labels."
        )
    else:
        recommended_winner = pending_ab_report["recommended_winner"]
        decision = pending_ab_report.get("decision")
        if decision == "tie_keep_champion":
            st.info("A/B result is a tie within tolerance. Recommended action: keep champion.")
        elif recommended_winner == "challenger":
            st.success("Recommended winner: Challenger. Confirm promotion to keep the retrained model active.")
        else:
            st.warning("Recommended winner: Champion. Confirm promotion to restore the previous model.")
        render_ab_metrics(pending_ab_report)

        if st.button("Confirm Promote Winner"):
            if recommended_winner == "champion":
                shutil.copy2(bundle_champion_path, bundle_active_path)
                shutil.copy2(model_champion_path, model_active_path)

            pending_ab_report["promotion_confirmed"] = True
            pending_ab_report["promoted"] = recommended_winner
            pending_ab_report["promotion_confirmed_at"] = datetime.now().isoformat(timespec="seconds")
            ab_report_path.write_text(json.dumps(pending_ab_report, indent=2), encoding="utf-8")
            st.session_state.pending_ab_report = None
            st.success(f"Promotion confirmed. Active model: {recommended_winner}.")

    with st.expander("A/B Report", expanded=True):
        st.json(pending_ab_report)

if file and analyze_clicked:
    df = pd.read_csv(io.BytesIO(uploaded_bytes)) if uploaded_bytes else pd.DataFrame()

    if "Scenario" in df.columns:
        if selected_scenarios:
            df = df[df["Scenario"].astype(str).isin(selected_scenarios)].copy()
        if df.empty:
            with right_col:
                st.warning("No rows match the selected scenario filter.")
            st.stop()

    df.to_csv("temp.csv", index=False)
    logging.info("Uploaded data filtered and saved as temp.csv")

    logging.info(f"Uploaded data preview: {df.head(3).to_dict()}")

    res = requests.post(
        "http://localhost:8000/portfolio",
        params={
            "file_path": "temp.csv",
            "sims": int(sims),
            "rho": float(rho),
            "confidence": float(confidence),
        },
        timeout=60,
    )
    logging.info("Portfolio API called with temp.csv")

    try:
        data = res.json()
        logging.info(f"API response: {data}")
    except Exception as e:
        st.error(f"API error: {e} | Response text: {res.text}")
        logging.error(f"API error: {e}, response: {res.text}")
        st.stop()

    # Normalize aliases for plotting so all elements can render together.
    plot_df = df.copy()
    if "Rating" in plot_df.columns and "rating" not in plot_df.columns:
        plot_df["rating"] = plot_df["Rating"]
    if "Loan" in plot_df.columns and "loan_amount" not in plot_df.columns:
        plot_df["loan_amount"] = plot_df["Loan"]
    if "Collateral" in plot_df.columns and "collateral_value" not in plot_df.columns:
        plot_df["collateral_value"] = plot_df["Collateral"]
    # Normalize risk metric aliases from common spreadsheet variants.
    if "LDG" in plot_df.columns and "LGD" not in plot_df.columns:
        plot_df["LGD"] = plot_df["LDG"]
    if "lgd" in plot_df.columns and "LGD" not in plot_df.columns:
        plot_df["LGD"] = plot_df["lgd"]
    if "pd" in plot_df.columns and "PD" not in plot_df.columns:
        plot_df["PD"] = plot_df["pd"]
    if "ead" in plot_df.columns and "EAD" not in plot_df.columns:
        plot_df["EAD"] = plot_df["ead"]

    with right_col:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Exposure", f"{data.get('Total Exposure', 0):,.2f}")
        m2.metric("Expected Loss", f"{data.get('Expected Loss', 0):,.2f}")
        m3.metric("VaR", f"{data.get('VaR', 0):,.2f}")
        m4.metric("Expected Shortfall", f"{data.get('ES', 0):,.2f}")
        logging.info("Portfolio risk metrics displayed")

        chart_col_1, chart_col_2, chart_col_3 = st.columns(3)

        with chart_col_1:
            st.markdown("**Exposure by Rating**")
            if "rating" in plot_df.columns:
                loan_col = "loan_amount" if "loan_amount" in plot_df.columns else None
                if loan_col:
                    exposure_by_rating = plot_df.groupby("rating")[loan_col].sum().sort_values(ascending=False)
                    fig, ax = plt.subplots(figsize=(2.55, 1.35), facecolor="#2d1555")
                    ax.set_facecolor("#1a0a3f")
                    ax.bar(range(len(exposure_by_rating)), exposure_by_rating.values, color="#cc99ff", alpha=0.9, edgecolor="#ff9eaa", linewidth=0.8)
                    ax.set_xticks(range(len(exposure_by_rating)))
                    ax.set_xticklabels(exposure_by_rating.index, fontsize=6, color="#e6d9ff", rotation=45, ha="right")
                    ax.set_ylabel("Exposure", fontsize=7, color="#f0e6ff")
                    ax.tick_params(labelsize=6, colors="#e6d9ff")
                    ax.spines["bottom"].set_color("#6a3f90")
                    ax.spines["left"].set_color("#6a3f90")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    fig.tight_layout(pad=0.25)
                    st.pyplot(fig, clear_figure=True, use_container_width=True)
                else:
                    st.info("No loan amount column found for rating exposure chart.")
            else:
                st.info("No rating column found in uploaded data.")

        with chart_col_2:
            st.markdown("**Loan Amount Distribution**")
            loan_col = "loan_amount" if "loan_amount" in plot_df.columns else None
            if loan_col:
                fig, ax = plt.subplots(figsize=(2.55, 1.35), facecolor="#2d1555")
                ax.set_facecolor("#1a0a3f")
                ax.hist(pd.to_numeric(plot_df[loan_col], errors="coerce").dropna(), bins=12, color="#e6b3ff", alpha=0.9, edgecolor="#ff9eaa", linewidth=0.8)
                ax.set_xlabel("Loan", fontsize=7, color="#f0e6ff")
                ax.set_ylabel("Count", fontsize=7, color="#f0e6ff")
                ax.tick_params(labelsize=6, colors="#e6d9ff")
                ax.spines["bottom"].set_color("#6a3f90")
                ax.spines["left"].set_color("#6a3f90")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout(pad=0.25)
                st.pyplot(fig, clear_figure=True, use_container_width=True)
            else:
                st.info("No loan amount column found.")

        with chart_col_3:
            st.markdown("**DTI Distribution**")
            if "DTI" in plot_df.columns:
                fig, ax = plt.subplots(figsize=(2.55, 1.35), facecolor="#2d1555")
                ax.set_facecolor("#1a0a3f")
                ax.hist(pd.to_numeric(plot_df["DTI"], errors="coerce").dropna(), bins=12, color="#d9a3ff", alpha=0.9, edgecolor="#ff9eaa", linewidth=0.8)
                ax.set_xlabel("DTI", fontsize=7, color="#f0e6ff")
                ax.set_ylabel("Count", fontsize=7, color="#f0e6ff")
                ax.tick_params(labelsize=6, colors="#e6d9ff")
                ax.spines["bottom"].set_color("#6a3f90")
                ax.spines["left"].set_color("#6a3f90")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout(pad=0.25)
                st.pyplot(fig, clear_figure=True, use_container_width=True)
            else:
                st.info("No DTI column found.")

        dist_col_1, dist_col_2, dist_col_3 = st.columns(3)
        for target_col, holder, color in zip(["PD", "LGD", "EAD"], [dist_col_1, dist_col_2, dist_col_3], ["#e6b3ff", "#d9a3ff", "#cc99ff"]):
            with holder:
                st.markdown(f"**Distribution of {target_col}**")
                if target_col in plot_df.columns:
                    fig, ax = plt.subplots(figsize=(2.55, 1.35), facecolor="#2d1555")
                    ax.set_facecolor("#1a0a3f")
                    ax.hist(
                        pd.to_numeric(plot_df[target_col], errors="coerce").dropna(),
                        bins=12,
                        color=color,
                        alpha=0.9,
                        edgecolor="#ff9eaa",
                        linewidth=0.8,
                    )
                    ax.set_xlabel(target_col, fontsize=7, color="#f0e6ff")
                    ax.set_ylabel("Count", fontsize=7, color="#f0e6ff")
                    ax.tick_params(labelsize=6, colors="#e6d9ff")
                    ax.spines["bottom"].set_color("#6a3f90")
                    ax.spines["left"].set_color("#6a3f90")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    fig.tight_layout(pad=0.25)
                    st.pyplot(fig, clear_figure=True, use_container_width=True)
                else:
                    st.info(f"No {target_col} column found in uploaded file.")

        with st.expander("Full Portfolio Table", expanded=False):
            st.dataframe(df, use_container_width=True, height=170)
elif file and not analyze_clicked:
    with right_col:
        st.info("Click Analyze Portfolio to load metrics and charts.")
else:
    with right_col:
        st.info("Upload a CSV from the left panel to render metrics and charts.")
