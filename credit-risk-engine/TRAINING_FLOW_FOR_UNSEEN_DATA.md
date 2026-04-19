# Training Flow for Unseen Data (Simple + Updated)

## Goal
Build a credit risk model that still gives stable and useful predictions when new production data looks different from past training data.

Simple idea:
- Training should prepare the model for change.
- Runtime clipping is only a backup safety check.

---

## What We Have Already Implemented

## 1. Better dataset (implemented)
- Replaced tiny sample with a larger realistic dataset.
- Current training file: `data/sample_data.csv`
- Size: 5000 rows.
- Includes realistic ranges for income, DTI, score, loan amount, delinquency, recoveries, and statuses.
- Includes mild missing values to simulate real data quality issues.

Why this matters:
- Small toy data makes metrics unstable and causes overconfident predictions.

---

## 2. Robust training pipeline (implemented)
In `models/train.py`, training now uses a full sklearn pipeline.

Implemented preprocessing:
- Numeric imputation (median):
  - If a numeric value is missing, we fill it with the middle value (median) of that column.
  - Example: if income is missing, use the column median income.
- Quantile clipping (p1 to p99):
  - We cap very extreme values to a safe range.
  - `p1` means 1st percentile and `p99` means 99th percentile.
  - If value < p1, set to p1. If value > p99, set to p99.
  - Example: if income p99 is 300000 and row has 900000, we use 300000.
  - Important: this is for model stability, not to ignore risk.
  - We still keep strong risk signals using explicit outlier-risk flags, so default information is not lost.
  - Implemented flags include:
    - `high_dti_low_score`
    - `large_loan_vs_income`
    - `dti_above_95pct`
    - `income_above_95pct`
    - `score_below_5pct`
    - `loan_to_income_above_95pct`
- Optional log transform for heavy-tail columns:
  - For columns like income/loan with a few very large values, we apply log transform.
  - This compresses huge gaps and makes learning more stable.
  - Important: log transform keeps order of risk (bigger value still bigger), it only reduces extreme scale so one column does not dominate everything.
  - We use both: stable transformed values + risk flags for extremes.
- Robust scaling:
  - We scale numeric features using median and spread (IQR), not mean/std.
  - This is less sensitive to outliers.
- Categorical imputation + one-hot with unknown handling:
  - Missing category becomes `Unknown`.
  - Categories are converted to model-friendly indicator columns (one-hot).
  - New unseen category at inference is safely ignored (no crash).

Why this matters:
- Same transform logic is saved with the model and reused at inference.
- Reduces training/inference mismatch.

---

## 3. OOD holdout logic (implemented)
Training now tries to create an OOD set using risk rules:
- income > 150000
- DTI > 0.60
- score < 580 and loan_amount > 300000

If no rows match and dataset is small, it uses percentile-based fallback so OOD checking is still possible.

Why this matters:
- We test model behavior on unusual but realistic profiles.

---

## 4. Time-aware split + small-data fallback (implemented)
- If date column exists, split by time order (old -> recent -> newest).
- If no date column, use stratified random split.
- For very small datasets, model selection switches to cross-validation metrics.

Why this matters:
- Prevents unstable model selection when holdout slices are tiny.

---

## 5. Candidate model comparison (implemented)
Trainer compares:
- Logistic Regression (balanced)
- HistGradientBoosting

Model is selected by robust ranking (primary: lower Brier, then ROC-AUC).

Why this matters:
- Chooses model based on probability quality, not just one score.

---

## 6. Probability calibration (implemented)
- Uses sigmoid calibration when class counts allow it.
- Skips calibration safely when data is too small for reliable CV.

Why this matters:
- PD values are better calibrated for risk use cases.

---

## 7. Rich model bundle metadata (implemented)
Saved artifact includes:
- model (pipeline included)
- features
- feature bounds (fallback guardrail)
- candidate metrics (val/test/ood/cv)
- split counts
- preprocessing metadata
- selection strategy

Files created:
- `models/saved/pd_model.pkl`
- `models/saved/pd_bundle.pkl`

---

## 8. API compatibility with new training artifact (implemented)
In `api/main.py`:
- Reads features from bundle metadata.
- Builds feature frame safely (missing columns become NaN, handled by pipeline).
- Uses `use_preprocessing_pipeline` flag from metadata.
- Uses old clipping path only when needed for non-pipeline models.

Why this matters:
- New trainer and API now work together cleanly.

---

## 9. Drift monitoring tools (implemented)
Added monitoring utilities:
- `monitoring/drift.py`
  - KS-test drift flag
  - PSI score
  - multi-feature drift summary
- `monitoring/model_monitor.py`
  - runnable drift report job
  - exits with code `2` when drift is detected

Why this matters:
- Monitoring can be automated in scheduler/orchestrator.

---

## 10. Retrain trigger workflow script (implemented)
Added:
- `models/retrain_if_drift.py`

What it does:
1. Runs drift monitor on reference vs recent data
2. If drift detected (or `--force`), starts retraining with merged reference + recent data and rolling window
3. Before retraining, automatically snapshots baseline training CSV and lineage metadata
4. Prints retrain status and paths

Baseline snapshot artifacts:
- `data/baselines/baseline_YYYYMMDD_HHMMSS.csv`
- `data/baselines/baseline_YYYYMMDD_HHMMSS.meta.json`

Metadata includes:
- baseline source path
- snapshot CSV path
- recent data path used for retraining
- rolling window row setting
- snapshot timestamp

Why this matters:
- Basic automate-detect-retrain loop is ready with reproducible baseline lineage.

---

## 11. Portfolio drift warning + retrain + A/B promotion (implemented)
In `dashboard/app.py` (Portfolio view), we added an operator workflow:
- `Check Drift (Portfolio vs Training)` button:
  - Runs monitor using training reference vs current uploaded portfolio (`temp.csv`).
  - Shows warning in UI when drift is detected.
  - Displays drifted features and full JSON report.
- `Start Retrain + Evaluate Challenger` button:
  - Creates champion backup:
    - `models/saved/pd_bundle_champion.pkl`
    - `models/saved/pd_model_champion.pkl`
  - Runs retraining (`python models/train.py`) to produce challenger.
  - Immediately runs A/B evaluation automatically after retraining.
- `Confirm Promote Winner` button:
  - Appears only after automatic A/B evaluation finishes successfully.
  - Compares champion vs challenger on labeled evaluation data (`loan_status` required).
  - Uses probability quality metric (Brier score) to recommend winner.
  - Final promotion only happens after operator confirmation.
  - If challenger wins: operator confirms and keeps current active model.
  - If champion wins: operator confirms and champion backup is restored to active model files.
  - Saves decision report to:
    - `models/saved/ab_test_report.json`
- Always-visible Portfolio status banner:
  - shows current active model
  - shows whether promotion is pending
  - shows last A/B winner
  - shows last update timestamp

Important note:
- A/B correctness comparison needs labeled data (`loan_status`).
- If labels are missing, UI shows an error and no promotion confirmation is possible.

Why this matters:
- Operators can react to drift directly from dashboard.
- Challenger evaluation is automatic after retraining.
- Final promotion is still human-controlled.

---

## How To Run (Simple)

## A) Train robust model
```bash
python models/train.py
```

## B) Run drift check
```bash
python -m monitoring.model_monitor --reference data/sample_data.csv --recent temp.csv
```

## C) Retrain only when drift is detected
```bash
python models/retrain_if_drift.py --reference data/sample_data.csv --recent temp.csv
```

## D) Force retrain (manual override)
```bash
python models/retrain_if_drift.py --reference data/sample_data.csv --recent temp.csv --force
```

## E) Automatic mode (runs continuously)
```bash
python models/retrain_if_drift.py --reference data/sample_data.csv --recent temp.csv --loop --interval-seconds 3600
```

What this does in simple language:
- checks drift every 3600 seconds (1 hour)
- retrains only when drift is detected
- can run in background via scheduler/service

## F) Training view in Streamlit
```bash
streamlit run dashboard/app.py
```

Then in the app sidebar:
- switch `View` to `Training Ops`
- run training, drift check, retrain-if-drift, and force retrain from buttons
- copy the automation command shown in UI for scheduled runs

---

## What Is Still Not Fully Implemented (Next Step)

These are discussed and partially prepared, but not fully productionized yet:
- true live monitoring dashboard and alert routing
- champion-challenger deployment automation
- approval workflow integration (Jira/ServiceNow/CodePipeline gate)
- one-click rollback orchestration
- OOD safe fallback policy service in runtime scoring path

---

## Plain-Language Summary
We moved from a basic toy trainer to a robust training + monitoring foundation:
- better data
- better preprocessing
- OOD evaluation
- calibration
- metadata-driven inference
- drift detection
- retrain trigger

This is now a strong base for production hardening.
