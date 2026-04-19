# End-to-End Credit Risk Modeling and Decision Engine

A recruiter-ready mini banking risk platform that scores loan applications, estimates expected loss, applies stress scenarios, and returns decision + pricing signals through an API.

## 1) Project Goal

Build an end-to-end system that answers:

- Should we approve or reject a loan?
- What is the probability of default (PD)?
- If default occurs, what loss do we expect (LGD, EAD)?
- What is the expected credit loss (ECL) under base and stress scenarios?

Core formula:

`ECL = PD * LGD * EAD`

## 2) Functionality

### Implemented in this scaffold

- Loan risk API with health check and risk prediction endpoints
- PD/LGD/EAD services with strict model artifact loading
- ECL calculator with stress test multipliers
- Decision engine for approve/reject
- Basic pricing signal (RAROC-inspired spread composition)
- Initial drift-detection stub for monitoring pipeline
- Unit tests for key ECL logic
- Three training notebooks that save model artifacts into `models/`
- Streamlit dashboard for single-loan scoring and stress comparison charts

### Target end-state features

- Portfolio-level dashboard (distribution, concentration, stress deltas)
- Model performance and calibration tracking (ROC, KS, PSI)
- Scheduled retraining and champion/challenger deployment

## 3) Low-Level Design (LLD)

### 3.1 Service decomposition

- `api/main.py`
  - Input validation via Pydantic
  - Endpoint orchestration
  - Response shaping and rounding

- `services/model_loader.py`
  - Shared artifact loader for `models/*.joblib`
  - Raises an error when required artifacts are missing

- `services/pd_service.py`
  - `PDInput` data contract
  - `predict_pd()` returns borrower-level default probability
  - Uses required artifact `pd_model.joblib`

- `services/lgd_service.py`
  - `estimate_lgd()` predicts from required artifact `lgd_model.joblib`

- `services/ead_service.py`
  - `estimate_ead()` predicts from required artifact `ead_model.joblib`

- `services/ecl_service.py`
  - `calculate_ecl()` computes IFRS-9-style expected loss
  - `stress_adjustment()` computes stressed PD/LGD

- `services/decision_service.py`
  - `approve_or_reject()` applies policy threshold
  - `suggest_pricing()` returns risk-adjusted lending rate hint

- `monitoring/drift.py`
  - `detect_drift()` placeholder detector for feature shift checks

- `dashboard/streamlit_app.py`
  - Interactive loan input form
  - Calls `/predict-risk` endpoint
  - Visualizes base vs stress ECL and PD/LGD deltas

### 3.2 Request/response contract

`POST /predict-risk`

Input payload:

```json
{
  "income": 50000,
  "loan_amount": 200000,
  "credit_score": 650,
  "utilization": 0.65,
  "delinquency_count": 1,
  "current_balance": 180000,
  "undrawn_limit": 40000,
  "collateral_value": 120000,
  "ccf": 0.75,
  "recovery_cost_ratio": 0.1
}
```

Output payload:

```json
{
  "decision": "REJECT",
  "pd": 0.3521,
  "lgd": 0.5417,
  "ead": 210000.0,
  "ecl": 40083.52,
  "stressed_pd": 0.5281,
  "stressed_lgd": 0.65,
  "stressed_ecl": 72082.65,
  "suggested_rate": 0.3109
}
```

### 3.3 Data flow

1. API validates request fields and ranges.
2. PD model scores borrower risk.
3. EAD model estimates drawn + conversion exposure.
4. LGD model estimates severity from collateral/recovery.
5. ECL service computes base and stressed losses.
6. Decision service applies policy cutoff and pricing logic.
7. API returns final decision and metrics.

### 3.4 Design choices

- Keep risk math in isolated services for easy testing and model swaps.
- Use stateless API orchestration for scale-out deployment.
- Keep artifact loading (`.pkl`/`.joblib`) isolated in future model-loader module.
- Separate monitoring from scoring path to avoid inference latency inflation.

## 4) Repository Structure

```text
bank_defaulter_indicator/
|-- api/
|   `-- main.py
|-- services/
|   |-- __init__.py
|   |-- model_loader.py
|   |-- pd_service.py
|   |-- lgd_service.py
|   |-- ead_service.py
|   |-- ecl_service.py
|   `-- decision_service.py
|-- monitoring/
|   `-- drift.py
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
|-- notebooks/
|   |-- 01_pd_training.ipynb
|   |-- 02_lgd_training.ipynb
|   `-- 03_ead_training.ipynb
|-- dashboard/
|   |-- streamlit_app.py
|   `-- react-app/
|-- tests/
|   `-- test_ecl_service.py
|-- requirements.txt
`-- README.md
```

## 5) Local Run

### 5.1 Create environment and install dependencies

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

### 5.2 Start API

```bash
uvicorn api.main:app --reload
```

Open interactive docs at:

- `http://127.0.0.1:8000/docs`

### 5.3 Run tests

```bash
pytest -q
```

### 5.4 Train and export model artifacts

Run notebook cells in order:

- `notebooks/01_pd_training.ipynb`
- `notebooks/02_lgd_training.ipynb`
- `notebooks/03_ead_training.ipynb`

Each notebook exports a model file into `models/`.

### 5.5 Launch Streamlit dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

Then score a loan from the sidebar form and review base vs stress charts.

## 6) Next Implementation Milestones

1. Add feature preprocessing pipelines and persist with each model artifact.
2. Add IFRS 9 stage logic (12M ECL vs lifetime ECL).
3. Add Basel-style capital calculator and RWA outputs.
4. Extend Streamlit to portfolio upload and segmentation views.
5. Add model registry, drift monitor, and retraining workflow.



cd notebooks
jupyter nbconvert --to notebook --execute 01_pd_training.ipynb
jupyter nbconvert --to notebook --execute 02_lgd_training.ipynb
jupyter nbconvert --to notebook --execute 03_ead_training.ipynb
cd ..


Step 6 — Test Single Loan Scoring

Open http://localhost:8501 in your browser
Stay on the "Single Loan" tab
Fill the sidebar inputs (income, loan amount, credit score, etc.)
Click "Run Risk Scoring"
Verify you see: Decision, PD, LGD, EAD, ECL, stressed values, and charts
Step 7 — Test Batch CSV Upload

Switch to the "Upload CSV (Batch)" tab
Upload pd_training_data.csv or any CSV with the required columns
Verify rows are scored, charts appear, and you can download results
Step 8 — Test Model Retraining from UI

Switch to the "Train Models" tab
Select "PD (Probability of Default)" from the dropdown
Upload pd_training_data.csv
Verify the data preview shows (first 10 rows)
Click "Start Training"
Verify you see success message with metrics (ROC-AUC)
Repeat for LGD (upload lgd_training_data.csv) and EAD (upload ead_training_data.csv)