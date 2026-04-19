# Credit Risk Engine: Project Flow Summary

## 1. Data Preparation
- Realistic, industry-style loan data is stored in `data/sample_data.csv`.
- Data includes features such as loan amount, interest rate, customer demographics, credit bureau scores, loan status, collateral, and rating.

## 2. Feature Engineering
- `features/feature_engineering.py` creates features like Debt-to-Income (DTI), age buckets, employment status encoding, credit score buckets, and business rule flags (e.g., high DTI + low score).
- Segmentation by risk rating and other business logic is supported.

## 3. Model Training
- `models/train.py` reads the data, applies feature engineering, and creates a binary target (`default`).
- Supports both logistic regression (industry standard, Excel-aligned) and XGBoost for probability of default (PD) modeling.
- Uses features such as Income, DTI, Score, and others as available.
- Saves the trained model to `models/saved/pd_model.pkl`.

## 4. Risk Calculations
- `models/lgd_model.py` and `models/pd_model.py` provide Loss Given Default (LGD) and Exposure at Default (EAD) calculations.
- `risk/var_model.py` simulates portfolio risk (VaR, ES) using model outputs and supports per-loan correlation for systematic risk, matching advanced industry/Excel approaches.

## 5. API Service
- `api/main.py` loads the trained model and exposes endpoints using FastAPI:
  - `/score`: Scores a single loan and logs the prediction.
  - `/portfolio`: Scores a portfolio (CSV), calculates risk metrics (VaR, ES), and returns summary stats, using per-loan correlation if available.

## 6. Monitoring
- `monitoring/drift.py` detects data drift between training and new data.
- `monitoring/logging.py` logs predictions with timestamps.

## 7. Dashboard
- `dashboard/app.py` is a Streamlit app for uploading CSVs, calling the API, and visualizing results:
  - Portfolio preview and metrics (Total Exposure, Expected Loss, VaR, ES)
  - Exposure by rating (if available)
  - Distributions of PD, LGD, EAD (if present)

## 8. Deployment
- `requirements.txt` lists all dependencies.
- `Dockerfile` enables containerized deployment of the API.

---

**Typical Usage:**
1. Train the model: `python models/train.py`
2. Start the API: `uvicorn api.main:app --reload`
3. Launch the dashboard: `streamlit run dashboard/app.py`
4. Use the dashboard to upload portfolios and view risk metrics, segmentation, and distributions in real time.
