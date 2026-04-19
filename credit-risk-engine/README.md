# Credit Risk Engine

A modular, production-ready credit risk modeling system with:
- ML-based Probability of Default (PD) model
- Real-time scoring API (FastAPI)
- Portfolio risk simulation (VaR, ES)
- Monitoring (drift detection, logging)
- Dashboard (Streamlit)
- Docker deployment

## Project Structure

See the directory tree for details.

## How to Run

1. Train the model:
   ```
   python models/train.py
   ```
2. Start the API:
   ```
   uvicorn api.main:app --reload
   ```
3. Run the dashboard:
   ```
   streamlit run dashboard/app.py
   ```

## Requirements
See requirements.txt

## Robust Training and Automation

1. Run robust training (time split, OOD holdout, preprocessing pipeline, calibration, candidate selection):
   ```
   python models/train.py
   ```
2. Run drift monitoring between reference and recent datasets:
   ```
   python -m monitoring.model_monitor --reference data/sample_data.csv --recent temp.csv
   ```
3. Automatically retrain when drift is detected:
   ```
   python models/retrain_if_drift.py --reference data/sample_data.csv --recent temp.csv
   ```
