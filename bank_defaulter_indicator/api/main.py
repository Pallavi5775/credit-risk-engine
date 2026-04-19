
# Optional: Run with `python main.py` for local dev
if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)



import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from pydantic import BaseModel, Field

from services.decision_service import approve_or_reject, suggest_pricing
from services.ead_service import estimate_ead
from services.ecl_service import calculate_ecl, stress_adjustment
from services.lgd_service import estimate_lgd
from services.pd_service import PDInput, predict_pd
from services.genai_service import generate_analysis, ask_followup
from services.training_service import train_ead, train_lgd, train_pd


app = FastAPI(title="Credit Risk Engine", version="0.1.0")


class RiskRequest(BaseModel):
    income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    credit_score: int = Field(ge=300, le=900)
    utilization: float = Field(ge=0, le=2)
    delinquency_count: int = Field(ge=0, le=25)
    current_balance: float = Field(ge=0)
    undrawn_limit: float = Field(ge=0)
    collateral_value: float = Field(ge=0)
    ccf: float = Field(default=0.75, ge=0, le=1)
    recovery_cost_ratio: float = Field(default=0.1, ge=0, le=0.9)


class RiskResponse(BaseModel):
    decision: str
    risk_grade: str
    risk_drivers:list[str]
    justification: list[str]
    pd: float
    lgd: float
    ead: float
    ecl: float
    ecl_ratio: float
    stressed_pd: float
    stressed_lgd: float
    stressed_ecl: float
    suggested_rate: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# Accepts uploaded CSV files for PD, LGD, and EAD training data
@app.post("/train-all")
async def train_all_models(
    pd_file: UploadFile = File(...),
    lgd_file: UploadFile = File(...),
    ead_file: UploadFile = File(...),
):
    """Retrain all models using uploaded training data CSVs."""
    import pandas as pd
    try:
        df_pd = pd.read_csv(pd_file.file)
        df_lgd = pd.read_csv(lgd_file.file)
        df_ead = pd.read_csv(ead_file.file)

        pd_result = train_pd(df_pd)
        lgd_result = train_lgd(df_lgd)
        ead_result = train_ead(df_ead)
        return {
            "status": "ok",
            "pd": pd_result,
            "lgd": lgd_result,
            "ead": ead_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")

@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(payload: RiskRequest) -> RiskResponse:
    try:
        pd, pd_contrib, pd_risk_drivers = predict_pd(
            PDInput(
                income=payload.income,
                loan_amount=payload.loan_amount,
                credit_score=payload.credit_score,
                utilization=payload.utilization,
                delinquency_count=payload.delinquency_count,
            )
        )
        ead = estimate_ead(payload.current_balance, payload.undrawn_limit, payload.ccf)
        lgd = estimate_lgd(payload.collateral_value, ead, payload.recovery_cost_ratio)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ecl = calculate_ecl(pd, lgd, ead)

    stressed_pd, stressed_lgd = stress_adjustment(pd, lgd)
    stressed_ecl = calculate_ecl(stressed_pd, stressed_lgd, ead)

    decision = approve_or_reject(pd)
    ecl_ratio = ecl / ead if ead > 0 else 0.0
    suggested_rate = suggest_pricing(base_rate=0.09, ecl_ratio=ecl_ratio, capital_charge_ratio=0.03)

    # Risk grading
    if pd <= 0.05:
        risk_grade = "Low Risk"
    elif pd <= 0.10:
        risk_grade = "Moderate Risk"
    elif pd <= 0.20:
        risk_grade = "Elevated Risk"
    elif pd <= 0.35:
        risk_grade = "High Risk"
    else:
        risk_grade = "Very High Risk"

    # Decision justification
    PD_CUTOFF = 0.20
    justification = []
    justification.append(f"PD = {pd:.2%} {'≤' if pd <= PD_CUTOFF else '>'} {PD_CUTOFF:.0%} threshold → {decision}")
    justification.append(f"Risk Grade: {risk_grade} (Basel/IFRS 9 aligned)")
    justification.append(f"ECL Ratio: {ecl_ratio:.2%} of exposure — {'acceptable' if ecl_ratio < 0.10 else 'elevated' if ecl_ratio < 0.25 else 'excessive'} loss burden")

    if pd <= 0.05:
        justification.append("PD < 5%: Strong creditworthiness, low default probability")
    elif pd <= 0.10:
        justification.append("PD 5–10%: Adequate credit profile, standard risk pricing applies")
    elif pd <= 0.20:
        justification.append("PD 10–20%: Elevated risk, approved with risk premium")
    else:
        justification.append(f"PD > 20%: ~1 in {int(1/pd)} similar borrowers default — exceeds bank risk appetite")

    collateral_coverage = payload.collateral_value / ead if ead > 0 else 0.0
    if collateral_coverage >= 0.8:
        justification.append(f"Collateral covers {collateral_coverage:.0%} of EAD — strong security")
    elif collateral_coverage >= 0.4:
        justification.append(f"Collateral covers {collateral_coverage:.0%} of EAD — partial security")
    else:
        justification.append(f"Collateral covers only {collateral_coverage:.0%} of EAD — under-collateralized")

    if stressed_pd > PD_CUTOFF and pd <= PD_CUTOFF:
        justification.append(f"⚠ Stressed PD ({stressed_pd:.2%}) exceeds threshold — vulnerable under recession")
    elif stressed_pd <= PD_CUTOFF:
        justification.append(f"Stressed PD ({stressed_pd:.2%}) remains below threshold — resilient under stress")

    resp = RiskResponse(
        decision=decision,
        risk_grade=risk_grade,
        risk_drivers=pd_risk_drivers,
        justification=justification,
        pd=round(pd, 4),
        lgd=round(lgd, 4),
        ead=round(ead, 2),
        ecl=round(ecl, 2),
        ecl_ratio=round(ecl_ratio, 4),
        stressed_pd=round(stressed_pd, 4),
        stressed_lgd=round(stressed_lgd, 4),
        stressed_ecl=round(stressed_ecl, 2),
        suggested_rate=round(suggested_rate, 4),
    )
    resp_dict = resp.dict()
    print(resp_dict)
    return resp_dict


# ── GenAI analyst endpoint ───────────────────────────────────────────────────

@app.post("/analyze")
def analyze_risk(scoring_result: dict):
    """Send scoring results to local Ollama LLM for a natural-language analyst memo."""
    analysis = generate_analysis(scoring_result)
    return {"analysis": analysis}


@app.post("/ask")
def ask_question(payload: dict):
    """Answer a follow-up question about the loan decision."""
    question = payload.get("question", "")
    scoring_result = payload.get("scoring_result", {})
    previous_analysis = payload.get("previous_analysis", "")
    chat_history = payload.get("chat_history", [])
    answer = ask_followup(question, scoring_result, previous_analysis, chat_history)
    return {"answer": answer}


# ── Training endpoints ──────────────────────────────────────────────────────

_TRAIN_DISPATCH = {
    "pd": train_pd,
    "lgd": train_lgd,
    "ead": train_ead,
}


@app.post("/train/{model_type}")
async def train_model(model_type: str, file: UploadFile = File(...)):
    if model_type not in _TRAIN_DISPATCH:
        raise HTTPException(status_code=400, detail=f"Unknown model type: {model_type}. Use pd, lgd, or ead.")

    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    try:
        metrics = _TRAIN_DISPATCH[model_type](df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"status": "ok", "metrics": metrics}
