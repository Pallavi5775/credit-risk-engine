
import pandas as pd
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def generate_features(df):
    logging.info(f"Starting feature engineering for DataFrame with columns: {df.columns.tolist()}")
    # Debt-to-Income Ratio (if not already present)
    if "DTI" not in df.columns or df["DTI"].isnull().any():
        if "total_debt" in df.columns and "annual_income" in df.columns:
            df["DTI"] = df["total_debt"] / df["annual_income"]
            logging.info("DTI calculated from total_debt and annual_income")
        elif "DTI" not in df.columns:
            df["DTI"] = 0
            logging.info("DTI set to 0 (missing columns)")

    # Score (from Score or credit_bureau_score)
    if "Score" in df.columns:
        df["score"] = df["Score"]
        logging.info("score set from Score column")
    elif "credit_bureau_score" in df.columns:
        df["score"] = df["credit_bureau_score"]
        logging.info("score set from credit_bureau_score column")
    else:
        df["score"] = 0
        logging.info("score set to 0 (missing columns)")

    # Income (from Income or annual_income)
    if "Income" in df.columns:
        df["income"] = df["Income"]
        logging.info("income set from Income column")
    elif "annual_income" in df.columns:
        df["income"] = df["annual_income"]
        logging.info("income set from annual_income column")
    else:
        df["income"] = 0
        logging.info("income set to 0 (missing columns)")

    # Loan (from Loan or loan_amount)
    if "Loan" in df.columns:
        df["loan"] = df["Loan"]
        logging.info("loan set from Loan column")
    elif "loan_amount" in df.columns:
        df["loan"] = df["loan_amount"]
        logging.info("loan set from loan_amount column")
    else:
        df["loan"] = 0
        logging.info("loan set to 0 (missing columns)")

    # Collateral (if present)
    if "Collateral" in df.columns:
        df["collateral"] = df["Collateral"]
        logging.info("collateral set from Collateral column")
    elif "collateral_value" in df.columns:
        df["collateral"] = df["collateral_value"]
        logging.info("collateral set from collateral_value column")
    else:
        df["collateral"] = 0
        logging.info("collateral set to 0 (missing columns)")

    # Rating (if present)
    if "Rating" in df.columns:
        df["rating"] = df["Rating"]
        logging.info("rating set from Rating column")
    else:
        df["rating"] = "Unknown"
        logging.info("rating set to Unknown (missing column)")

    # Business rule flags (from Theory sheet)
    dti_num = pd.to_numeric(df["DTI"], errors="coerce")
    score_num = pd.to_numeric(df["score"], errors="coerce")
    income_num = pd.to_numeric(df["income"], errors="coerce")
    loan_num = pd.to_numeric(df["loan"], errors="coerce")

    df["high_dti_low_score"] = ((dti_num > 0.4) & (score_num < 650)).astype(int)
    df["large_loan_vs_income"] = (loan_num > 0.5 * income_num).astype(int)

    # Additional outlier-risk flags to preserve extreme risk signals
    # even when clipping/log transforms are used for stability.
    df["dti_above_95pct"] = (dti_num >= dti_num.quantile(0.95)).fillna(False).astype(int)
    df["income_above_95pct"] = (income_num >= income_num.quantile(0.95)).fillna(False).astype(int)
    df["score_below_5pct"] = (score_num <= score_num.quantile(0.05)).fillna(False).astype(int)
    loan_to_income = loan_num / income_num.replace({0: pd.NA})
    loan_to_income_num = pd.to_numeric(loan_to_income, errors="coerce")
    df["loan_to_income_above_95pct"] = (
        loan_to_income_num >= loan_to_income_num.quantile(0.95)
    ).fillna(False).astype(int)
    logging.info("Business rule flags calculated")

    # Age buckets (if customer_age present)
    if "customer_age" in df.columns:
        df["age_bucket"] = pd.cut(df["customer_age"], bins=[18, 30, 45, 60, 100], labels=["18-30", "31-45", "46-60", "60+"])
        logging.info("Age buckets created")

    # Employment status encoding
    if "employment_status" in df.columns:
        df["is_employed"] = df["employment_status"].apply(lambda x: 1 if str(x).strip().lower() == "employed" else 0)
        logging.info("Employment status encoded")
    logging.info(f"Feature engineering complete. Columns now: {df.columns.tolist()}")
    return df
