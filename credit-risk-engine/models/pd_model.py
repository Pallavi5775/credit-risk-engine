import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

def calculate_ead(df):
    logging.info(f"Calculating EAD for DataFrame with columns: {df.columns.tolist()}")
    # Try all common column names for loan amount
    loan_cols = ["loan_amnt", "Loan", "loan_amount", "Loan Amount"]
    loan_col = next((col for col in loan_cols if col in df.columns), None)
    logging.info(f"Selected loan_col: {loan_col}")
    if loan_col is None:
        logging.warning("Missing loan column, returning EAD=0 for all rows.")
        result = pd.Series([0] * len(df), index=df.index)
        logging.info(f"EAD values: {result.tolist()}")
        return result
    result = df[loan_col]
    logging.info(f"EAD values: {result.tolist()}")
    return result
