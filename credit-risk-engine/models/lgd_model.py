import pandas as pd
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

def calculate_lgd(df):
    logging.info(f"Calculating LGD for DataFrame with columns: {df.columns.tolist()}")
    recovery_cols = ["recoveries", "Recoveries"]
    loan_cols = ["loan_amnt", "Loan", "loan_amount", "Loan Amount"]
    rec_col = next((col for col in recovery_cols if col in df.columns), None)
    loan_col = next((col for col in loan_cols if col in df.columns), None)
    logging.info(f"Selected recovery_col: {rec_col}, loan_col: {loan_col}")
    if rec_col is None or loan_col is None:
        default_lgd = 0.45
        logging.warning(f"Missing recovery or loan column, returning LGD={default_lgd} for all rows.")
        result = pd.Series([default_lgd] * len(df), index=df.index)
        logging.info(f"LGD values: {result.tolist()}")
        return result
    result = 1 - (df[rec_col] / df[loan_col])
    logging.info(f"LGD values: {result.tolist()}")
    return result
