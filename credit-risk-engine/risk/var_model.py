
import numpy as np
from scipy.stats import norm
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

def simulate_credit_var(df, rho=0.2, sims=1000, correlation_col=None, confidence=0.99):
    logging.info(
        f"Simulating credit VaR/ES: n={len(df)}, rho={rho}, sims={sims}, "
        f"correlation_col={correlation_col}, confidence={confidence}"
    )
    """
    Simulate portfolio VaR/ES using systematic risk and per-loan correlation if available.
    If correlation_col is provided, use it for each loan; otherwise use scalar rho.
    """
    losses = []
    n = len(df)
    # Use per-loan correlation if available
    if correlation_col and correlation_col in df.columns:
        correlations = df[correlation_col].values
        logging.info("Using per-loan correlation column")
    else:
        correlations = np.full(n, rho)
        logging.info("Using scalar rho for all loans")

    # Clip inputs to stable numeric ranges for Gaussian copula math.
    pd_array = np.clip(df["PD"].astype(float).values, 1e-6, 1 - 1e-6)
    lgd_array = np.clip(df["LGD"].astype(float).values, 0.0, 1.0)
    ead_array = np.clip(df["EAD"].astype(float).values, 0.0, None)
    correlations = np.clip(correlations.astype(float), 1e-6, 0.999999)
    logging.info(f"Arrays for simulation prepared: PD, LGD, EAD")

    for i in range(sims):
        Z = np.random.normal()
        # For each loan, use its own correlation
        PD_cond = norm.cdf(
            (norm.ppf(pd_array) - np.sqrt(correlations)*Z) / np.sqrt(1-correlations)
        )
        defaults = np.random.rand(n) < PD_cond
        if i < 5:
            print(f"Simulation {i} defaults: {defaults}")
            logging.info(f"Simulation {i} defaults: {defaults}")
        loss = np.sum(defaults * lgd_array * ead_array)
        losses.append(loss)
        if i % 100 == 0:
            logging.info(f"Simulation {i}: loss={loss}")

    losses = np.asarray(losses, dtype=float)
    confidence = float(np.clip(confidence, 0.5, 0.9999))
    var_percentile = confidence * 100.0
    VaR = float(np.percentile(losses, var_percentile))
    # ES is mean loss in the tail at/above VaR. Using >= avoids empty tail edge cases.
    tail_losses = losses[losses >= VaR]
    ES = float(np.mean(tail_losses)) if tail_losses.size > 0 else VaR
    logging.info(f"Simulation complete. VaR={VaR}, ES={ES}")
    return VaR, ES, losses
