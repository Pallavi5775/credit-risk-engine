import numpy as np
import pandas as pd

from services.model_loader import load_model


_EAD_MODEL = None


def _get_ead_model():
    global _EAD_MODEL
    if _EAD_MODEL is None:
        _EAD_MODEL = load_model("ead_model.joblib")
    return _EAD_MODEL


def estimate_ead(current_balance: float, undrawn_limit: float, ccf: float = 0.75) -> float:
    """Estimate EAD from trained model artifact."""
    model = _get_ead_model()
    x = pd.DataFrame(
        [[current_balance, undrawn_limit, ccf]],
        columns=["current_balance", "undrawn_limit", "ccf"],
    )
    ead = float(model.predict(x)[0])
    return max(ead, 0.0)
