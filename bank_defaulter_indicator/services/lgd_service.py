import numpy as np
import pandas as pd

from services.model_loader import load_model


_LGD_MODEL = None


def _get_lgd_model():
    global _LGD_MODEL
    if _LGD_MODEL is None:
        _LGD_MODEL = load_model("lgd_model.joblib")
    return _LGD_MODEL


def estimate_lgd(collateral_value: float, exposure: float, recovery_cost_ratio: float = 0.1) -> float:
    """Estimate LGD from trained model artifact."""
    if exposure <= 0:
        return 0.0

    model = _get_lgd_model()
    x = pd.DataFrame(
        [[collateral_value, exposure, recovery_cost_ratio]],
        columns=["collateral_value", "exposure", "recovery_cost_ratio"],
    )
    lgd = float(model.predict(x)[0])
    return max(0.0, min(lgd, 1.0))
