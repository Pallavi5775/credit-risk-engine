def detect_drift(reference_mean: float, current_mean: float, threshold: float = 0.15) -> dict:
    """Simple placeholder drift detector using mean shift ratio."""
    if reference_mean == 0:
        shift_ratio = 0.0 if current_mean == 0 else 1.0
    else:
        shift_ratio = abs(current_mean - reference_mean) / abs(reference_mean)

    return {
        "shift_ratio": round(shift_ratio, 4),
        "drift_detected": shift_ratio >= threshold,
        "threshold": threshold,
    }
