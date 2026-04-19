def approve_or_reject(pd: float, score_cutoff: float = 0.2) -> str:
    return "APPROVE" if pd <= score_cutoff else "REJECT"


def suggest_pricing(base_rate: float, ecl_ratio: float, capital_charge_ratio: float, target_spread: float = 0.02) -> float:
    """Simple RAROC-inspired pricing signal."""
    return base_rate + ecl_ratio + capital_charge_ratio + target_spread
