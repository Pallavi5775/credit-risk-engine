def calculate_ecl(pd: float, lgd: float, ead: float) -> float:
    """IFRS 9 style base expected credit loss (non-discounted)."""
    return max(pd, 0.0) * max(lgd, 0.0) * max(ead, 0.0)


def stress_adjustment(pd: float, lgd: float, pd_multiplier: float = 1.5, lgd_multiplier: float = 1.2) -> tuple[float, float]:
    stressed_pd = max(0.0, min(pd * pd_multiplier, 1.0))
    stressed_lgd = max(0.0, min(lgd * lgd_multiplier, 1.0))
    return stressed_pd, stressed_lgd
