from services.ecl_service import calculate_ecl, stress_adjustment


def test_calculate_ecl():
    assert calculate_ecl(0.1, 0.5, 100000) == 5000.0


def test_stress_adjustment():
    pd, lgd = stress_adjustment(0.2, 0.4)
    assert round(pd, 2) == 0.30
    assert round(lgd, 2) == 0.48
