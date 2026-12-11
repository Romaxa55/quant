import math

import pytest

from qlab import fdnc as F


def test_chi2_sf_matches_tables():
    for x, dof in ((3.841, 1), (5.991, 2), (7.815, 3), (9.488, 4)):
        assert F.chi2_sf(x, dof) == pytest.approx(0.05, abs=2e-4)
    assert F.chi2_sf(0.0, 3) == 1.0


def test_t_distribution_matches_scipy():
    from scipy import stats

    for nu in (1, 3, 7.5, 31, 200, 1500):
        for t in (-2.0, 0.0, 0.7, 3.0, 9.0, 30.0):
            assert F.t_sf(t, nu) == pytest.approx(stats.t.sf(t, nu), rel=1e-9)
        for p in (0.25, 0.025, 1e-7):
            assert F.t_quantile(p, nu) == pytest.approx(stats.t.isf(p, nu), rel=1e-9)
    # a jackknife error from 32 instances: t = 5 is only 4.2 normal sigma
    assert F.t_sigma(5.0, 31) == pytest.approx(stats.norm.isf(stats.t.sf(5.0, 31)), rel=1e-9)
    assert F.t_sigma(5.0, 31) < 4.3
    assert F.t_sigma(-5.0, 31) == -F.t_sigma(5.0, 31)
    # above T_DOF_MAX the tail of T_DOF_MAX: never lighter than the normal one
    assert F.t_sigma(5.0, math.inf) == F.t_sigma(5.0, F.T_DOF_MAX) == pytest.approx(4.984, abs=1e-3)
    assert F.satterthwaite([(1.0, 10), (1.0, 10)]) == pytest.approx(20) and F.satterthwaite([(0.0, 3)]) == math.inf
    assert math.isnan(F.t_sigma(math.nan, 10))  # not +inf, which would read as an EXCESS
