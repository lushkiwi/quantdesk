"""Normal CDF/inverse, Sharpe, PSR, expected max Sharpe and deflated Sharpe."""
from __future__ import annotations

import math

import numpy as np
import pytest

from quantdesk.backtest.stats import (EULER_GAMMA, deflated_sharpe, expected_max_sharpe, moments, norm_cdf,
                                      norm_ppf, psr, sharpe)


def _ppf_bisect(p: float) -> float:
    """Independent inverse CDF by bisection on math.erf, for cross-checking."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_norm_cdf_known_values():
    assert norm_cdf(0) == 0.5
    assert norm_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-15)
    assert norm_cdf(-1) == pytest.approx(0.15865525393145707, abs=1e-15)
    assert norm_cdf(-10) == pytest.approx(7.619853024160527e-24, rel=1e-12)


@pytest.mark.parametrize("p,x", [(0.5, 0.0), (0.975, 1.959963984540054), (0.9, 1.2815515655446004),
                                 (0.99, 2.3263478740408408), (0.025, -1.959963984540054),
                                 (1e-10, -6.361340902404056), (1e-6, -4.753424308822899)])
def test_norm_ppf_known_values(p, x):
    assert norm_ppf(p) == pytest.approx(x, abs=1e-12)
    if p >= 1e-6:                                             # 1 - p loses digits in float far out in the tail
        assert norm_ppf(1 - p) == pytest.approx(-x, abs=1e-10)


def test_norm_ppf_round_trip_and_edges():
    for p in np.r_[np.linspace(1e-6, 1 - 1e-6, 501), 0.02425, 0.97575, 1e-300]:
        x = norm_ppf(float(p))
        assert norm_cdf(x) == pytest.approx(p, rel=1e-12, abs=1e-300)
        if 1e-9 < p < 1 - 1e-9:
            assert x == pytest.approx(_ppf_bisect(float(p)), abs=1e-9)
    assert norm_ppf(0) == -math.inf and norm_ppf(1) == math.inf
    with pytest.raises(ValueError):
        norm_ppf(1.5)


def test_sharpe_basic():
    r = [0.01, 0.02, -0.01, 0.03, 0.0]
    daily = 0.01 / math.sqrt(2.5e-4)
    assert sharpe(r, annualize=False) == pytest.approx(daily)
    assert sharpe(r) == pytest.approx(daily * math.sqrt(252))
    assert sharpe([0.0] * 10) == 0.0
    assert sharpe([0.01] * 10) == 0.0          # zero variance -> 0, not inf/NaN
    assert sharpe([0.01]) == 0.0


def test_psr_hand_example():
    # r = [1, 2, -1, 3, 0]% -> mean 1%, deviations (0, 1, -2, 2, -1)%:
    # sample var = 10e-4 / 4 = 2.5e-4, SR = 0.01 / 0.0158114 = 0.6324555
    # m2 = 2e-4, m3 = 0 -> skew 0; m4 = 34e-8 / 5 = 6.8e-8 -> kurtosis 6.8e-8 / 4e-8 = 1.7
    # PSR(0) = Phi(SR * sqrt(4) / sqrt(1 - 0 + (1.7 - 1) / 4 * SR^2)) = Phi(1.2649111 / sqrt(1.07)) = Phi(1.2228357)
    r = [0.01, 0.02, -0.01, 0.03, 0.0]
    skew, kurt = moments(r)
    assert skew == pytest.approx(0, abs=1e-12) and kurt == pytest.approx(1.7)
    sr = 0.6324555320336759
    z = sr * 2 / math.sqrt(1.07)
    assert z == pytest.approx(1.2228357, abs=1e-7)
    assert psr(r) == pytest.approx(0.5 * (1 + math.erf(z / math.sqrt(2))), abs=1e-14)
    assert psr(r) == pytest.approx(0.8893041, abs=1e-7)
    # vs a benchmark of 0.2 per period
    z2 = (sr - 0.2) * 2 / math.sqrt(1.07)
    assert psr(r, sr_benchmark=0.2) == pytest.approx(norm_cdf(z2))


def test_psr_uses_skew():
    # Same mean and variance, opposite skew: negative skew must lower PSR.
    base = np.array([0.03, -0.01, -0.01, -0.01, 0.0, 0.005])
    pos_skew, neg_skew = base, -base[::-1] + 2 * base.mean()
    assert np.mean(pos_skew) == pytest.approx(np.mean(neg_skew))
    assert np.std(pos_skew) == pytest.approx(np.std(neg_skew))
    assert moments(pos_skew)[0] > 0 > moments(neg_skew)[0]
    assert psr(pos_skew) > psr(neg_skew)


def test_psr_degenerate():
    assert psr([0.0] * 30) == 0.0
    assert psr([0.01]) == 0.0
    assert psr([]) == 0.0


def test_expected_max_sharpe_hand_value():
    # n = 10, sr_std = 0.5: Phi^-1(0.9) = 1.2815516; 1 - 1/(10 e) = 0.9632121 -> Phi^-1 = 1.7892418
    # E[max] = 0.5 * (0.4227843 * 1.2815516 + 0.5772157 * 1.7892418) = 0.5 * (0.5418199 + 1.0327785) = 0.7872992
    q2 = _ppf_bisect(1 - 1 / (10 * math.e))
    assert q2 == pytest.approx(1.7892418, abs=1e-7)
    expected = 0.5 * ((1 - EULER_GAMMA) * 1.2815515655446004 + EULER_GAMMA * q2)
    assert expected_max_sharpe(10, 0.5) == pytest.approx(expected, abs=1e-9)
    assert expected_max_sharpe(10, 0.5) == pytest.approx(0.7872992, abs=1e-7)
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(100, 0.0) == 0.0


def test_expected_max_sharpe_vs_monte_carlo():
    rng = np.random.default_rng(0)
    for n in (20, 100, 1000):
        mc = rng.standard_normal((4000, n)).max(axis=1).mean()
        assert expected_max_sharpe(n, 1.0) == pytest.approx(mc, rel=0.04)


def test_deflated_sharpe_properties():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0008, 0.01, 1500)
    assert deflated_sharpe(r, 1, 0.03) == pytest.approx(psr(r, 0.0))
    vals = [deflated_sharpe(r, n, 0.03) for n in (1, 2, 5, 10, 27, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert deflated_sharpe(r, 27, 0.01) > deflated_sharpe(r, 27, 0.03)   # more dispersion -> more deflation
    assert deflated_sharpe(r, 27, 0.03) == pytest.approx(psr(r, expected_max_sharpe(27, 0.03)))
    assert 0 <= vals[-1] <= vals[0] <= 1
