"""Sharpe, probabilistic Sharpe and deflated Sharpe (Bailey & López de Prado 2014).

All formulas use the per-period (daily) Sharpe ratio, mean / std with ddof=1, rf = 0. Skew and kurtosis are the
moment estimators m3 / m2**1.5 and m4 / m2**2 (kurtosis is NOT excess: a normal distribution has 3).
No scipy: the normal CDF comes from math.erfc and its inverse from Acklam's rational approximation refined with
one Halley step (accurate to ~1e-15).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252
EULER_GAMMA = 0.5772156649015329

_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
      1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
      6.680131188771972e01, -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
      -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
_P_LOW = 0.02425


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF. Returns -inf / inf at 0 / 1; raises outside [0, 1]."""
    if not 0.0 <= p <= 1.0 or math.isnan(p):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    elif p <= 1.0 - _P_LOW:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log1p(-p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    # One Halley refinement step against the exact CDF.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(0.5 * x * x)
    return x - u / (1.0 + 0.5 * x * u)


def _clean(returns: Iterable[float] | pd.Series | np.ndarray) -> np.ndarray:
    a = np.asarray(returns, dtype=float)
    return a[np.isfinite(a)]


def sharpe(returns, annualize: bool = True) -> float:
    """Sharpe ratio of periodic returns (rf = 0). Annualized by sqrt(252) unless annualize=False.

    Zero variance or fewer than two observations gives 0.0, never NaN.
    """
    a = _clean(returns)
    if a.size < 2:
        return 0.0
    sd = a.std(ddof=1)
    if not np.isfinite(sd) or sd <= 1e-14:
        return 0.0
    sr = float(a.mean() / sd)
    return sr * math.sqrt(PERIODS_PER_YEAR) if annualize else sr


def moments(returns) -> tuple[float, float]:
    """(skew, kurtosis) with kurtosis non-excess (normal == 3). Degenerate input gives (0, 3)."""
    a = _clean(returns)
    if a.size < 2:
        return 0.0, 3.0
    d = a - a.mean()
    m2 = float(np.mean(d * d))
    if m2 <= 1e-28:
        return 0.0, 3.0
    m3 = float(np.mean(d ** 3))
    m4 = float(np.mean(d ** 4))
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def psr(returns, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio: P(true per-period Sharpe > sr_benchmark).

    PSR = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - skew * SR + (kurt - 1) / 4 * SR^2)), SR per period.
    Degenerate input (T < 2 or zero variance) gives 0.0: no evidence of skill.
    """
    a = _clean(returns)
    t = a.size
    if t < 2 or a.std(ddof=1) <= 1e-14:
        return 0.0
    sr = sharpe(a, annualize=False)
    skew, kurt = moments(a)
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    den = max(den, 1e-12)
    z = (sr - sr_benchmark) * math.sqrt(t - 1) / math.sqrt(den)
    return norm_cdf(z)


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum of n_trials Sharpe ratios drawn with zero mean and std sr_std (same units as sr_std).

    E[max] ~= sr_std * ((1 - g) * Phi^-1(1 - 1/n) + g * Phi^-1(1 - 1/(n e))), g = Euler-Mascheroni.
    n_trials <= 1 or sr_std <= 0 gives 0.0 (no selection, no deflation).
    """
    if n_trials <= 1 or not sr_std > 0:
        return 0.0
    n = float(n_trials)
    return sr_std * ((1.0 - EULER_GAMMA) * norm_ppf(1.0 - 1.0 / n)
                     + EULER_GAMMA * norm_ppf(1.0 - 1.0 / (n * math.e)))


def deflated_sharpe(returns, n_trials: int, sr_std: float) -> float:
    """Deflated Sharpe ratio: PSR against the expected best-of-n_trials Sharpe. sr_std is per-period (daily)."""
    return psr(returns, sr_benchmark=expected_max_sharpe(n_trials, sr_std))
