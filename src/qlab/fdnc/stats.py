"""Statistics: chi-square, Student t, weighted fits, windowed covariance."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Z95 = 1.959964  # two-sided 95%
Z95_ONE = 1.644854  # one-sided 95%
P_FLAG = 0.01  # goodness-of-fit / homogeneity p-value below which the result is flagged


# ---------------------------------------------------------------- statistics helpers

def chi2_sf(x: float, dof: int) -> float:
    """P(chi^2_dof >= x) for integer dof (closed forms; no scipy)."""
    if dof < 1:
        return float("nan")
    if x <= 0:
        return 1.0
    h = x / 2
    if dof % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, dof // 2):
            term *= h / i
            total += term
        return math.exp(-h) * total
    total, term = 0.0, math.sqrt(x) * math.exp(-h) * math.sqrt(2 / math.pi)
    for i in range(1, (dof + 1) // 2):
        total += term
        term *= x / (2 * i + 1)
    return math.erfc(math.sqrt(h)) + total


def _ibeta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b): x^a (1-x)^b / (a B(a, b)) * 2F1(a+b, 1; a+1; x), a series of positive
    terms (no cancellation in small tails), on the side of the symmetry I_x(a, b) = 1 - I_{1-x}(b, a) where it
    converges fastest."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _ibeta(1.0 - x, b, a)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)) / a
    total, term, j = 1.0, 1.0, 0
    while term > 1e-17 * total and j < 100000:
        term *= x * (a + b + j) / (a + 1 + j)
        total += term
        j += 1
    return front * total


T_DOF_MAX = 2000.0


def t_sf(t: float, nu: float) -> float:
    """P(T_nu >= t), Student's t with nu > 0 degrees of freedom (nu need not be an integer). Above T_DOF_MAX (inf
    included) the tail of T_DOF_MAX is used: a little heavier than the true one, and the series stays short."""
    nu = min(nu, T_DOF_MAX)
    tail = 0.5 * _ibeta(nu / (nu + t * t), nu / 2, 0.5)
    return tail if t >= 0 else 1.0 - tail


def t_sigma(t: float, nu: float) -> float:
    """A t statistic with nu degrees of freedom, as the normal sigma with the same one-sided tail: a jackknife error
    from a few dozen instances has heavier tails than a normal one, so its 5 sigma is not the normal 5 sigma."""
    from statistics import NormalDist

    if math.isnan(t) or math.isnan(nu):
        return math.nan
    p = t_sf(abs(t), nu)
    return math.copysign(-NormalDist().inv_cdf(p) if p > 0 else math.inf, t)


def t_quantile(p: float, nu: float) -> float:
    """t with P(T_nu >= t) = p, 0 < p <= 1/2 (bisection)."""
    lo, hi = 0.0, 1.0
    while t_sf(hi, nu) > p:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf(mid, nu) > p else (lo, mid)
    return hi


def satterthwaite(parts: Iterable[tuple[float, float]]) -> float:
    """Effective degrees of freedom of a sum of independent variance estimates: parts = (variance, its dof).
    No variance at all (a noiseless simulation): inf."""
    parts = list(parts)
    den = sum(v * v / d for v, d in parts)
    return sum(v for v, _ in parts) ** 2 / den if den > 0 else math.inf


@dataclass
class Fit:
    slope: float
    slope_se: float
    chi2: float
    dof: int

    @property
    def p(self) -> float:
        return chi2_sf(self.chi2, self.dof) if self.dof > 0 else float("nan")


def _wls(ks: Sequence[float], ys: Sequence[float], ses: Sequence[float]) -> Fit:
    """Weighted straight-line fit y = a + slope * k."""
    k, y = np.asarray(ks, float), np.asarray(ys, float)
    w = 1.0 / np.square(np.maximum(np.asarray(ses, float), 1e-9))
    kb, yb = (w * k).sum() / w.sum(), (w * y).sum() / w.sum()
    sxx = float((w * (k - kb) ** 2).sum())
    if sxx <= 0:
        raise ValueError("need at least two different round counts k >= 1 for the slope")
    slope = float((w * (k - kb) * (y - yb)).sum() / sxx)
    chi2 = float((w * (y - yb - slope * (k - kb)) ** 2).sum())
    return Fit(slope, math.sqrt(1.0 / sxx), chi2, len(k) - 2)


@dataclass
class Stats:
    """Sign-corrected outcomes z (Z_A) and x (X_target); ideal value 1."""

    n: int
    z: float
    x: float
    zx: float
    cov: float  # covariance of z and x inside time windows (slow drift does not enter)
    cov_se: float
    lag: float  # covariance of z with the NEXT shot's x: bursts / shot-to-shot noise, not D
    lag_se: float
    flip_a: float
    flip_t: float
    flip_both: float

    def mean_se(self, v: float) -> float:
        return math.sqrt(max(1.0 - v * v, 1e-12) / self.n)

    @property
    def lam(self) -> float:
        return self.cov / self.zx if self.zx > 0.05 else float("nan")

    @property
    def lam_se(self) -> float:
        return self.cov_se / self.zx if self.zx > 0.05 else float("nan")


def _windowed_cov(pairs: Iterable[tuple[np.ndarray, np.ndarray]], window: int) -> tuple[float, float]:
    num = var = 0.0
    weight = 0
    for z, x in pairs:
        n_win = max(1, len(z) // window)
        for zw, xw in zip(np.array_split(z, n_win), np.array_split(x, n_win), strict=True):
            n = len(zw)
            if n < 2:
                continue
            d = (zw - zw.mean()) * (xw - xw.mean())
            c = float(d.mean()) * n / (n - 1)
            num += n * c
            var += n * max(float(np.mean(d * d)) - c * c, 0.0)
            weight += n
    if weight == 0:
        raise ValueError("not enough shots per window for a covariance")
    return num / weight, math.sqrt(var) / weight


def _stats(parts: Sequence[tuple[np.ndarray, np.ndarray]], window: int) -> Stats:
    z, x = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    cov, cov_se = _windowed_cov(parts, window)
    lag, lag_se = _windowed_cov([(pz[:-1], px[1:]) for pz, px in parts], window)
    return Stats(
        n=len(z), z=float(z.mean()), x=float(x.mean()), zx=float((z * x).mean()), cov=cov, cov_se=cov_se,
        lag=lag, lag_se=lag_se, flip_a=float(np.mean(z < 0)), flip_t=float(np.mean(x < 0)),
        flip_both=float(np.mean((z < 0) & (x < 0))),
    )


def _wls_poly(ks: Sequence[int], ys: Sequence[float], ses: Sequence[float], powers: Sequence[int]):
    k = np.asarray(ks, float)
    x = np.column_stack([k ** p for p in powers])
    w = 1.0 / np.square(np.maximum(np.asarray(ses, float), 1e-9))
    cov = np.linalg.inv(x.T @ (x * w[:, None]))
    beta = cov @ x.T @ (w * np.asarray(ys, float))
    r = np.asarray(ys, float) - x @ beta
    return beta, np.sqrt(np.diag(cov)), float((w * r * r).sum()), len(k) - len(powers)
