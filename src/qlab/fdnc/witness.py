"""The witness of one variant: the ZX covariance, the decay fit over k, and the result container."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qlab.fdnc.schemas import Setting
from qlab.fdnc.stats import Fit, Stats, _stats, _wls, chi2_sf

# ---------------------------------------------------------------- analysis


def _zx(s: Setting, bits: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
    if s.variant == "spam":
        a_col, t_col = 0, (1 if target == "M" else 2)
    else:
        a_col, t_col = s.n_mid, s.n_mid + 1
    z = (1 - 2 * bits[:, a_col].astype(np.int8)) * (1 - 2 * s.sa)
    x = (1 - 2 * bits[:, t_col].astype(np.int8)) * (1 - 2 * s.sb)
    return z.astype(np.float64), x.astype(np.float64)


def _bell_parity(s: Setting, bits: np.ndarray) -> np.ndarray:
    """Product of the two final outcomes as +-1, after the software frame of the mediated gate."""
    n = s.n_mid
    a, t = bits[:, n].astype(np.int8), bits[:, n + 1].astype(np.int8)
    if s.mediated and s.basis[0] in "XY":
        a = a ^ np.bitwise_xor.reduce(bits[:, :n].astype(np.int8), axis=1)  # Z_A^m flips X_A and Y_A
    # X_B^c (c = M's value at the start of a round) is the identity in round 1: M starts in |0>.
    return (1 - 2 * (a ^ t)).astype(np.float64)


def _decayed(g: Stats) -> bool:
    return not math.isfinite(g.lam)


def _lam_fit(groups: dict[int, Stats], what: str = "all preparations") -> Fit:
    ks = sorted(k for k in groups if k >= 1)
    ys, ses = [], []
    for k in ks:
        g = groups[k]
        if _decayed(g):
            raise ValueError(f"{what}, k={k}: <z x> = {g.zx:.3f}, the signal decayed; use fewer rounds")
        lam = min(g.lam, 0.999)
        ys.append(-math.log1p(-lam))
        ses.append(g.lam_se / (1 - lam))
    return _wls(ks, ys, ses)


def _per_round(f: Fit) -> tuple[float, float]:
    return -math.expm1(-f.slope), math.exp(-f.slope) * f.slope_se


@dataclass
class Variant:
    name: str
    target: str
    groups: dict[int, Stats]  # k -> pooled over the preparations; 0 = spam diagnostic
    fit: Fit
    lam: float
    lam_se: float
    per_prep: dict[str, tuple[float, float]]
    homog_chi2: float
    homog_p: float
    lag: float
    lag_se: float
    fid: dict[str, float]
    p_detect: float  # per round, probability that an error flips Z_A or X_t (<= total gate error)
    p_detect_se: float
    q_both: float  # per round, probability that it flips both
    q_both_se: float
    dropped: list[str]  # preparation/k cells left out of the homogeneity test because their signal decayed


def _variant(name: str, target: str, parts: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
             spam: list[tuple[np.ndarray, np.ndarray]], window: int) -> Variant:
    ks = sorted({k for k, _, _ in parts})
    groups = {k: _stats([v for (kk, _, _), v in parts.items() if kk == k], window) for k in ks}
    groups[0] = _stats(spam, window)
    fit = _lam_fit(groups, f"{name}, all preparations")
    lam, lam_se = _per_round(fit)

    per_prep, dropped = {}, []
    for sa, sb in sorted({(sa, sb) for _, sa, sb in parts}):
        key = f"{'01'[sa]}{'+-'[sb]}"
        cells = {k: _stats([parts[(k, sa, sb)]], window) for k in ks}
        live = {k: g for k, g in cells.items() if not _decayed(g)}
        dropped += [f"{key} k={k} (<z x> = {g.zx:.3f})" for k, g in cells.items() if _decayed(g)]
        if len(live) >= 2:
            per_prep[key] = _per_round(_lam_fit(live, key))
        else:
            dropped.append(f"{key}: fewer than two k left, preparation not tested")
    if len(per_prep) < 2:
        raise ValueError(f"{name}: fewer than two preparations keep a signal; use fewer rounds")
    w = {key: 1 / max(se, 1e-9) ** 2 for key, (_, se) in per_prep.items()}
    mean = sum(w[key] * v for key, (v, _) in per_prep.items()) / sum(w.values())
    homog = sum(w[key] * (v - mean) ** 2 for key, (v, _) in per_prep.items())

    lag_num = sum(groups[k].lag / groups[k].lag_se ** 2 for k in ks if groups[k].lag_se > 0)
    lag_w = sum(1 / groups[k].lag_se ** 2 for k in ks if groups[k].lag_se > 0)
    lag, lag_se = (lag_num / lag_w, math.sqrt(1 / lag_w)) if lag_w else (0.0, 0.0)

    fid, fid_se = {}, {}
    for key in ("z", "x", "zx"):
        means = [max(getattr(groups[k], key), 1e-6) for k in ks]
        f = _wls(ks, [math.log(v) for v in means], [groups[k].mean_se(v) / v for k, v in zip(ks, means, strict=True)])
        fid[key], fid_se[key] = math.exp(f.slope), math.exp(f.slope) * f.slope_se
    fa, ft, fat = fid["z"], fid["x"], fid["zx"]
    return Variant(
        name, target, groups, fit, lam, lam_se, per_prep, homog, chi2_sf(homog, len(per_prep) - 1), lag, lag_se,
        fid, p_detect=1 - (1 + fa + ft + fat) / 4, p_detect_se=sum(fid_se.values()) / 4,
        q_both=(1 - fa - ft + fat) / 4, q_both_se=sum(fid_se.values()) / 4, dropped=dropped,
    )


@dataclass
class Result:
    lines: list[str]
    metrics: dict
