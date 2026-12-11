"""Exploratory growth of y_k with k (not in the metrics)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from qlab.fdnc.schemas import Setting
from qlab.fdnc.stats import _stats, _wls, _wls_poly, chi2_sf
from qlab.fdnc.witness import Result, _decayed, _zx

SHAPE_MODELS = (("c + lam*k", ("c", "lam"), (0, 1)), ("c + beta*k^2", ("c", "beta"), (0, 2)),
                ("c + lam*k + beta*k^2", ("c", "lam", "beta"), (0, 1, 2)))


def growth_shape(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, window: int = 4096,
                 preps: Iterable[Sequence[int]] | None = None) -> Result:
    """Exploratory, not part of any verdict: how y_k = -log(1 - cov/<zx>) grows with k.

    k = 0 is the spam circuits (A and B prepared and read out, no round): the offset is still fitted, but this
    point pins it. Under independent stochastic Pauli noise y_k = 0 for these witnesses (one_sided_faults,
    location_term). A joint event in every round adds a straight line through 0. Error rates of A's and B's side
    that change together add no linear term: ~ k^2 when the changes are small and frequent, while rare strong
    bursts saturate and can look straight. Changes that outlast a shot also enter the covariance of z with the
    next shot's x, whose slope is printed next to y's.
    """
    if variant not in ("mediated", "mediated-barrier", "mid-only"):
        raise ValueError(f"{variant}: the growth check is for the witnesses whose target is B")
    if any(s.instance >= 0 for s in settings):
        raise ValueError("a twirl run: its analysis prints the growth with k of the mixture itself")
    keep = {(s.sa, s.sb) for s in settings if s.variant == variant}  # k=0 with the variant's own preparations
    if preps is not None:
        keep &= {(int(sa), int(sb)) for sa, sb in preps}
    by_k: dict[int, list] = {}
    for s, arr in zip(settings, bits, strict=True):
        if (s.sa, s.sb) not in keep:
            continue
        if s.variant == "spam":
            by_k.setdefault(0, []).append(_zx(s, arr, "B"))
        elif s.variant == variant:
            by_k.setdefault(s.rounds, []).append(_zx(s, arr, "B"))
    if 0 not in by_k or len(by_k) < 3:
        raise ValueError(f"{variant}: need the spam circuits and at least two k >= 1")
    lines = [f"Growth with k ({variant}; exploratory, not part of the verdict; k=0 = the spam circuits):"]
    ks, ys, ses, lag_k, lag, lag_se = [], [], [], [], [], []
    for k in sorted(by_k):
        g = _stats(by_k[k], window)
        if _decayed(g):
            lines.append(f"  k={k}: <z x> = {g.zx:.3f}, the signal decayed; left out")
            continue
        lam = min(g.lam, 0.999)
        ks.append(k)
        ys.append(-math.log1p(-lam))
        ses.append(g.lam_se / (1 - lam))
        lines.append(f"  k={k}: y = {ys[-1]:+.5f} +- {ses[-1]:.5f}")
        if k >= 1 and g.lag_se > 0:
            lag_k.append(k)
            lag.append(g.lag / g.zx)
            lag_se.append(g.lag_se / g.zx)
    metrics: dict = {"variant": variant, "window": window, "k": ks, "y": ys, "se": ses, "fits": {}}
    for name, params, powers in SHAPE_MODELS:
        if len(ks) <= len(powers):
            continue
        beta, err, chi2, dof = _wls_poly(ks, ys, ses, powers)
        p = chi2_sf(chi2, dof)
        metrics["fits"][name] = {"params": dict(zip(params, beta.tolist(), strict=True)),
                                 "se": dict(zip(params, err.tolist(), strict=True)), "chi2": chi2, "dof": dof, "p": p}
        shown = ", ".join(f"{n} = {v:+.5f} +- {e:.5f}" for n, v, e in zip(params, beta, err, strict=True))
        lines.append(f"  {name:21s}: {shown}; chi2 {chi2:.2f} / {dof}, p {p:.3f}")
    if not metrics["fits"]:
        lines.append(f"  only k = {ks} left: too few points for a fit")
    pos = [i for i, k in enumerate(ks) if k >= 1]
    if len(pos) >= 2 and len(lag_k) >= 2:
        fy = _wls([ks[i] for i in pos], [ys[i] for i in pos], [ses[i] for i in pos])
        fl = _wls(lag_k, lag, lag_se)
        metrics["slope_y"], metrics["slope_y_se"] = fy.slope, fy.slope_se
        metrics["slope_next_shot"], metrics["slope_next_shot_se"] = fl.slope, fl.slope_se
        lines.append(f"  next shot: slope of cov(z, next shot's x)/<zx> = {fl.slope:+.5f} +- {fl.slope_se:.5f}, "
                     f"of y = {fy.slope:+.5f} +- {fy.slope_se:.5f} (k >= 1); drift that outlasts a shot enters both")
    return Result(lines, metrics)
