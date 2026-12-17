"""The twirled witness: the mixture of instances, its fixed-slope fit, homogeneity and the verdict."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from qlab.fdnc.checks import _phase_bell_check
from qlab.fdnc.data import _prep_key
from qlab.fdnc.fmt import _down, _sigma, _up
from qlab.fdnc.probe import MOVE_MAX, pairs_of, probe_reading
from qlab.fdnc.schemas import COPIES_MIN, TWIRL_MIN, Setting
from qlab.fdnc.shape import SHAPE_MODELS
from qlab.fdnc.stats import (
    P_FLAG,
    Fit,
    _stats,
    _windowed_cov,
    _wls,
    _wls_poly,
    chi2_sf,
    satterthwaite,
    t_quantile,
    t_sigma,
)
from qlab.fdnc.witness import Result, _per_round, _zx


@dataclass
class Mixture:
    """One family of a twirl run (the twirled instances, or identical copies), each k pooled over the preparations."""

    name: str
    y: dict[int, float]  # -log(1 - cov/<zx>), cov of the mixture of the family's circuits
    se: dict[int, float]  # jackknife over instances
    zx: dict[int, float]
    between: dict[int, float]  # covariance of the circuits' means / <zx>: the twirl, or drift between circuits
    between_se: dict[int, float]
    instances: dict[int, int]  # per preparation
    shot_se: dict[int, float]  # y's error from shot noise alone: the fixed weights of the fit
    fit: Fit
    lam: float
    lam_se: float
    dof: float  # of lam_se: Satterthwaite over the jackknife errors of the k >= 1 points (instances - 1 each)


def _sums(z: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """One circuit: shots, sums of z, x and z*x, shots times the covariance inside windows (as analyze has it), and
    the square of shots times its shot-noise error."""
    cov, se = _windowed_cov([(z, x)], window)
    return np.array([len(z), z.sum(), x.sum(), (z * x).sum(), len(z) * cov, (len(z) * se) ** 2], float)


def _mixture_point(cells: Sequence[dict[int, np.ndarray]], drop: int | None = None) -> tuple[float, float, float, float]:
    """cells: per preparation, instance -> _sums. Inside a preparation the covariance of the mixture of its
    instances is the mean covariance inside them plus the covariance of their means; preparations are pooled by
    shots, as analyze pools them. Returns (covariance, <zx>, covariance of the means, shot-noise variance of the
    covariance inside the instances)."""
    n_all = cov = zx = between = shot = 0.0
    for inst in cells:
        r = np.array([v for t, v in inst.items() if t != drop])
        n = r[:, 0].sum()
        btw = float(np.sum(r[:, 0] * (r[:, 1] / r[:, 0] - r[:, 1].sum() / n) * (r[:, 2] / r[:, 0] - r[:, 2].sum() / n)))
        cov += r[:, 4].sum() + btw
        between += btw
        zx += r[:, 3].sum()
        shot += r[:, 5].sum()
        n_all += n
    return cov / n_all, zx / n_all, between / n_all, shot / n_all ** 2


def _y(cov: float, zx: float) -> float:
    return -math.log1p(-min(cov / zx, 0.999))


def _cell_zx(cell: dict[int, np.ndarray]) -> float:
    r = np.array(list(cell.values()))
    return float(r[:, 3].sum() / r[:, 0].sum())


def _mixture_curve(by: dict[tuple[int, int, int], dict[int, np.ndarray]], preps: Sequence[tuple[int, int]],
                   ks: Sequence[int], name: str, need: int) -> Mixture:
    """y_k of the mixture for each k, its error from leaving out one instance number at a time (in every
    preparation at once: instances are independent draws), and the per-round weight from the slope over k >= 1."""
    y, se, zx, btw, btw_se, sizes, shot_se = {}, {}, {}, {}, {}, {}, {}
    for k in ks:
        cells = [by.get((k, sa, sb), {}) for sa, sb in preps]
        ts = sorted(cells[0])
        if any(sorted(c) != ts for c in cells):
            raise ValueError(f"{name}, k={k}: the preparations have different instances")
        least = need if k else COPIES_MIN  # k = 0: the spam copies
        if len(ts) < least:
            raise ValueError(f"{name}, k={k}: {len(ts)} instances per preparation, the error needs {least}")
        cov, zx_k, b, shot = _mixture_point(cells)
        if zx_k <= 0.05:
            raise ValueError(f"{name}, k={k}: <z x> = {zx_k:.3f}, the signal decayed; use fewer rounds")
        loo = np.array([(_y(c, z), bb / z) for c, z, bb, _ in (_mixture_point(cells, drop=t) for t in ts)])
        jk = math.sqrt((len(ts) - 1) / len(ts)) * np.sqrt(((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
        y[k], zx[k], btw[k], se[k], btw_se[k] = _y(cov, zx_k), zx_k, b / zx_k, float(jk[0]), float(jk[1])
        shot_se[k] = math.sqrt(shot) / zx_k / (1 - min(cov / zx_k, 0.999))
        sizes[k] = len(ts)
    pos = [k for k in ks if k >= 1]
    fit = _fit_fixed(pos, y, se, shot_se)
    lam, lam_se = _per_round(fit)
    return Mixture(name, y, se, zx, btw, btw_se, sizes, shot_se, fit, lam, lam_se,
                   _slope_dof(pos, se, shot_se, sizes))


def _slope_coeffs(ks: Sequence[int], weight_se: dict[int, float]) -> dict[int, float]:
    """c_k of the weighted least-squares slope sum_k c_k y_k, weights 1/weight_se^2."""
    w = {k: 1 / max(weight_se[k], 1e-9) ** 2 for k in ks}
    kb = sum(w[k] * k for k in ks) / sum(w.values())
    sxx = sum(w[k] * (k - kb) ** 2 for k in ks)
    if sxx <= 0:
        raise ValueError("need at least two different round counts k >= 1 for the slope")
    return {k: w[k] * (k - kb) / sxx for k in ks}


def _fit_fixed(ks: Sequence[int], y: dict[int, float], se: dict[int, float], weight_se: dict[int, float]) -> Fit:
    """Straight line y = a + slope * k with fixed weights (from shot noise) and the variance of the slope from the
    points' own errors se (jackknife). Weights taken from the same jackknife errors would favour points whose error
    came out low by chance and make the slope's error too small. The chi^2 of the linearity test is that of the best
    line in the errors se: the fixed-weight line does not minimise it, and its chi^2 would flag curvature too often."""
    c = _slope_coeffs(ks, weight_se)
    slope = sum(c[k] * y[k] for k in ks)
    chi2 = _wls(ks, [y[k] for k in ks], [se[k] for k in ks]).chi2
    return Fit(slope, math.sqrt(sum((c[k] * se[k]) ** 2 for k in ks)), chi2, len(ks) - 2)


def _slope_dof(ks: Sequence[int], se: dict[int, float], weight_se: dict[int, float], sizes: dict[int, int]) -> float:
    """Degrees of freedom of that slope: Satterthwaite over the points, each variance from a jackknife over
    sizes[k] instances."""
    c = _slope_coeffs(ks, weight_se)
    return satterthwaite(((c[k] * se[k]) ** 2, sizes[k] - 1) for k in ks)


def _family(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, window: int):
    """(k, sa, sb) -> instance -> _sums, and k -> the circuits' (z, x) for the next-shot covariance."""
    by: dict[tuple[int, int, int], dict[int, np.ndarray]] = {}
    raw: dict[int, list] = {}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant:
            continue
        if s.instance < 0:
            raise ValueError(f"{s.name}: in a twirl run every spam, twirled and mediated-barrier circuit is numbered")
        z, x = _zx(s, arr, "B")
        cell = by.setdefault((s.rounds, s.sa, s.sb), {})
        if s.instance in cell:
            raise ValueError(f"{s.name} appears twice")
        cell[s.instance] = _sums(z, x, window)
        raw.setdefault(s.rounds, []).append((z, x))
    return by, raw


def _lag(raw: dict[int, list], window: int) -> tuple[float, float]:
    """Covariance of z with the next shot's x inside each circuit, inverse-variance mean over k (as in analyze)."""
    parts = [_windowed_cov([(z[:-1], x[1:]) for z, x in raw[k]], window) for k in sorted(raw)]
    w = sum(1 / se ** 2 for _, se in parts if se > 0)
    if not w:
        return 0.0, 0.0
    return sum(c / se ** 2 for c, se in parts if se > 0) / w, math.sqrt(1 / w)


def _lag_slope(raw: dict[int, list], window: int) -> tuple[float, float]:
    """Run 11: the slope over k of the next-shot covariance (z with the next shot's x, windowed, per k) divided by
    the mean over circuits of <z><x> (close to y's <zx>), weighted least squares over k. A next-shot covariance the
    same at every k goes into the fit's intercept, not into lam; only its change with k can move lam."""
    ks, ys, ws = [], [], []
    for k in sorted(raw):
        c, se = _windowed_cov([(z[:-1], x[1:]) for z, x in raw[k]], window)
        zx = float(np.mean([z.mean() * x.mean() for z, x in raw[k]]))
        if se > 0 and zx > 0:
            ks.append(float(k))
            ys.append(c / zx)
            ws.append((zx / se) ** 2)
    if len(ks) < 2:
        return math.nan, math.nan
    k_arr, y_arr, w_arr = np.array(ks), np.array(ys), np.array(ws)
    kb = float(np.sum(w_arr * k_arr) / w_arr.sum())
    sxx = float(np.sum(w_arr * (k_arr - kb) ** 2))
    return float(np.sum(w_arr * (k_arr - kb) * y_arr) / sxx), math.sqrt(1 / sxx)


def _homogeneity(by, preps, ks, name, need) -> tuple[dict[str, tuple[float, float]], list[str], float]:
    """Per-round weight of each preparation alone (its decayed k left out) and the chi^2 p-value of their spread."""
    per, dropped = {}, []
    for p in preps:
        key = _prep_key(*p)
        live = [k for k in ks if _cell_zx(by[(k, *p)]) > 0.05]
        dropped += [f"{key} k={k}" for k in ks if k not in live]
        if len(live) >= 2:
            one = _mixture_curve(by, [p], live, f"{name} {key}", need)
            per[key] = (one.lam, one.lam_se)
    if len(per) < 2:
        return per, dropped, float("nan")
    w = {key: 1 / max(se, 1e-9) ** 2 for key, (_, se) in per.items()}
    mean = sum(w[key] * v for key, (v, _) in per.items()) / sum(w.values())
    chi2 = sum(w[key] * (v - mean) ** 2 for key, (v, _) in per.items())
    return per, dropped, chi2_sf(chi2, len(per) - 1)


def _t_sig(value: float, se: float, dof: float) -> float:
    """value / se as a normal sigma with the same t tail. An error of exactly 0 (no noise at all) gives +-inf, or 0
    for a zero value; NaN in either gives NaN. Callers flag anything that is not finite."""
    if math.isnan(value) or math.isnan(se):
        return math.nan
    if se > 0:
        return t_sigma(value / se, dof)
    return math.copysign(math.inf, value) if value else 0.0


def _reading(cur: Mixture) -> tuple[float, float, str]:
    """(sigma, 95% one-sided upper bound, words) of a mixture's lam; sigma from the t tail with its dof."""
    sig = _t_sig(cur.lam, cur.lam_se, cur.dof)
    if not math.isfinite(sig):
        return sig, math.nan, f"no reading (sigma {_sigma(sig)}: lam or its error is not a number, or the error is 0)"
    hi = max(cur.lam, 0.0) + t_quantile(0.05, cur.dof) * cur.lam_se
    if sig >= 5:
        return sig, hi, f"EXCESS-sized ({_sigma(sig)} sigma)"
    if sig >= 3:
        return sig, hi, f"HINT-sized ({_sigma(sig)} sigma)"
    return sig, hi, f"not detected ({_sigma(sig, '+')} sigma), lam < {_up(hi, 4)} (95% one-sided)"


TWIRL_FAMILIES = (("twirled", "twirled", TWIRL_MIN), ("mediated-barrier", "untwirled copies", COPIES_MIN))
DRIFT_RELEVANT = 0.25  # drift between circuits blocks the verdict if it could move lam by this many of its errors


def _analyze_twirl(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                   window: int) -> Result:
    """A twirl run (plan_twirl); analyze calls it when the circuits are numbered. The verdict reads the twirled
    witness: the covariance of the mixture of its instances (each instance alone keeps its own coherent errors;
    their mixture is what the twirl turns into a Pauli channel), error from the spread between instances
    (jackknife), thresholds as in analyze. The untwirled copies give drift between circuits (the covariance of
    their means) and a secondary reading of the untwirled witness."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "twirled"})
    if len(preps) < 2:
        raise ValueError("a twirl run needs the twirled witness in at least two preparations")
    for v in ("spam", "mediated-barrier"):
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the twirled ones {preps}")
    extra = sorted({s.variant for s in settings} - {"spam", "twirled", "mediated-barrier", "bellp-mediated", "probe"})
    if extra:
        raise ValueError(f"a twirl run has no {', '.join(extra)} circuits")
    ks = sorted({s.rounds for s in settings if s.variant == "twirled"})
    if sorted({s.rounds for s in settings if s.variant == "mediated-barrier"}) != ks:
        raise ValueError("the twirled witness and the untwirled copies must have the same k")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "lam = joint fully depolarizing weight per round, from the Pauli-twirled witness: covariance of the "
             "mixture of its instances, slope over k >= 1, error from the spread between instances (jackknife); "
             "sigma = the normal sigma with the same tail as that t statistic.",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    if any(s.variant == "twirled" and s.window_a == "IZ" for s in settings):
        lines.append("In M's measurement window A gets only I or Z: A waits there in its prepared state, and that "
                     "window is twirled on A by Z only (docs/kalai/run-7b-iz.md).")
    metrics: dict = {"triple": [a, m, b], "window": window, "verdict_witness": "twirled",
                     "preparations": [_prep_key(*p) for p in preps]}
    flags: list[str] = []  # block the verdict
    notes: list[str] = []  # flags of the untwirled copies: printed next to their reading, block nothing
    no_fit = ""  # the copies have no usable fit: no untwirled reading, no difference, drift unchecked

    ok = _phase_bell_check("bellp-mediated", settings, bits, lines, metrics)
    if not ok:
        flags.append("entanglement of the mediated pair is not shown" +
                     ("" if ok is not None else " (no bellp-mediated circuits in this run)") +
                     ": the conjecture makes no prediction without it")

    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")

    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for variant, label, need in TWIRL_FAMILIES:
        by, raw = _family(settings, bits, variant, window)
        scope = flags if variant == "twirled" else notes
        try:
            cur = _mixture_curve({**by, **spam_by}, preps, [0, *ks], label, need)
        except ValueError as exc:
            if variant == "twirled":
                raise
            no_fit = f"no usable fit: {exc}"
            continue
        curves[variant] = cur
        per, dropped, homog_p = _homogeneity(by, preps, ks, label, need)
        lag, lag_se = _lag(raw, window)
        lines.append(f"{label}: lam = {cur.lam:+.4f} +- {t_quantile(0.025, cur.dof) * cur.lam_se:.4f} (95%, "
                     f"{cur.dof:.0f} dof)   fit chi2/dof = {cur.fit.chi2:.1f}/{cur.fit.dof}   ["
                     + "  ".join(f"k={k}: {cur.y[k]:+.4f}" for k in sorted(cur.y)) + "]")
        lines.append(f"    instances per preparation: {min(n for k, n in cur.instances.items() if k)} at k >= 1, "
                     f"{cur.instances[0]} at k=0; covariance of the circuits' means / <zx>: "
                     + "  ".join(f"k={k}: {cur.between[k]:+.4f}" for k in sorted(cur.between)))
        lines.append("    per preparation " + "  ".join(f"{key}: {v:+.4f}" for key, (v, _) in per.items())
                     + f"   homogeneity p = {homog_p:.2g}   next-shot covariance {lag:+.5f} +- {lag_se:.5f} (1 sigma)")
        if dropped:
            lines.append(f"    (homogeneity test leaves out the decayed {'; '.join(dropped)})")
        if cur.fit.dof > 0 and cur.fit.p < P_FLAG:
            scope.append(f"{label}: lam does not grow linearly with k (fit p = {cur.fit.p:.2g})")
        if math.isnan(homog_p):
            scope.append(f"{label}: fewer than two preparations keep a signal, homogeneity not tested")
        elif homog_p < P_FLAG:
            scope.append(f"{label}: lam differs between preparations (p = {homog_p:.2g}); a joint depolarizing part "
                         "would not depend on the input")
        if lag_se > 0 and abs(lag) > 3 * lag_se:
            scope.append(f"{label}: outcomes correlate across consecutive shots ({_sigma(lag / lag_se, '+')} sigma): "
                         "bursts or drift faster than the window")
        metrics[variant] = {"lam": cur.lam, "lam_se": cur.lam_se, "lam_dof": cur.dof, "fit": asdict(cur.fit),
                            "fit_p": cur.fit.p,
                            "y": cur.y, "y_se": cur.se, "zx": cur.zx, "between": cur.between,
                            "between_se": cur.between_se, "instances": cur.instances, "per_preparation": per,
                            "homogeneity_p": homog_p, "homogeneity_dropped": dropped, "lag_cov": lag,
                            "lag_cov_se": lag_se}

    tw = curves["twirled"]
    copies = curves.get("mediated-barrier")
    if copies is None:
        flags.append("no usable untwirled copies: drift between circuits is not checked")
    else:  # identical circuits: their means differ only by drift between circuits (and shot noise)
        pos = [k for k in ks if k >= 1]
        d = _fit_fixed(pos, copies.between, copies.between_se, copies.shot_se)
        dsig = _t_sig(d.slope, d.slope_se, _slope_dof(pos, copies.between_se, copies.shot_se, copies.instances))
        metrics["drift_between_copies"] = {"slope": d.slope, "slope_se": d.slope_se, "sigma": dsig}
        lines.append(f"Drift between circuits: the covariance of the copies' means changes by {d.slope:+.5f} +- "
                     f"{d.slope_se:.5f} per round ({_sigma(dsig, '+')} sigma; twirled lam's error {tw.lam_se:.5f})")
        if not math.isfinite(dsig):
            flags.append("drift between circuits could not be computed")
        elif abs(dsig) > 3 and abs(d.slope) > DRIFT_RELEVANT * tw.lam_se:
            flags.append(f"identical copies drift together between circuits ({_sigma(dsig, '+')} sigma, "
                         f"{d.slope:+.5f} per round, more than {DRIFT_RELEVANT} of twirled lam's error): such drift "
                         "enters the twirled mixture too")

    verdict = tw
    if any(s.variant == "probe" for s in settings):
        verdict = _probe_lines(settings, bits, tw, lines, metrics, flags)
    sig, lam_hi, _ = _reading(verdict)
    metrics.update(lam_sigma=sig, lam_upper95=lam_hi)
    if not math.isfinite(sig):
        flags.append("twirled: no finite sigma (lam or its error is not a number, or the error is 0)")
    elif sig < -3:
        flags.append(f"twirled: lam is {_sigma(sig)} sigma below zero, which independent Pauli faults cannot do")
    if flags:
        lines += ["NO VERDICT: " + f for f in flags]
    elif sig >= 5:
        lines.append(f"EXCESS: joint part on a pair that never interacted, after twirling"
                     f"{', corrected for dp' if verdict is not tw else ''}, lam = {verdict.lam:.4f} "
                     f"({_sigma(sig)} sigma). Before any claim: rerun, other triples, another backend.")
    elif sig >= 3:
        lines.append(f"HINT ({_sigma(sig)} sigma), not a result: replicate before reading anything into it.")
    else:
        what = "lam(twirled) - G dp" if verdict is not tw else "lam(twirled)"
        lines.append(f"Not detected ({_sigma(sig, '+')} sigma): {what} < {_up(lam_hi, 4)} per round "
                     "(95% one-sided).")

    if copies is not None:
        usig, _, text = _reading(copies)
        diff, diff_se = copies.lam - tw.lam, math.hypot(copies.lam_se, tw.lam_se)
        nu = satterthwaite(((copies.lam_se ** 2, copies.dof), (tw.lam_se ** 2, tw.dof)))
        metrics["untwirled_sigma"] = usig
        lines.append(f"Untwirled copies (secondary, no verdict): {text}.")
        lines += [f"    untwirled copies flagged (descriptive, blocks nothing): {f}" for f in notes]
        if math.isfinite(diff) and math.isfinite(diff_se) and not math.isnan(nu):
            half = t_quantile(0.025, nu) * diff_se
            lo, hi = _down(diff - half, 5), _up(diff + half, 5)  # decided on the printed, outward-rounded bounds
            outcome = "positive" if float(lo) > 0 else "negative" if float(hi) < 0 else "not resolved"
            metrics["untwirled_minus_twirled"] = {"diff": diff, "diff_se": diff_se, "dof": nu, "lower95": float(lo),
                                                  "upper95": float(hi), "outcome": outcome}
            lines.append(f"Untwirled minus twirled: {diff:+.5f}, 95% [{lo}, {hi}]: {outcome} "
                         "(coherent errors, and the twirl's own extra single-qubit gates and barriers)")
        else:
            lines.append("Untwirled minus twirled withheld: the difference or its error is not a number")
    else:
        lines.append(f"Untwirled reading and the difference withheld: {no_fit}")

    lines.append("Growth with k of the twirled witness (secondary; k=0 = the spam copies):")
    ys = sorted(tw.y)
    for name, params, powers in SHAPE_MODELS:
        if len(ys) <= len(powers):
            continue
        beta, err, chi2, dof = _wls_poly(ys, [tw.y[k] for k in ys], [tw.se[k] for k in ys], powers)
        p = chi2_sf(chi2, dof)
        shown = ", ".join(f"{n} = {v:+.5f} +- {e:.5f}" for n, v, e in zip(params, beta, err, strict=True))
        lines.append(f"  {name:21s}: {shown}; chi2 {chi2:.2f} / {dof}, p {p:.3f}")
        metrics.setdefault("shape", {})[name] = {"params": dict(zip(params, beta.tolist(), strict=True)),
                                                 "se": dict(zip(params, err.tolist(), strict=True)),
                                                 "chi2": chi2, "dof": dof, "p": p}
    metrics.update(flags=flags, copies_notes=notes, copies_no_fit=no_fit)
    return Result(lines, metrics)


def _probe_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], tw: Mixture, lines: list[str],
                 metrics: dict, flags: list[str]) -> Mixture:
    """A run with probes (docs/kalai/run-7c.md): B's error as a function of A's state in M's window, dp, from the
    probe pairs; the chain of A's flips; how far dp moves lam (G dp). The verdict then reads lam - G dp, with the
    errors of both. Returns the mixture the verdict reads."""
    if any(s.sa for s in settings if s.variant in ("probe", "twirled")):
        raise ValueError("probes are read for A=|0> preparations only: with A=|1> the probe and its instance swap")
    zx = [tuple(float(v.mean()) for v in _zx(s, arr, "B")) if s.variant in ("probe", "twirled") else (math.nan,) * 2
          for s, arr in zip(settings, bits, strict=True)]
    z_inst: dict[int, tuple[float, float]] = {}
    for k in sorted(tw.y):
        zs = [zx[i][0] for i, s in enumerate(settings) if s.variant == "twirled" and s.rounds == k]
        if len(zs) >= 2:
            z_inst[k] = (float(np.mean(zs)), float(np.std(zs, ddof=1) / math.sqrt(len(zs))))
    z0 = float(np.mean([_zx(s, arr, "B")[0].mean() for s, arr in zip(settings, bits, strict=True)
                        if s.variant == "spam"]))
    pos = sorted(k for k in tw.y if k >= 1)
    try:
        pr = probe_reading(pairs_of(settings, zx), z_inst, z0, _slope_coeffs(pos, tw.shot_se), tw.y, tw.fit.slope)
    except ValueError as exc:
        flags.append(f"B's dependence on A's state is not measured: {exc}")
        return tw
    move, move_se = pr.gain * pr.dp, pr.gain * pr.dp_se
    lam_se = math.hypot(tw.lam_se, move_se)
    dof = satterthwaite(((tw.lam_se ** 2, tw.dof), (move_se ** 2, pr.dp_dof)))
    corrected = replace(tw, name="twirled, corrected for dp", lam=tw.lam - move, lam_se=lam_se, dof=dof)
    lines.append("B's error and A's state in M's window (probes: A's window Pauli flipped, A waits there in |1>):")
    lines.append("    ln<x_B> probe minus its instance: " + "  ".join(
        f"k={k}: {m:+.4f} +- {e:.4f} ({pr.pairs[k]} pairs)" for k, (m, e) in sorted(pr.dlnx.items())))
    lines.append(f"    A's flips (chain fitted to <z_A> of instances and probes): q = {pr.q:.4f} per round, decay in "
                 f"M's window g = {pr.g:.3f}, chi2 {pr.chi2:.1f} / {pr.chi2_dof}"
                 + (" (on the search grid's edge)" if pr.at_edge else "") + "; the probe's A waits in |1> in "
                 + ", ".join(f"{d:.2f}" for _, d in sorted(pr.windows.items())) + " more windows")
    lines.append(f"    dp = {pr.dp:+.5f} +- {t_quantile(0.025, pr.dp_dof) * pr.dp_se:.5f} (95%, {pr.dp_dof:.0f} dof); "
                 f"it moves lam by G dp = {move:+.5f} (G = {pr.gain:.3f}; lam's error {tw.lam_se:.5f})")
    lines.append(f"    lam corrected for dp = {corrected.lam:+.4f} +- {t_quantile(0.025, dof) * lam_se:.4f} (95%, "
                 f"{dof:.0f} dof): the verdict reads this")
    metrics["probe"] = {"pairs": pr.pairs, "dlnx": pr.dlnx, "q": pr.q, "g": pr.g, "chi2": pr.chi2,
                        "chi2_dof": pr.chi2_dof, "windows": pr.windows, "dp": pr.dp, "dp_se": pr.dp_se,
                        "dp_dof": pr.dp_dof, "gain": pr.gain, "move": move, "lam_corrected": corrected.lam,
                        "lam_corrected_se": lam_se, "lam_corrected_dof": dof, "at_edge": pr.at_edge}
    if not (math.isfinite(move) and math.isfinite(lam_se)):
        flags.append("B's dependence on A's state: dp or its effect on lam is not a number")
    elif abs(move) > MOVE_MAX * tw.lam_se:
        flags.append(f"B's error depends on A's state enough to move lam by {move:+.5f}, more than {MOVE_MAX:g} of "
                     "its errors: the correction rests on the chain model")
    return corrected
