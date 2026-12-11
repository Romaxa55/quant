"""Checks of the witness's origin: the barrier check, the measurement-only line, the phase-robust Bell check."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from qlab.fdnc.fmt import _down, _sigma, _up
from qlab.fdnc.schemas import BELL_PHASE_BASES, Setting
from qlab.fdnc.stats import Z95, Z95_ONE
from qlab.fdnc.witness import Variant, _bell_parity, _zx

BARRIER_REPLICATED_SIGMA = 5.0  # the B=|-> excess without the barrier must be this clear before the ratio is read
BARRIER_RATIO = 0.5  # "most of the excess": the barrier keeps less than this fraction of it


def _flip_rate(x: np.ndarray, window: int) -> tuple[float, float]:
    """Share of flipped outcomes and the variance of that share: binomial, or from the spread between windows of
    `window` shots when that is larger (drift inside a circuit). Drift between circuits is not in it."""
    flipped = (x < 0).astype(np.float64)
    n = len(flipped)
    p = float(flipped.mean())
    var = p * (1 - p) / n
    n_win = n // window
    if n_win >= 2:
        parts = np.array_split(flipped, n_win)
        spread = sum((len(w) / n) ** 2 * (float(w.mean()) - p) ** 2 for w in parts) * n_win / (n_win - 1)
        var = max(var, spread)
    return p, var


def _barrier_check(settings: Sequence[Setting], bits: Sequence[np.ndarray], variants: dict[str, Variant],
                   spam: list, window: int, lines: list[str], metrics: dict) -> None:
    """Does the barrier remove the extra X_B flips of B=|-> (B waiting in |1> while M is measured)?

    Per A preparation with both B=|+> and B=|->, at the smallest k both witnesses have: the X_B flips one witness
    adds over the no-gate circuit, e(B) = flips(k) - flips(no gate); the asymmetry a = e(|->) - e(|+>) without and
    with the barrier; and r = a(with) / a(without), whose 95% interval decides. The shared no-gate circuits enter
    the covariance of the two asymmetries; the decision uses the printed (outward-rounded) bounds.
    """
    pairs = list(zip(settings, bits, strict=True))
    k = min({s.rounds for s, _ in pairs if s.variant == "mediated"}
            & {s.rounds for s, _ in pairs if s.variant == "mediated-barrier"}, default=None)
    zero = {(s.sa, s.sb): _flip_rate(_zx(s, arr, "B")[1], window) for s, arr in spam}
    both_signs = sorted({sa for sa, sb in zero if (sa, 1 - sb) in zero})
    if k is None or not both_signs:
        why = "no round count both witnesses have" if k is None else "no A preparation with both B=|+> and B=|->"
        lines.append(f"Barrier check -> not applicable: {why}")
        metrics["barrier_check"] = {"outcome": "not applicable", "why": why}
        return
    cell = {(s.variant, s.sa, s.sb): _flip_rate(_zx(s, arr, "B")[1], window) for s, arr in pairs
            if s.variant in ("mediated", "mediated-barrier") and s.rounds == k}
    witnesses = ("mediated", "mediated-barrier")
    out = {}
    for sa in both_signs:
        key = f"A=|{sa}>"
        e = {(v, sb): (cell[v, sa, sb][0] - zero[sa, sb][0], cell[v, sa, sb][1] + zero[sa, sb][1])
             for v in witnesses for sb in (0, 1)}
        var_zero = zero[sa, 0][1] + zero[sa, 1][1]  # the no-gate terms both asymmetries share
        asym = {v: (e[v, 1][0] - e[v, 0][0], cell[v, sa, 1][1] + cell[v, sa, 0][1] + var_zero) for v in witnesses}
        (a_nb, v_nb), (a_b, v_b) = asym["mediated"], asym["mediated-barrier"]
        sig_nb = a_nb / math.sqrt(v_nb) if v_nb > 0 else 0.0
        lines.append(f"Barrier check, {key}, k={k}: X_B flips one witness adds over the no-gate circuit, "
                     f"B=|->: {e['mediated', 1][0]:.2%} without the barrier, {e['mediated-barrier', 1][0]:.2%} with; "
                     f"B=|+>: {e['mediated', 0][0]:.2%}, {e['mediated-barrier', 0][0]:.2%}")
        row = {"k": k, "extra_flips": {f"{v} {'+-'[sb]}": (val, math.sqrt(var)) for (v, sb), (val, var) in e.items()},
               "asymmetry": {v: (a, math.sqrt(var)) for v, (a, var) in asym.items()}, "asymmetry_sigma": sig_nb}
        text = (f"  asymmetry B=|-> minus B=|+>: {a_nb:+.2%} +- {Z95 * math.sqrt(v_nb):.2%} without, "
                f"{a_b:+.2%} +- {Z95 * math.sqrt(v_b):.2%} with (95%)")
        if sig_nb < BARRIER_REPLICATED_SIGMA:
            outcome = "not applicable"
            lines.append(text)
            lines.append(f"  -> not applicable: no clear B=|-> excess without the barrier "
                         f"({_sigma(sig_nb, '+')} sigma < {BARRIER_REPLICATED_SIGMA:.0f}), the ratio is not read")
        else:
            r = a_b / a_nb
            r_se = math.sqrt(max(v_b - 2 * r * var_zero + r * r * v_nb, 0.0)) / a_nb
            lo, hi = _down(r - Z95 * r_se, 3), _up(r + Z95 * r_se, 3)
            row.update(ratio=r, ratio_se=r_se, ratio_lower95=float(lo), ratio_upper95=float(hi))
            lines.append(f"{text}; ratio with/without {r:.3f}, 95% [{lo}, {hi}]")
            if float(hi) < BARRIER_RATIO:
                outcome = "removed"
                lines.append(f"  -> removed: the barrier removes most of the B=|-> excess (ratio < {BARRIER_RATIO}, "
                             "95%), consistent with B waiting in |1> while M is measured")
            elif float(lo) > BARRIER_RATIO:
                outcome = "kept"
                lines.append(f"  -> kept: the barrier removes less than half of the B=|-> excess (ratio > "
                             f"{BARRIER_RATIO}, 95%), so B waiting in |1> while M is measured is not its main cause")
            else:
                outcome = "inconclusive"
                lines.append(f"  -> inconclusive: the 95% interval of the ratio contains {BARRIER_RATIO}")
        row["outcome"] = outcome
        lam = {}
        for v in witnesses:
            pp = variants[v].per_prep if v in variants else {}
            minus, plus = pp.get(f"{sa}-"), pp.get(f"{sa}+")
            if minus and plus:
                lam[v] = (minus[0] - plus[0], math.hypot(minus[1], plus[1]))
        row["lam_asymmetry"] = lam
        if len(lam) == 2:
            (d_nb, s_nb), (d_b, s_b) = lam["mediated"], lam["mediated-barrier"]
            lines.append(f"  lam(B=|->) - lam(B=|+>): {d_nb:+.4f} +- {Z95 * s_nb:.4f} without the barrier, "
                         f"{d_b:+.4f} +- {Z95 * s_b:.4f} with (95%); difference {d_nb - d_b:+.4f} "
                         f"+- {Z95 * math.hypot(s_nb, s_b):.4f}")
        else:
            lines.append("  lam(B=|->) - lam(B=|+>): not available, a witness has no per-preparation fit")
        out[key] = row
    metrics["barrier_check"] = out


def _mid_only_check(variants: dict[str, Variant], primary: str, flags: list[str], mid_flags: list[str],
                    lines: list[str], metrics: dict) -> None:
    """Do A and B correlate without any gate, and do the gates add to it?

    mid-only measures M every round as the verdict's witness does, with no CX (see the module docstring). Its
    reading uses the verdict's thresholds and flags. The gate check is lam(verdict's witness) - lam(mid-only) with
    its 95% interval (independent circuits), decided on the printed, outward-rounded bounds; five decimals, so the
    rounding moves the decision threshold by at most 1e-5.
    """
    mo, med = variants.get("mid-only"), variants.get(primary)
    head = "Measurement only (M measured every round, no CX)"
    row: dict = {}
    if mo is None:
        outcome = "not applicable"
        lines.append(f"{head} -> not applicable: " + "; ".join(mid_flags))
    else:
        sig = mo.lam / mo.lam_se if mo.lam_se > 0 else 0.0
        hi = max(mo.lam, 0.0) + Z95_ONE * mo.lam_se
        row.update(lam_sigma=sig, lam_upper95=hi)
        if sig < -3:
            mid_flags.append(f"mid-only: lam is {_sigma(sig)} sigma below zero, which independent faults cannot do")
        if mid_flags:
            outcome = "no reading"
            lines += [f"{head}, NO READING: {f}" for f in mid_flags]
        elif sig >= 5:
            outcome = "excess"
            lines.append(f"{head}: EXCESS ({_sigma(sig)} sigma), lam = {mo.lam:.4f}: "
                         "A and B correlate with no gate at all")
        elif sig >= 3:
            outcome = "hint"
            lines.append(f"{head}: HINT ({_sigma(sig)} sigma), not a result")
        else:
            outcome = "not detected"
            lines.append(f"{head}: not detected ({_sigma(sig, '+')} sigma), lam(mid-only) < {_up(hi, 4)} "
                         "per round (95% one-sided)")
    row.update(outcome=outcome, flags=list(mid_flags))
    metrics["mid_only_check"] = row

    gate: dict = {}
    if med is None or mo is None:
        gate.update(outcome="not applicable", why=f"no fit of {primary if med is None else 'mid-only'}")
    elif flags or mid_flags:
        gate.update(outcome="not applicable", why=f"{'the verdict' if flags else 'mid-only'} is flagged")
    if gate:
        lines.append(f"Gate check -> not applicable: {gate['why']}")
    else:
        d, se = med.lam - mo.lam, math.hypot(med.lam_se, mo.lam_se)
        lo, hi = _down(d - Z95 * se, 5), _up(d + Z95 * se, 5)
        gate.update(diff=d, diff_se=se, lower95=float(lo), upper95=float(hi))
        lines.append(f"Gate check: lam({primary}) - lam(mid-only) = {d:+.5f}, 95% [{lo}, {hi}]")
        if float(lo) > 0:
            gate["outcome"] = "gate adds"
            lines.append("  -> gate adds: with the gates A and B correlate more than with M's measurement alone (95%); "
                         "the gates or the time they take")
        elif float(hi) < 0:
            gate["outcome"] = "measurement alone more"
            lines.append("  -> measurement alone more: without the gates A and B correlate more (95%); "
                         "not expected, check the circuits first")
        else:
            gate["outcome"] = "not resolved"
            lines.append("  -> not resolved: the 95% interval contains 0")
    metrics["gate_check"] = gate


RAYLEIGH_975 = math.sqrt(-2 * math.log(0.025))  # isotropic 2-D Gaussian: P(|noise| > t sigma) = 2.5%


def bell_fidelity_any_phase(e: dict[str, tuple[float, float]]) -> tuple[float, float, float]:
    """Fidelity with the closest (|00> + e^{i theta}|11>)/sqrt2: estimate, 95% lower bound, theta in degrees.

    F(theta) = (1 + <ZZ>)/4 + ((<XX> - <YY>) cos theta + (<XY> + <YX>) sin theta)/4; its maximum over theta is
    (1 + <ZZ>)/4 + r/4 with r = |(<XX> - <YY>, <XY> + <YX>)|. Every such state is maximally entangled, so F > 1/2
    proves entanglement whatever the phase. theta comes from the same data, so the bound avoids the delta method:
    r >= r_hat - 2.72 sigma (sigma = the larger component error; a 2-D Gaussian tail, valid also for r near 0)
    and <ZZ> >= <ZZ>_hat - 1.96 se (normal approximation: it under-covers slightly when |<ZZ>| is within ~0.01
    of 1), each 97.5%, jointly >= 95%. All five bases must see the same state: drift between circuits is assumed away.
    """
    zz, zz_se = e["ZZ"]
    u, u_var = e["XX"][0] - e["YY"][0], e["XX"][1] ** 2 + e["YY"][1] ** 2
    v, v_var = e["XY"][0] + e["YX"][0], e["XY"][1] ** 2 + e["YX"][1] ** 2
    r = math.hypot(u, v)
    r_lo = max(r - RAYLEIGH_975 * math.sqrt(max(u_var, v_var)), 0.0)
    return (1 + zz) / 4 + r / 4, (1 + zz - Z95 * zz_se) / 4 + r_lo / 4, math.degrees(math.atan2(v, u))


def _phase_bell_check(name: str, settings: Sequence[Setting], bits: Sequence[np.ndarray], lines: list[str],
                      metrics: dict) -> bool | None:
    e = {}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant == name:
            par = _bell_parity(s, arr)
            e[s.basis] = (float(par.mean()), math.sqrt(max(1 - par.mean() ** 2, 1e-12) / len(par)))
    if not set(BELL_PHASE_BASES) <= set(e):
        return None
    f, f_lo, theta = bell_fidelity_any_phase(e)
    ok = f_lo > 0.5
    pair = "A,B" if name.endswith("mediated") else "A,M"
    corr = " ".join(f"<{bs}>={e[bs][0]:+.3f}" for bs in BELL_PHASE_BASES)
    lines.append(f"Entanglement check, {name[6:]:8s} ({pair}): {corr}  ->  fidelity with the closest "
                 f"(|00>+e^(i {round(theta):+d} deg)|11>)/sqrt2 = {f:.3f}, >= {_down(f_lo, 3)} (95%)  "
                 f"{'entangled' if ok else 'NOT shown to be entangled'}")
    metrics[name] = {**{bs: e[bs] for bs in BELL_PHASE_BASES}, "fidelity": f, "fidelity_lower95": f_lo,
                     "phase_deg": theta, "entangled": ok}
    return ok
