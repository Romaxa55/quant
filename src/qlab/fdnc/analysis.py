"""analyze: the verdict of a run from its settings and shots."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict

import numpy as np

from qlab.fdnc.checks import _barrier_check, _mid_only_check, _phase_bell_check
from qlab.fdnc.data import _prep_key, bits_from_strings
from qlab.fdnc.fmt import _down, _sigma, _up
from qlab.fdnc.schemas import SIGNS, WITNESSES, Setting
from qlab.fdnc.stats import P_FLAG, Z95, Z95_ONE, _stats
from qlab.fdnc.factorial import _analyze_factorial
from qlab.fdnc.mclean import _analyze_mclean
from qlab.fdnc.mstate import _analyze_mstate
from qlab.fdnc.readout import _analyze_readout
from qlab.fdnc.twirl import _analyze_twirl
from qlab.fdnc.witness import Result, Variant, _bell_parity, _variant, _zx


def analyze(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
            window: int = 4096, preps: Iterable[Sequence[int]] | None = None) -> Result:
    """preps: analyse only these (sa, sb) preparations of the witness and the no-gate diagnostic."""
    if len(settings) != len(bits):
        raise ValueError(f"{len(settings)} settings but {len(bits)} results")
    if preps is not None:
        keep = {(int(sa), int(sb)) for sa, sb in preps}
        avail = {(s.sa, s.sb) for s in settings if s.variant == "spam"}
        if not keep <= avail:
            raise ValueError(f"preparations {sorted(keep - avail)} are not in this run (it has {sorted(avail)})")
        pairs = [(s, arr) for s, arr in zip(settings, bits, strict=True)
                 if not (s.variant == "spam" or s.variant in WITNESSES or s.factorial or s.readout)
                 or (s.sa, s.sb) in keep]
        settings, bits = [s for s, _ in pairs], [arr for _, arr in pairs]
    if window < 2:
        raise ValueError("window must be >= 2 shots")
    a, m, b = triple
    for s, arr in zip(settings, bits, strict=True):
        if arr.ndim != 2 or arr.shape[1] != s.n_clbits:
            raise ValueError(f"{s.name}: expected {s.n_clbits} classical bits, got shape {arr.shape}")
    if any(s.factorial for s in settings):
        return _analyze_factorial(settings, bits, triple, window)
    if any(s.variant.startswith(("rc-", "rd-")) for s in settings):
        return _analyze_mclean(settings, bits, triple, window)
    if any(s.mstate for s in settings):
        return _analyze_mstate(settings, bits, triple, window)
    if any(s.readout for s in settings):
        return _analyze_readout(settings, bits, triple, window)
    if any(s.instance >= 0 for s in settings):
        return _analyze_twirl(settings, bits, triple, window)
    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_preps = sorted({(s.sa, s.sb) for s, _ in spam})
    if len(spam_preps) < 2 or len(spam_preps) != len(spam):
        raise ValueError("no-gate (spam) settings of at least two distinct preparations are required")
    for v in WITNESSES:
        for k in sorted({s.rounds for s in settings if s.variant == v}):
            have = sorted({(s.sa, s.sb) for s in settings if s.variant == v and s.rounds == k})
            if have != spam_preps:
                raise ValueError(f"{v} k={k}: preparations {have} differ from the no-gate ones {spam_preps}")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "lam = joint fully depolarizing weight per round (z/x covariance witness, slope over k >= 1)."]
    metrics: dict = {"triple": [a, m, b], "window": window}
    if len(spam_preps) < len(SIGNS):
        keys = [_prep_key(*p) for p in spam_preps]
        lines.append(f"Preparations: {', '.join(keys)} only (of {', '.join(_prep_key(*p) for p in SIGNS)}).")
        metrics["preparations"] = keys
    # the verdict's witness: with the barrier when the run has it (the gate that bellp-mediated certifies)
    primary = "mediated-barrier" if any(s.variant == "mediated-barrier" for s in settings) else "mediated"
    flags: list[str] = []  # block the verdict on the mediated pair
    ref_flags: list[str] = []  # the direct gate cannot serve as a reference: no comparison with it at all
    direct_flags: list[str] = []  # the direct gate's covariance is unreliable: no comparison that uses it
    control_flags: list[str] = []  # the mediated witness without the barrier, next to the barrier one: blocks nothing
    mid_flags: list[str] = []  # block the measurement-only reading and the gate check, not the verdict

    # 1. does the gate entangle at all?  F(Phi+) >= (<XX> + <ZZ>)/2 > 1/2 proves entanglement
    entangled: dict[str, bool] = {}
    for name in ("bell-direct", "bell-mediated"):
        if any(s.variant == "bellp" + name[4:] for s in settings):
            ok = _phase_bell_check("bellp" + name[4:], settings, bits, lines, metrics)
            if ok is not None:
                entangled[name] = ok
            continue
        e = {}
        for s, arr in zip(settings, bits, strict=True):
            if s.variant == name:
                par = _bell_parity(s, arr)
                e[s.basis] = (float(par.mean()), math.sqrt(max(1 - par.mean() ** 2, 1e-12) / len(par)))
        if set(e) == {"XX", "ZZ"}:
            f_lo = (e["XX"][0] + e["ZZ"][0]) / 2
            f_se = math.hypot(e["XX"][1], e["ZZ"][1]) / 2
            ok = entangled[name] = f_lo - Z95 * f_se > 0.5
            pair = "A,B" if name.endswith("mediated") else "A,M"
            lines.append(f"Entanglement check, {name[5:]:8s} ({pair}): <XX>={e['XX'][0]:+.3f} <ZZ>={e['ZZ'][0]:+.3f}"
                         f"  ->  Bell fidelity >= {_down(f_lo, 3)} +- {_up(Z95 * f_se, 3)}  "
                         f"{'entangled' if ok else 'NOT shown to be entangled'}")
            metrics[name] = {"XX": e["XX"], "ZZ": e["ZZ"], "fidelity_lower": f_lo, "fidelity_se": f_se,
                             "entangled": ok}
    if not entangled.get("bell-mediated"):
        flags.append("entanglement of the mediated pair is not shown" +
                     ("" if "bell-mediated" in entangled else " (no bell-mediated circuits in this run)") +
                     ": the conjecture makes no prediction without it")
    if (primary == "mediated-barrier" and any(s.variant == "bell-mediated" for s in settings)
            and not any(s.variant == "bellp-mediated" for s in settings)):
        flags.append("entanglement was checked without the barrier the mediated-barrier witness has")
    if not entangled.get("bell-direct") and any(s.variant == "direct" for s in settings):
        ref_flags.append("the direct gate is not shown to entangle" +
                         ("" if "bell-direct" in entangled else " (no bell-direct circuits in this run)"))

    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")
        mid_flags.append(flags[-1])

    variants: dict[str, Variant] = {}
    for name, target in (("direct", "M"), ("mediated", "B"), ("mediated-barrier", "B"), ("mid-only", "B")):
        parts = {(s.rounds, s.sa, s.sb): _zx(s, arr, target)
                 for s, arr in zip(settings, bits, strict=True) if s.variant == name}
        if parts:
            try:
                variants[name] = _variant(name, target, parts, [_zx(s, arr, target) for s, arr in spam], window)
            except ValueError as exc:
                if name == primary:
                    raise
                if name == "direct":
                    ref_flags.append(f"no usable direct-gate fit: {exc}")  # a broken reference blocks only comparisons
                elif name == "mid-only":
                    mid_flags.append(f"no usable fit: {exc}")
                else:
                    control_flags.append(f"no usable fit: {exc}")

    for name, v in variants.items():
        ks = "  ".join(f"k={k}: {v.groups[k].lam:+.4f}" for k in sorted(v.groups))
        what = {"direct": "CNOT A->M directly  ", "mid-only": "M measured, no CX   "}.get(name, "CNOT A->B through M ")
        lines.append(f"{name:8s} {what} lam = {v.lam:+.4f} +- {Z95 * v.lam_se:.4f}   "
                     f"fit chi2/dof = {v.fit.chi2:.1f}/{v.fit.dof}   [{ks}]")
        pp = "  ".join(f"{key}: {lam:+.4f}" for key, (lam, _) in v.per_prep.items())
        lines.append(f"         per preparation {pp}   homogeneity p = {v.homog_p:.2g}   "
                     f"next-shot covariance {v.lag:+.5f} +- {v.lag_se:.5f} (1 sigma)")
        if v.dropped:
            lines.append(f"         ({name}: homogeneity test leaves out {'; '.join(v.dropped)})")
        if v.fit.dof == 0:
            lines.append(f"         ({name}: two round counts, so linearity in k is not tested)")
        metrics[name] = {
            "lam": v.lam, "lam_se": v.lam_se, "fit": asdict(v.fit), "fit_p": v.fit.p,
            "per_preparation": v.per_prep, "homogeneity_chi2": v.homog_chi2, "homogeneity_p": v.homog_p,
            "homogeneity_dropped": v.dropped, "lag_cov": v.lag, "lag_cov_se": v.lag_se, "fidelities": v.fid,
            "p_detect": v.p_detect, "p_detect_se": v.p_detect_se, "q_both": v.q_both, "q_both_se": v.q_both_se,
            "groups": {str(k): asdict(g) for k, g in sorted(v.groups.items())},
        }
        scope = (direct_flags if name == "direct" else flags if name == primary
                 else mid_flags if name == "mid-only" else control_flags)
        if v.fit.dof > 0 and v.fit.p < P_FLAG:
            scope.append(f"{name}: lam does not grow linearly with k (fit p = {v.fit.p:.2g})")
        if v.homog_p < P_FLAG:
            scope.append(f"{name}: lam differs between preparations (p = {v.homog_p:.2g}); a joint depolarizing "
                         "part would not depend on the input")
        if v.lag_se > 0 and abs(v.lag) > 3 * v.lag_se:
            scope.append(f"{name}: outcomes correlate across consecutive shots "
                         f"({_sigma(v.lag / v.lag_se, '+')} sigma): bursts or drift faster than the window")

    med, dire = variants.get(primary), variants.get("direct")
    if med is not None:
        sig = med.lam / med.lam_se if med.lam_se > 0 else 0.0
        lam_hi = max(med.lam, 0.0) + Z95_ONE * med.lam_se
        w_hi = 4 * (max(med.q_both, 0.0) + Z95_ONE * med.q_both_se)
        metrics.update(lam_sigma=sig, lam_upper95=lam_hi, w_markov_upper95=w_hi)
        lines.append(f"Mediated pair, both outcomes flipped per round: {med.q_both:+.4f} -> weight of D "
                     f"w <= {_up(w_hi, 4)} (95%; Pauli Markovian noise, every flip of both outcomes counted as D)")
        if sig < -3:
            flags.append(f"{primary}: lam is {_sigma(sig)} sigma below zero, which independent faults cannot do")
        if flags:
            lines += ["NO VERDICT: " + f for f in flags]
        elif sig >= 5:
            lines.append(f"EXCESS: joint part on a pair that never interacted, lam = {med.lam:.4f} "
                         f"({_sigma(sig)} sigma). Before any claim: rerun, other triples, another backend, "
                         "full process tomography (§5.1).")
        elif sig >= 3:
            lines.append(f"HINT ({_sigma(sig)} sigma), not a result: replicate before reading anything into it.")
        else:
            lines.append(f"Not detected ({_sigma(sig, '+')} sigma): lam({primary}) < {_up(lam_hi, 4)} per round "
                         "(95% one-sided).")
        lines += ["Direct gate unusable as a reference: " + f for f in ref_flags]
        lines += ["Direct gate flagged (its covariance enters nothing above): " + f for f in direct_flags]
        lines += ["Control without the barrier flagged (enters nothing above): " + f for f in control_flags]
        if dire is not None and not flags and not ref_flags:
            num = max(med.lam, 0.0) + Z95 * med.lam_se  # 97.5% here and 97.5% on the denominator: 95% jointly
            den = dire.p_detect - Z95 * dire.p_detect_se
            if den > 0:
                c_hi = metrics["c_vs_gate_error_upper95"] = num / den
                lines.append(f"Relative to the direct gate's detected error per round ({dire.p_detect:.4f}, "
                             f">= {_down(den, 4)}): c < {_up(c_hi, 2)} (95%). This is the abstract's wording; "
                             "§2.2 defines t as a channel-component weight, not the total gate error.")
                if c_hi >= 1:
                    lines.append("  The bound does not exclude a weight comparable to the gate error.")
            else:
                lines.append("The direct gate's error is not resolved: c relative to it is undefined.")
            d_lo = dire.lam - Z95 * dire.lam_se
            metrics["direct_lam_lower975"] = d_lo
            if direct_flags:
                lines.append("Kalai, §2.2 (t = joint weight of the direct gate): withheld, the direct gate is flagged.")
            elif d_lo > 0:
                metrics["c_vs_direct_joint_upper95"] = num / d_lo
                lines.append(f"Kalai, §2.2 (t = joint weight of the direct gate): lam(direct) = {dire.lam:.4f}, "
                             f"so lam({primary})/lam(direct) < {_up(num / d_lo, 2)} (95%).")
            else:
                lines.append(f"Kalai, §2.2: the direct gate's own joint weight is not resolved "
                             f"(lam = {dire.lam:+.4f} +- {Z95 * dire.lam_se:.4f}), "
                             "so the §2.2 ratio is undefined here.")
    if {"mediated", "mediated-barrier"} <= {s.variant for s in settings}:
        _barrier_check(settings, bits, variants, spam, window, lines, metrics)
    if any(s.variant == "mid-only" for s in settings):
        _mid_only_check(variants, primary, flags, mid_flags, lines, metrics)
    metrics.update(flags=flags, reference_flags=ref_flags, direct_flags=direct_flags)
    if primary == "mediated-barrier":
        metrics.update(verdict_witness=primary, control_flags=control_flags)
    return Result(lines, metrics)


def analyze_strings(settings: Sequence[Setting], strings: Sequence[Sequence[str]], triple: Sequence[int],
                    window: int = 4096) -> Result:
    return analyze(settings, [bits_from_strings(st, s.n_clbits) for s, st in zip(settings, strings, strict=True)],
                   triple, window)
