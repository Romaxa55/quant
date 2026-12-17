"""Run 10 (docs/kalai/run-10.md): does reading M add the same joint part with M in |0> as in |1>? Run 9's rounds
(no CX, A=|0>, even k, B's fixed echo) with M in one state in every round: M waits (rs-w0, rs-w1: run 9's rx-idle) or
is read in Z (rs-z0, rs-z1: run 9's rx-zm), in |0> or in |1> (an X on M before round 1). lam of each family and the
differences: state (what reading adds in |1> less what it adds in |0>), read0, read1 (what reading adds in each state)
and wait1 (M waiting in |1> instead of |0>)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from qlab.fdnc.data import _prep_key
from qlab.fdnc.factorial import PART_SIGMA, _alone_lines, _family_lines, _part_lines, _record_lines, _spam_lines
from qlab.fdnc.fmt import _sigma
from qlab.fdnc.readout import _pattern_lines
from qlab.fdnc.schemas import MSTATE, Setting
from qlab.fdnc.twirl import Mixture, _family, _t_sig
from qlab.fdnc.witness import Result, _zx

LABELS = {"rs-w0": "M waits in |0>", "rs-w1": "M waits in |1>", "rs-z0": "M read in Z in |0>",
          "rs-z1": "M read in Z in |1>"}
CONTRASTS = (
    ("state", "what reading M adds in |1> less what it adds in |0>: [lam(M read in |1>) - lam(M waits in |1>)] - "
              "[lam(M read in |0>) - lam(M waits in |0>)]", {"rs-z1": 1, "rs-w1": -1, "rs-z0": -1, "rs-w0": 1}),
    ("read0", "reading M in |0> adds: lam(M read in Z in |0>) - lam(M waits in |0>)", {"rs-z0": 1, "rs-w0": -1}),
    ("read1", "reading M in |1> adds: lam(M read in Z in |1>) - lam(M waits in |1>)", {"rs-z1": 1, "rs-w1": -1}),
    ("wait1", "M waiting in |1> instead of |0>: lam(M waits in |1>) - lam(M waits in |0>)", {"rs-w1": 1, "rs-w0": -1}),
)
RUN9_STATE = -0.00028  # run 9, exploratory (scripts/fdnc_run9_mstate_explore.py): 'state' per round, M read - waiting


def _verdict_mstate(parts: dict[str, dict], flags: list[str]) -> str:
    """The plan's reading (docs/kalai/run-10.md, rules): 'state' first, then the other differences."""
    if flags:
        return "NO VERDICT: " + "; ".join(flags)
    r = parts["state"]
    if "withheld" in r:
        return "NO VERDICT: 'state' withheld (above)"
    if not math.isfinite(r["sigma"]):
        return "NO VERDICT: 'state' has no finite sigma"
    if r["sigma"] <= -PART_SIGMA:
        head = (f"STATE-DEPENDENT: reading M in |0> adds more joint part than reading it in |1> ('state' "
                f"{_sigma(r['sigma'], '+')} sigma, needs <= -{PART_SIGMA:g})")
    elif r["sigma"] >= PART_SIGMA:
        head = (f"STATE-DEPENDENT, THE OTHER WAY: reading M in |1> adds more joint part than reading it in |0> "
                f"('state' {_sigma(r['sigma'], '+')} sigma)")
    else:
        head = f"NOT STATE-DEPENDENT: 'state' is {_sigma(r['sigma'], '+')} sigma (needs <= -{PART_SIGMA:g})"
    held = [k for k, p in parts.items() if "withheld" in p or not math.isfinite(p["sigma"])]
    read = {k: p for k, p in parts.items() if k not in held and k != "state"}
    pos = [k for k, p in read.items() if p["sigma"] >= PART_SIGMA]
    neg = [k for k, p in read.items() if p["sigma"] <= -PART_SIGMA]
    tail = (f"; at least {PART_SIGMA:g} sigma: {', '.join(pos)}" if pos
            else f"; no other difference reaches {PART_SIGMA:g} sigma")
    if neg:
        tail += f"; below zero at {PART_SIGMA:g} sigma: {', '.join(neg)}"
    if held:
        tail += f"; withheld or without a finite sigma: {', '.join(held)}"
    return head + tail


def _xb_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], lines: list[str],
              metrics: dict, fams: Sequence[str] = MSTATE, labels: dict[str, str] | None = None) -> None:
    """Secondary, description (docs/kalai/run-10.md; runs 11 and 12 with their family names): B's coherence per
    round. Per family, the slope over k of ln <x_B> (<x_B> per k: the mean over its copies and preparations); the
    differences read in |1> - read in |0>, waits in |1> - waits in |0>, and the first less the second. Errors from a
    jackknife over copy numbers (every k and preparation of a copy number left out at once), families independent.
    fams: waiting in |0>, in |1>, read in |0>, in |1>, in that order (run 10's by default; run 11's rc-*, run 12's
    rd-*)."""
    labels = LABELS if labels is None else labels
    w0, w1, z0, z1 = fams
    per: dict[str, dict[int, dict[int, list[float]]]] = {v: {} for v in fams}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant in fams:
            _, x = _zx(s, arr, "B")
            per[s.variant].setdefault(s.instance, {}).setdefault(s.rounds, []).append(float(x.mean()))
    ks_arr = np.array(ks, dtype=float)

    def slope(v: str, leave: int | None) -> float:
        means = [float(np.mean([x for t, by_k in per[v].items() if t != leave for x in by_k.get(k, [])])) for k in ks]
        if not all(math.isfinite(y) and y > 0 for y in means):
            return math.nan  # <x_B> at or below 0 at some k: the signal decayed, no logarithm
        return float(np.polyfit(ks_arr, np.log(means), 1)[0])

    est: dict[str, tuple[float, float]] = {}
    for v in fams:
        ids = sorted(per[v])
        full = slope(v, None)
        jk = np.array([slope(v, t) for t in ids])
        g = len(ids)
        est[v] = (full, math.sqrt((g - 1) / g * float(((jk - jk.mean()) ** 2).sum())))
    out: dict = {v: {"slope": est[v][0], "se": est[v][1]} for v in fams}
    lines.append("  slope of ln <x_B> per round: " + "   ".join(f"{labels[v]} {est[v][0]:+.4f} +- {est[v][1]:.4f}"
                                                               for v in fams))
    for key, plus, minus in (("read 1-0", z1, z0), ("wait 1-0", w1, w0)):
        d, se = est[plus][0] - est[minus][0], math.hypot(est[plus][1], est[minus][1])
        out[key] = {"value": d, "se": se}
        lines.append(f"  {key}: {d:+.4f} +- {se:.4f} (1 sigma, {_sigma(d / se if se > 0 else math.nan, '+')} sigma)")
    d = out["read 1-0"]["value"] - out["wait 1-0"]["value"]
    se = math.hypot(out["read 1-0"]["se"], out["wait 1-0"]["se"])
    out["read less wait"] = {"value": d, "se": se}
    lines.append(f"  read 1-0 less wait 1-0: {d:+.4f} +- {se:.4f} (1 sigma, "
                 f"{_sigma(d / se if se > 0 else math.nan, '+')} sigma)")
    metrics["x_b"] = out


def _run9_line(parts: dict[str, dict], lines: list[str], metrics: dict) -> None:
    """Secondary, description: 'state' against run 9's exploratory -0.00028 per round."""
    r = parts.get("state", {})
    if "value" not in r:
        reading = "not computed: 'state' is withheld"
        lines.append(f"  {reading}")
    else:
        lo, hi = r["lower95"], r["upper95"]
        reading = ("below it" if hi < RUN9_STATE else "above it" if lo > RUN9_STATE
                   else "contains it")
        lines.append(f"  state 95% [{lo:.5f}, {hi:.5f}] against run 9's exploratory {RUN9_STATE:+.5f}: {reading}")
    metrics["run9"] = {"value": RUN9_STATE, "reading": reading}


def _analyze_mstate(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                    window: int) -> Result:
    """Run 10; analyze calls it when the run has rs-* circuits."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    if len(preps) < 2 or any(sa for sa, _ in preps):
        raise ValueError(f"run 10 needs spam copies in at least two A=|0> preparations, got {preps}")
    present = {s.variant for s in settings if s.mstate}
    missing = [v for v in MSTATE if v not in present]
    if missing:
        raise ValueError(f"run 10 needs every one of {MSTATE}; missing {', '.join(missing)}")
    extra = sorted({s.variant for s in settings} - {"spam", *MSTATE})
    if extra:
        raise ValueError(f"run 10 has no {', '.join(extra)} circuits")
    for v in MSTATE:
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the no-gate ones {preps}")
    ks = sorted({s.rounds for s in settings if s.variant == MSTATE[0]})
    if any(sorted({s.rounds for s in settings if s.variant == v}) != ks for v in MSTATE):
        raise ValueError("the families must have the same k")
    if len(ks) < 2 or any(k < 2 or k % 2 for k in ks):
        raise ValueError(f"run 10 needs at least two even k >= 2, got {ks}")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly; no CX in this run.",
             "Run 10: does reading M add the same joint part with M in |0> as in |1>? A=|0>; M in one state in every "
             "round (|1>: an X on M before round 1); between the barriers A, M and B wait (wait 40 cycles = 800 ns) or "
             "M is read in Z; B gets a fixed echo (X in every even round) and k is even, so B's windows between the barriers "
             "are refocused.",
             "lam = joint flip weight per round: covariance of the mixture of a family's copies (identical circuits), "
             "slope over k, error from the spread between copies (jackknife).",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    metrics: dict = {"triple": [a, m, b], "window": window, "run": "mstate",
                     "preparations": [_prep_key(*p) for p in preps], "families": list(MSTATE)}
    flags: list[str] = []
    blocked: dict[str, list[str]] = {v: [] for v in MSTATE}
    notes: dict[str, list[str]] = {v: [] for v in MSTATE}

    _spam_lines(settings, bits, window, lines, flags)
    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for v in MSTATE:  # every family's copies are one circuit: drift between them blocks every reading
        cur = _family_lines(settings, bits, v, LABELS[v], ks, preps, window, spam_by, True, True, lines, metrics,
                            flags, blocked, notes)
        if cur is not None:
            curves[v] = cur
    _alone_lines(MSTATE, LABELS, curves, blocked, notes, lines, metrics)

    lines.append("Differences of lam (95%, outcome on the printed bounds):")
    parts = _part_lines(CONTRASTS, LABELS, curves, flags, blocked, lines)
    metrics["parts"] = parts
    lines.append(_verdict_mstate(parts, flags))
    metrics["verdict"] = lines[-1]
    metrics.update(flags=flags)

    lines.append("Secondary: 'state' against run 9's exploratory value (description):")
    _run9_line(parts, lines, metrics)
    lines.append("Secondary: B's coherence per round by M's state (description; run 9, exploratory: reading M in |1> "
                 "instead of |0> kept <x_B> higher by +0.016 per round):")
    _xb_lines(settings, bits, ks, lines, metrics)
    lines.append("Secondary: lam given a linear model of M's record (z_A and x_B regressed, per circuit, on its outcomes "
                 "and products of consecutive outcomes; B's echo is fixed, not in the model):")
    for v in ("rs-z0", "rs-z1"):
        if v in curves:
            _record_lines(settings, bits, v, ks, {k: curves[v].shot_se[k] for k in ks}, lines, metrics,
                          label=LABELS[v], echo=False, who="M", memory=False, stuck=False)
    kmax = max(ks)
    lines.append("Secondary: M's record against its state where M is read (description; in |1> a reading off the state "
                 "is a readout error or M relaxed; there is no X on M after round 1, so a relaxed M stays in |0>):")
    for v in ("rs-z0", "rs-z1"):
        _pattern_lines(settings, bits, kmax, lines, metrics, variant=v, label=LABELS[v], key=f"pattern {v}")
    metrics.update(flags=flags)
    return Result(lines, metrics)


__all__ = ["CONTRASTS", "LABELS", "RUN9_STATE", "_analyze_mstate", "_t_sig", "_verdict_mstate"]
