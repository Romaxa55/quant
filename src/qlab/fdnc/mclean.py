"""Run 11 (docs/kalai/run-11.md): run 10's circuits, op for op, named rc-* (rc-w0, rc-w1: M waits in |0>, |1>; rc-z0,
rc-z1: M is read in Z in |0>, |1>), with the verdict on the clean shots: rc-z0 and rc-z1 keep the shots whose record of
M equals M's state at every reading; rc-w0 and rc-w1 have no record and keep every shot. Does reading M add a joint part
while M stays in |1>? The differences are run 10's (state, read0, read1, wait1) on these shots; the next-shot check is
on the slope over k of the next-shot covariance (every shot), not on its level. Every shot of rc-z0 and rc-z1, as run
10 read them, is secondary."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from qlab.fdnc.data import _prep_key
from qlab.fdnc.factorial import _alone_lines, _family_lines, _part_lines, _spam_lines
from qlab.fdnc.mstate import CONTRASTS, _verdict_mstate, _xb_lines
from qlab.fdnc.readout import _pattern_lines
from qlab.fdnc.schemas import MSTATE_CLEAN, Setting
from qlab.fdnc.twirl import Mixture, _family
from qlab.fdnc.witness import Result, _zx

LABELS_CLEAN = {"rc-w0": "M waits in |0>", "rc-w1": "M waits in |1>", "rc-z0": "M read in Z in |0>, clean shots",
                "rc-z1": "M read in Z in |1>, clean shots"}
LABELS_EVERY = {"rc-w0": "M waits in |0>", "rc-w1": "M waits in |1>", "rc-z0": "M read in Z in |0>, every shot",
                "rc-z1": "M read in Z in |1>, every shot"}
CONTRASTS_CLEAN = tuple((key, text, {"rc-" + v[3:]: c for v, c in coef.items()}) for key, text, coef in CONTRASTS)
RUN10_STATE = -0.00012  # run 10's 'state' by its plan (every shot), docs/kalai/run-10.md
RUN10_CLEAN = -0.00020  # run 10, exploratory (scripts/fdnc_run10_explore.py): 'state' on the clean shots


def clean_shots(s: Setting, arr: np.ndarray) -> np.ndarray:
    """rc-z0, rc-z1: the shots whose record of M equals M's state at every reading; every shot elsewhere."""
    if not s.m_read:
        return np.ones(len(arr), dtype=bool)
    return (arr[:, :s.n_mid].astype(np.int8) == s.m_pattern[0]).all(axis=1)


def _share_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], lines: list[str],
                 metrics: dict) -> None:
    """Secondary, description: the share of clean shots per k (mean over circuits)."""
    out: dict[str, dict[int, float]] = {}
    for v in ("rc-z0", "rc-z1"):
        out[v] = {k: float(np.mean([clean_shots(s, arr).mean() for s, arr in zip(settings, bits, strict=True)
                                    if s.variant == v and s.rounds == k])) for k in ks}
        lines.append(f"  {LABELS_CLEAN[v]}: " + "  ".join(f"k={k}: {out[v][k]:.3f}" for k in ks))
    metrics["clean_share"] = out


def _between_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], lines: list[str],
                   metrics: dict) -> None:
    """Secondary, description: the law of total covariance in each circuit of rc-z0 and rc-z1, over the groups "clean"
    and "a reading off M's state": cov/(<z><x>) of every shot, its part inside the groups and between them; means over
    the circuits of a k, errors from their spread."""
    out: dict[str, dict[int, dict[str, float]]] = {}
    for v in ("rc-z0", "rc-z1"):
        out[v] = {}
        for k in ks:
            rows = []
            for s, arr in zip(settings, bits, strict=True):
                if s.variant != v or s.rounds != k:
                    continue
                z, x = _zx(s, arr, "B")
                zb, xb = z.mean(), x.mean()
                norm = zb * xb
                if norm <= 0:
                    continue
                inside = between = 0.0
                for sel in (clean_shots(s, arr), ~clean_shots(s, arr)):
                    if sel.any():
                        p, zs, xs = sel.mean(), z[sel].mean(), x[sel].mean()
                        inside += p * (float(np.mean(z[sel] * x[sel])) - zs * xs)
                        between += p * (zs - zb) * (xs - xb)
                rows.append(((float(np.mean(z * x)) - zb * xb) / norm, inside / norm, between / norm))
            if len(rows) < 2:
                continue
            r = np.array(rows)
            se = r.std(axis=0, ddof=1) / math.sqrt(len(r))
            out[v][k] = {"total": float(r[:, 0].mean()), "inside": float(r[:, 1].mean()),
                         "between": float(r[:, 2].mean()), "between_se": float(se[2]), "circuits": len(r)}
        lines.append(f"  {LABELS_EVERY[v]}: " + "   ".join(
            f"k={k}: {d['total']:+.5f} = inside {d['inside']:+.5f} + between {d['between']:+.5f} +- "
            f"{d['between_se']:.5f}" for k, d in out[v].items()))
    metrics["between"] = out


def _against(value_lo: float, value_hi: float, ref: float) -> str:
    return "below it" if value_hi < ref else "above it" if value_lo > ref else "contains it"


def _analyze_mclean(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                    window: int) -> Result:
    """Run 11; analyze calls it when the run has rc-* circuits."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    if len(preps) < 2 or any(sa for sa, _ in preps):
        raise ValueError(f"run 11 needs spam copies in at least two A=|0> preparations, got {preps}")
    present = {s.variant for s in settings if s.mstate}
    missing = [v for v in MSTATE_CLEAN if v not in present]
    if missing:
        raise ValueError(f"run 11 needs every one of {MSTATE_CLEAN}; missing {', '.join(missing)}")
    extra = sorted({s.variant for s in settings} - {"spam", *MSTATE_CLEAN})
    if extra:
        raise ValueError(f"run 11 has no {', '.join(extra)} circuits")
    for v in MSTATE_CLEAN:
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the no-gate ones {preps}")
    ks = sorted({s.rounds for s in settings if s.variant == MSTATE_CLEAN[0]})
    if any(sorted({s.rounds for s in settings if s.variant == v}) != ks for v in MSTATE_CLEAN):
        raise ValueError("the families must have the same k")
    if len(ks) < 2 or any(k < 2 or k % 2 for k in ks):
        raise ValueError(f"run 11 needs at least two even k >= 2, got {ks}")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly; no CX in this run.",
             "Run 11: run 10's circuits (A=|0>; M in one state in every round, |1> after an X on M before round 1; M "
             "waits 40 cycles = 800 ns or is read in Z; B's fixed echo, X in every even round), the verdict on the "
             "clean shots: M read in Z keeps the shots whose record of M equals its state at every reading; M waiting "
             "has no record and keeps every shot. Does reading M add a joint part while M stays in |1>?",
             "lam = joint flip weight per round: covariance of the mixture of a family's copies (identical circuits), "
             "slope over k, error from the spread between copies (jackknife). Next-shot check: the slope over k of the "
             "next-shot covariance (every shot), not its level.",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    metrics: dict = {"triple": [a, m, b], "window": window, "run": "mclean",
                     "preparations": [_prep_key(*p) for p in preps], "families": list(MSTATE_CLEAN)}
    flags: list[str] = []
    blocked: dict[str, list[str]] = {v: [] for v in MSTATE_CLEAN}
    notes: dict[str, list[str]] = {v: [] for v in MSTATE_CLEAN}

    _spam_lines(settings, bits, window, lines, flags)
    spam_by, _ = _family(settings, bits, "spam", window)
    clean = [arr[clean_shots(s, arr)] for s, arr in zip(settings, bits, strict=True)]
    curves: dict[str, Mixture] = {}
    for v in MSTATE_CLEAN:  # every family's copies are one circuit: drift between them blocks every reading
        cur = _family_lines(settings, clean, v, LABELS_CLEAN[v], ks, preps, window, spam_by, True, True, lines,
                            metrics, flags, blocked, notes, lag_bits=bits, lag_slope=True)
        if cur is not None:
            curves[v] = cur
    _alone_lines(MSTATE_CLEAN, LABELS_CLEAN, curves, blocked, notes, lines, metrics)

    lines.append("Differences of lam on the clean shots (95%, outcome on the printed bounds):")
    parts = _part_lines(CONTRASTS_CLEAN, LABELS_CLEAN, curves, flags, blocked, lines)
    metrics["parts"] = parts
    lines.append(_verdict_mstate(parts, flags))
    metrics["verdict"] = lines[-1]
    metrics.update(flags=flags)

    lines.append("Secondary: share of the clean shots of M read in Z (description):")
    _share_lines(settings, bits, ks, lines, metrics)

    lines.append(f"Secondary: every shot of M read in Z, as run 10 read them (description; run 10's 'state' by its plan "
                 f"{RUN10_STATE:+.5f}, on the clean shots, exploratory, {RUN10_CLEAN:+.5f}):")
    every: dict = {}
    e_flags: list[str] = []
    e_blocked: dict[str, list[str]] = {v: list(blocked[v]) for v in ("rc-w0", "rc-w1")}
    e_notes: dict[str, list[str]] = {}
    e_curves = {v: curves[v] for v in ("rc-w0", "rc-w1") if v in curves}
    for v in ("rc-z0", "rc-z1"):
        e_blocked[v], e_notes[v] = [], []
        cur = _family_lines(settings, bits, v, LABELS_EVERY[v], ks, preps, window, spam_by, True, True, lines, every,
                            e_flags, e_blocked, e_notes, lag_slope=True)
        if cur is not None:
            e_curves[v] = cur
    e_parts = _part_lines(CONTRASTS_CLEAN[:3], LABELS_EVERY, e_curves, e_flags, e_blocked, lines)
    every["parts"] = e_parts
    r = e_parts.get("state", {})
    if "value" in r:
        reading = _against(r["lower95"], r["upper95"], RUN10_STATE)
        lines.append(f"  state (every shot) 95% [{r['lower95']:.5f}, {r['upper95']:.5f}] against run 10's "
                     f"{RUN10_STATE:+.5f}: {reading}")
        every["run10"] = {"value": RUN10_STATE, "reading": reading}
    if e_flags:
        lines.append("  (every-shot reading would carry: " + "; ".join(e_flags) + ")")
    metrics["every_shot"] = every
    r = parts.get("state", {})
    if "value" in r:
        reading = _against(r["lower95"], r["upper95"], RUN10_CLEAN)
        lines.append(f"Secondary: 'state' on the clean shots against run 10's exploratory {RUN10_CLEAN:+.5f} "
                     f"(description): 95% [{r['lower95']:.5f}, {r['upper95']:.5f}], {reading}")
        metrics["run10_clean"] = {"value": RUN10_CLEAN, "reading": reading}

    lines.append("Secondary: covariance of M read in Z inside and between the groups clean / a reading off M's state, "
                 "cov/(<z><x>) per circuit (description):")
    _between_lines(settings, bits, ks, lines, metrics)
    lines.append("Secondary: B's coherence per round by M's state, every shot (description; run 10: read 1-0 "
                 "+0.0117 per round):")
    _xb_lines(settings, bits, ks, lines, metrics, fams=MSTATE_CLEAN, labels=LABELS_EVERY)
    kmax = max(ks)
    lines.append("Secondary: M's record against its state where M is read (description; in |1> a reading off the state "
                 "is a readout error or M relaxed; there is no X on M after round 1, so a relaxed M stays in |0>):")
    for v in ("rc-z0", "rc-z1"):
        _pattern_lines(settings, bits, kmax, lines, metrics, variant=v, label=LABELS_EVERY[v], key=f"pattern {v}")
    metrics.update(flags=flags)
    return Result(lines, metrics)
