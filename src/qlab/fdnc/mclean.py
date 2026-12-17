"""Run 11 (docs/kalai/run-11.md): run 10's circuits, op for op, named rc-* (rc-w0, rc-w1: M waits in |0>, |1>; rc-z0,
rc-z1: M is read in Z in |0>, |1>), with the verdict on the clean shots: rc-z0 and rc-z1 keep the shots whose record of
M equals M's state at every reading; rc-w0 and rc-w1 have no record and keep every shot. Does reading M add a joint part
while M stays in |1>? The differences are run 10's (state, read0, read1, wait1) on these shots; the next-shot check is
on the slope over k of the next-shot covariance (every shot), not on its level. Every shot of rc-z0 and rc-z1, as run
10 read them, is secondary.

Run 12 (docs/kalai/run-12.md): the same circuits named rd-*, the same verdict, but a circuit of rd-z0 or rd-z1 with
fewer than DROP_MIN clean shots is dropped from the clean-shot lam together with its copy of the same number in the
other preparation (the jackknife leaves out a copy number in every preparation at once), instead of blocking its
family; a family with more than DROP_SHARE of its copies dropped at some k is blocked. The secondary lines compare
with run 11."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qlab.fdnc.data import _prep_key
from qlab.fdnc.factorial import PART_SIGMA, _alone_lines, _family_lines, _part_lines, _spam_lines
from qlab.fdnc.fmt import _sigma
from qlab.fdnc.mstate import CONTRASTS, _verdict_mstate, _xb_lines
from qlab.fdnc.readout import _pattern_lines
from qlab.fdnc.schemas import MSTATE_CLEAN, MSTATE_DROP, Setting
from qlab.fdnc.twirl import Mixture, _family
from qlab.fdnc.witness import Result, _zx

LABELS_CLEAN = {"rc-w0": "M waits in |0>", "rc-w1": "M waits in |1>", "rc-z0": "M read in Z in |0>, clean shots",
                "rc-z1": "M read in Z in |1>, clean shots"}
LABELS_EVERY = {"rc-w0": "M waits in |0>", "rc-w1": "M waits in |1>", "rc-z0": "M read in Z in |0>, every shot",
                "rc-z1": "M read in Z in |1>, every shot"}
CONTRASTS_CLEAN = tuple((key, text, {"rc-" + v[3:]: c for v, c in coef.items()}) for key, text, coef in CONTRASTS)
RUN10_STATE = -0.00012  # run 10's 'state' by its plan (every shot), docs/kalai/run-10.md
RUN10_CLEAN = -0.00020  # run 10, exploratory (scripts/fdnc_run10_explore.py): 'state' on the clean shots
CLEAN_MIN = 1000  # fewer clean shots in a circuit of rc-z0 or rc-z1: the family is blocked, not analysed
RUN11_STATE = -0.00009  # run 11's 'state' on every shot (secondary by its plan), docs/kalai/run-11.md
RUN11_CLEAN = -0.00019  # run 11, exploratory (scripts/fdnc_run11_explore.py, the floor removed): 'state' on the clean
#                         shots
DROP_MIN = 100  # run 12: fewer clean shots in a circuit of rd-z0 or rd-z1: the circuit is dropped with its pair
DROP_SHARE = 0.10  # run 12: more than this share of a family's copies dropped at some k: the family is blocked


@dataclass(frozen=True)
class Spec:
    """What differs between run 11 (rc-*) and run 12 (rd-*)."""
    run: int
    fams: tuple[str, str, str, str]  # M waits in |0>, waits in |1>, read in Z in |0>, read in Z in |1>
    header: str
    labels_clean: dict[str, str]
    labels_every: dict[str, str]
    contrasts: tuple
    every_intro: str
    ref_every: float
    ref_every_name: str
    ref_clean: float
    ref_clean_name: str
    xb_intro: str
    drop: bool  # run 12: drop a circuit with few clean shots, not the family

    @property
    def waits(self) -> tuple[str, str]:
        return self.fams[0], self.fams[1]

    @property
    def reads(self) -> tuple[str, str]:
        return self.fams[2], self.fams[3]


def _labels(fams: Sequence[str], clean: bool) -> dict[str, str]:
    w0, w1, z0, z1 = fams
    tail = "clean shots" if clean else "every shot"
    return {w0: "M waits in |0>", w1: "M waits in |1>", z0: f"M read in Z in |0>, {tail}",
            z1: f"M read in Z in |1>, {tail}"}


RUN11 = Spec(
    11, MSTATE_CLEAN,
    "Run 11: run 10's circuits (A=|0>; M in one state in every round, |1> after an X on M before round 1; M "
    "waits 40 cycles = 800 ns or is read in Z; B's fixed echo, X in every even round), the verdict on the "
    "clean shots: M read in Z keeps the shots whose record of M equals its state at every reading; M waiting "
    "has no record and keeps every shot. Does reading M add a joint part while M stays in |1>?",
    LABELS_CLEAN, LABELS_EVERY, CONTRASTS_CLEAN,
    "Secondary: every shot of M read in Z, as run 10 read them (description; run 10's 'state' by its plan "
    f"{RUN10_STATE:+.5f}, on the clean shots, exploratory, {RUN10_CLEAN:+.5f}):",
    RUN10_STATE, "run 10's", RUN10_CLEAN, "run 10's exploratory",
    "Secondary: B's coherence per round by M's state, every shot (description; run 10: read 1-0 +0.0117 per round):",
    False)
RUN12 = Spec(
    12, MSTATE_DROP,
    "Run 12: run 11's circuits again (A=|0>; M in one state in every round, |1> after an X on M before round 1; M "
    "waits 40 cycles = 800 ns or is read in Z; B's fixed echo, X in every even round), the verdict on the clean "
    "shots as in run 11: M read in Z keeps the shots whose record of M equals its state at every reading; M waiting "
    f"has no record and keeps every shot. A circuit of M read in Z with fewer than {DROP_MIN} clean shots is dropped "
    "from the clean-shot lam with its copy of the same number in the other preparation; a family with more than "
    f"{DROP_SHARE:.0%} of its copies dropped at some k is blocked. Does reading M add a joint part while M stays in "
    "|1>?",
    _labels(MSTATE_DROP, True), _labels(MSTATE_DROP, False),
    tuple((key, text, {"rd-" + v[3:]: c for v, c in coef.items()}) for key, text, coef in CONTRASTS),
    "Secondary: every shot of M read in Z (description; run 11's 'state' on every shot "
    f"{RUN11_STATE:+.5f}, on the clean shots, exploratory with the floor removed, {RUN11_CLEAN:+.5f}):",
    RUN11_STATE, "run 11's", RUN11_CLEAN, "run 11's exploratory",
    "Secondary: B's coherence per round by M's state, every shot (description; run 11: read 1-0 +0.0085 per round):",
    True)


def clean_shots(s: Setting, arr: np.ndarray) -> np.ndarray:
    """rc-z0, rc-z1: the shots whose record of M equals M's state at every reading; every shot elsewhere."""
    if not s.m_read:
        return np.ones(len(arr), dtype=bool)
    return (arr[:, :s.n_mid].astype(np.int8) == np.array(s.m_pattern, dtype=np.int8)).all(axis=1)


def _share_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], lines: list[str],
                 metrics: dict, spec: Spec = RUN11) -> None:
    """Secondary, description: the share of clean shots per k (mean over circuits)."""
    out: dict[str, dict[int, float]] = {}
    for v in spec.reads:
        out[v] = {k: float(np.mean([clean_shots(s, arr).mean() for s, arr in zip(settings, bits, strict=True)
                                    if s.variant == v and s.rounds == k])) for k in ks}
        lines.append(f"  {spec.labels_clean[v]}: " + "  ".join(f"k={k}: {out[v][k]:.3f}" for k in ks))
    metrics["clean_share"] = out


def _between_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], lines: list[str],
                   metrics: dict, spec: Spec = RUN11) -> None:
    """Secondary, description: the law of total covariance in each circuit of rc-z0 and rc-z1, over the groups "clean"
    and "a reading off M's state": cov/(<z><x>) of every shot, its part inside the groups and between them; means over
    the circuits of a k, errors from their spread."""
    out: dict[str, dict[int, dict[str, float]]] = {}
    for v in spec.reads:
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
                cl = clean_shots(s, arr)
                if not cl.any() or cl.all():
                    continue
                for sel in (cl, ~cl):
                    p, zs, xs = sel.mean(), z[sel].mean(), x[sel].mean()
                    inside += p * (float(np.mean(z[sel] * x[sel])) - zs * xs)
                    between += p * (zs - zb) * (xs - xb)
                rows.append(((float(np.mean(z * x)) - zb * xb) / norm, inside / norm, between / norm,
                             float(z[cl].mean() - z[~cl].mean()), float(x[cl].mean() - x[~cl].mean())))
            if len(rows) < 2:
                continue
            r = np.array(rows)
            se = r.std(axis=0, ddof=1) / math.sqrt(len(r))
            out[v][k] = {"total": float(r[:, 0].mean()), "inside": float(r[:, 1].mean()),
                         "between": float(r[:, 2].mean()), "between_se": float(se[2]),
                         "dz": float(r[:, 3].mean()), "dz_se": float(se[3]), "dx": float(r[:, 4].mean()),
                         "dx_se": float(se[4]), "circuits": len(r)}
        lines.append(f"  {spec.labels_every[v]}: " + "   ".join(
            f"k={k}: {d['total']:+.5f} = inside {d['inside']:+.5f} + between {d['between']:+.5f} +- "
            f"{d['between_se']:.5f}" for k, d in out[v].items()))
        lines.append("    clean less off: <z_A> " + "  ".join(f"k={k}: {d['dz']:+.5f} +- {d['dz_se']:.5f}"
                                                         for k, d in out[v].items())
                     + "   <x_B> " + "  ".join(f"k={k}: {d['dx']:+.4f} +- {d['dx_se']:.4f}"
                                             for k, d in out[v].items()))
    metrics["between"] = out


def _event_check(e_parts: dict[str, dict]) -> str:
    """The plan's reading against an event that reading starts, which drops an excited M to |0> and flips A and B
    (seen in M's record only in |1>): then every shot of rc-z1 gives as much as every shot of rc-z0, 'state' ~ 0."""
    r = e_parts.get("state", {})
    if "value" not in r or not math.isfinite(r.get("sigma", math.nan)):
        return "not read: 'state' on every shot is withheld or has no finite sigma"
    if r["sigma"] <= -PART_SIGMA:
        return (f"'state' on every shot {_sigma(r['sigma'], '+')} sigma (needs <= -{PART_SIGMA:g}): an event seen "
                "only in |1> does not explain the clean-shot reading alone")
    if r["lower95"] <= 0 <= r["upper95"]:
        return (f"'state' on every shot {_sigma(r['sigma'], '+')} sigma, its 95% interval contains 0: an event seen "
                "only in |1> could explain the clean-shot reading")
    return f"'state' on every shot {_sigma(r['sigma'], '+')} sigma: in between, no reading"


def _models_line(settings: Sequence[Setting], bits: Sequence[np.ndarray], ks: Sequence[int], parts: dict[str, dict],
                 e_parts: dict[str, dict], lines: list[str], every: dict, spec: Spec = RUN11) -> None:
    """Secondary, description: read1 on every shot against two models. Only readings in |0> add, per reading: read1
    on every shot ~ s x read0 on the clean shots, s = slope over k of the mean number of readings off M's state per
    shot of rc-z1 (relaxed M read in |0>). An event seen only in |1>: read1 on every shot ~ read0 on every shot."""
    z1 = spec.fams[3]
    n_off = []
    for k in ks:
        per = [float((arr[:, :s.n_mid].astype(np.int8) != np.array(s.m_pattern, dtype=np.int8)).sum(axis=1).mean())
               for s, arr in zip(settings, bits, strict=True) if s.variant == z1 and s.rounds == k]
        n_off.append(float(np.mean(per)))
    slope = float(np.polyfit(np.array(ks, dtype=float), np.array(n_off), 1)[0])
    obs, r0c, r0e = e_parts.get("read1", {}), parts.get("read0", {}), e_parts.get("read0", {})
    every["models"] = {"off_per_shot": dict(zip(ks, n_off, strict=True)), "s": slope}
    if not all("value" in r for r in (obs, r0c, r0e)):
        lines.append(f"  models of read1 on every shot: not computed (a difference is withheld); s = {slope:.3f}")
        return
    pred_h, pred_e = slope * r0c["value"], r0e["value"]
    every["models"].update(observed=obs["value"], observed_se=obs["se"], only_in_0=pred_h, event=pred_e)
    lines.append(f"  read1 on every shot {obs['value']:+.5f} +- {obs['se']:.5f} (1 sigma); if only readings in |0> "
                 "add, "
                 f"per reading: s x read0 (clean) = {slope:.3f} x {r0c['value']:+.5f} = {pred_h:+.5f}; if an event "
                 f"seen only in |1>: read0 (every shot) = {pred_e:+.5f} (s: readings off M's state per shot of {z1}, "
                 "slope over k; " + ", ".join(f"k={k}: {n:.3f}" for k, n in zip(ks, n_off, strict=True)) + ")")


def _against(value_lo: float, value_hi: float, ref: float) -> str:
    return "below it" if value_hi < ref else "above it" if value_lo > ref else "contains it"


def _drops(settings: Sequence[Setting], clean: Sequence[np.ndarray], v: str, ks: Sequence[int]
           ) -> tuple[set[tuple[int, int]], dict[int, float], list[str]]:
    """Run 12: the copies (k, number) of family v dropped from the clean-shot lam (a circuit with fewer than DROP_MIN
    clean shots, in any preparation), the share dropped per k, and a description of each."""
    low = sorted((s.rounds, s.instance, _prep_key(s.sa, s.sb), len(c)) for s, c in zip(settings, clean, strict=True)
                 if s.variant == v and len(c) < DROP_MIN)
    dropped = {(k, n) for k, n, _, _ in low}
    copies = {k: len({s.instance for s in settings if s.variant == v and s.rounds == k}) for k in ks}
    share = {k: len({n for kk, n in dropped if kk == k}) / copies[k] for k in ks}
    return dropped, share, [f"k={k} t{n} ({c} in {prep})" for k, n, prep, c in low]


def _analyze_mclean(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                    window: int) -> Result:
    """Runs 11 and 12; analyze calls it when the run has rc-* or rd-* circuits."""
    spec = RUN12 if any(s.variant in MSTATE_DROP for s in settings) else RUN11
    fams = spec.fams
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    if len(preps) < 2 or any(sa for sa, _ in preps):
        raise ValueError(f"run {spec.run} needs spam copies in at least two A=|0> preparations, got {preps}")
    present = {s.variant for s in settings if s.mstate}
    missing = [v for v in fams if v not in present]
    if missing:
        raise ValueError(f"run {spec.run} needs every one of {fams}; missing {', '.join(missing)}")
    extra = sorted({s.variant for s in settings} - {"spam", *fams})
    if extra:
        raise ValueError(f"run {spec.run} has no {', '.join(extra)} circuits")
    for v in fams:
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the no-gate ones {preps}")
    ks = sorted({s.rounds for s in settings if s.variant == fams[0]})
    if any(sorted({s.rounds for s in settings if s.variant == v}) != ks for v in fams):
        raise ValueError("the families must have the same k")
    if len(ks) < 2 or any(k < 2 or k % 2 for k in ks):
        raise ValueError(f"run {spec.run} needs at least two even k >= 2, got {ks}")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly; no CX in this run.",
             spec.header,
             "lam = joint flip weight per round: covariance of the mixture of a family's copies (identical circuits), "
             "slope over k, error from the spread between copies (jackknife). Next-shot check: the slope over k of the "
             "next-shot covariance (every shot), not its level.",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    metrics: dict = {"triple": [a, m, b], "window": window, "run": "mclean",
                     "preparations": [_prep_key(*p) for p in preps], "families": list(fams)}
    flags: list[str] = []
    blocked: dict[str, list[str]] = {v: [] for v in fams}
    notes: dict[str, list[str]] = {v: [] for v in fams}
    labels, labels_e = spec.labels_clean, spec.labels_every

    _spam_lines(settings, bits, window, lines, flags)
    spam_by, _ = _family(settings, bits, "spam", window)
    clean = [arr[clean_shots(s, arr)] for s, arr in zip(settings, bits, strict=True)]
    curves: dict[str, Mixture] = {}
    if spec.drop:
        metrics["dropped"] = {}
    for v in fams:  # every family's copies are one circuit: drift between them blocks every reading
        use_s, use_c, use_b = settings, clean, bits
        if spec.drop and v in spec.reads:
            dropped, share, desc = _drops(settings, clean, v, ks)
            metrics["dropped"][v] = {"copies": desc, "share": share}
            lines.append(f"{labels[v]} ({v}): copies dropped (a circuit with fewer than {DROP_MIN} clean shots, with "
                         "its pair): " + (", ".join(desc) if desc else "none") + "; share per k: "
                         + "  ".join(f"k={k}: {share[k]:.3f}" for k in ks))
            worst = max(ks, key=lambda k: share[k])
            if share[worst] > DROP_SHARE:
                n_k = len({n for kk, n in dropped if kk == worst})
                n_all = len({s.instance for s in settings if s.variant == v and s.rounds == worst})
                why = f"{n_k} of {n_all} copies ({share[worst]:.1%}) dropped at k={worst} (more than {DROP_SHARE:.0%})"
                blocked[v].append(why)
                lines.append(f"{labels[v]} ({v}): not analysed, {why}")
                continue
            keep = [not (s.variant == v and (s.rounds, s.instance) in dropped) for s in settings]
            use_s = [s for s, k in zip(settings, keep, strict=True) if k]
            use_c = [c for c, k in zip(clean, keep, strict=True) if k]
            use_b = [x for x, k in zip(bits, keep, strict=True) if k]
        elif not spec.drop:
            fewest = min(len(c) for s, c in zip(settings, clean, strict=True) if s.variant == v)
            if fewest < CLEAN_MIN:
                blocked[v].append(f"a circuit has only {fewest} clean shots (needs {CLEAN_MIN})")
                lines.append(f"{labels[v]} ({v}): not analysed, a circuit has only {fewest} clean shots")
                continue
        cur = _family_lines(use_s, use_c, v, labels[v], ks, preps, window, spam_by, True, True, lines,
                            metrics, flags, blocked, notes, lag_bits=use_b, lag_slope=True)
        if cur is not None:
            curves[v] = cur
    _alone_lines(fams, labels, curves, blocked, notes, lines, metrics)

    lines.append("Differences of lam on the clean shots (95%, outcome on the printed bounds):")
    parts = _part_lines(spec.contrasts, labels, curves, flags, blocked, lines)
    metrics["parts"] = parts
    lines.append(_verdict_mstate(parts, flags))
    metrics["verdict"] = lines[-1]
    metrics.update(flags=flags)

    lines.append("Secondary: share of the clean shots of M read in Z (description):")
    _share_lines(settings, bits, ks, lines, metrics, spec)

    lines.append(spec.every_intro)
    every: dict = {}
    e_flags: list[str] = []
    e_blocked: dict[str, list[str]] = {v: list(blocked[v]) for v in spec.waits}
    e_notes: dict[str, list[str]] = {}
    e_curves = {v: curves[v] for v in spec.waits if v in curves}
    for v in spec.reads:
        e_blocked[v], e_notes[v] = [], []
        cur = _family_lines(settings, bits, v, labels_e[v], ks, preps, window, spam_by, True, True, lines, every,
                            e_flags, e_blocked, e_notes, lag_slope=True)
        if cur is not None:
            e_curves[v] = cur
    e_parts = _part_lines(spec.contrasts[:3], labels_e, e_curves, flags + e_flags, e_blocked, lines)
    every["parts"] = e_parts
    r = e_parts.get("state", {})
    if "value" in r:
        reading = _against(r["lower95"], r["upper95"], spec.ref_every)
        lines.append(f"  state (every shot) 95% [{r['lower95']:.5f}, {r['upper95']:.5f}] against {spec.ref_every_name} "
                     f"{spec.ref_every:+.5f}: {reading}")
    else:
        reading = "not computed: 'state' on every shot is withheld"
        lines.append(f"  state (every shot): {reading}")
    every[f"run{spec.run - 1}"] = {"value": spec.ref_every, "reading": reading}
    if flags or e_flags:
        lines.append("  (every-shot reading carries: " + "; ".join(flags + e_flags) + ")")
    _models_line(settings, bits, ks, parts, e_parts, lines, every, spec)
    every["event_check"] = _event_check(e_parts)
    lines.append(f"Event check (the plan's second condition for 'confirmed' with STATE-DEPENDENT; every shot): "
                 f"{every['event_check']}")
    metrics["every_shot"] = every
    r = parts.get("state", {})
    if "value" in r:
        reading = _against(r["lower95"], r["upper95"], spec.ref_clean)
        lines.append(f"Secondary: 'state' on the clean shots against {spec.ref_clean_name} {spec.ref_clean:+.5f} "
                     f"(description): 95% [{r['lower95']:.5f}, {r['upper95']:.5f}], {reading}")
        metrics[f"run{spec.run - 1}_clean"] = {"value": spec.ref_clean, "reading": reading}

    lines.append("Secondary: covariance of M read in Z inside and between the groups clean / a reading off M's state, "
                 "cov/(<z><x>) per circuit (description):")
    _between_lines(settings, bits, ks, lines, metrics, spec)
    lines.append(spec.xb_intro)
    _xb_lines(settings, bits, ks, lines, metrics, fams=fams, labels=labels_e)
    kmax = max(ks)
    lines.append("Secondary: M's record against its state where M is read (description; in |1> a reading off the state "
                 "is a readout error or M relaxed; there is no X on M after round 1, so a relaxed M stays in |0>):")
    for v in spec.reads:
        _pattern_lines(settings, bits, kmax, lines, metrics, variant=v, label=labels_e[v], key=f"pattern {v}")
    metrics.update(flags=flags)
    return Result(lines, metrics)
