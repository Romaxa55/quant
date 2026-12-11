"""E's clock: does the time E waits in |+> before CX(Q,E) switch the GHZ coherence on and off? (docs/everett-clock.md)

The coherence ladder (docs/everett-ladder.md) found that E, put in |+> in the first layer, has turned by beta ~ 90 deg
when CX(Q,E) comes, so CX records the branch: over all shots the coherence of Q,F,R is multiplied by |cos beta|, each
half split by E's Z outcome keeps it, the halves' phases 2 beta apart. What turns E it could not say. Here E gets its H
n cycles (20 ns each) before the GHZ part of step 3e starts; Q,F,R wait in |0> meanwhile, so their part is the same
for every n. If E turns in idle at its own frequency, beta(n) = beta(0) + 360 f n * 20 ns and the coherence over all
shots switches on and off as |cos beta(n)|, while the halves keep it at every n.

Each n has three kinds of circuits, run side by side (one group of batches, groups in a fixed random order):
  clock     E's prefix, H(Q), CX(Q,F), CX(F,R), CX(Q,E); Q,F,R read at 7 phases and in Z, E in Z: step 3e's reading
  ramsey    the same up to CX(Q,E), which is left out: E read in X and in Y, beta(n) at the moment CX(Q,E) would act
  alone     E's prefix only (R gets the same prefix: a check that the waits run), then E and R read in X and Y: E's
            own turn with Q, F and E's neighbours in |0>, its idle frequency
and once: the clock with E put in |+> just before CX(Q,E) (late: E has no time to turn) and the readout of all roles.

With E's Bloch vector at angle beta and length L, CX(Q,E) multiplies the coherence over all shots by L cos beta and
each half's by L, so their ratio is |cos beta| whatever L is. A ZZ coupling of E and Q while Q is in superposition
turns E by beta +- zeta in the two branches: the ratio is |cos beta| with beta the mean, and the ramsey vector, an
average over Q's branches, is shorter than alone's by |cos zeta|. So ramsey's angle predicts the clock with nothing
fitted, up to a constant (the ramsey readout and CX(Q,E) need not act on E in the very same slot).
"""

from __future__ import annotations

import cmath
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from qlab import ladder as LD
from qlab import phone as P

SHOTS = 8192
STEP = 4  # cycles of 20 ns between delays
LONGEST = 64  # the longest delay, 1.28 us; E's prefix lasts LONGEST cycles (+ its H) in every circuit
DELAYS = tuple(range(0, LONGEST + 1, STEP))
SEED = 2026  # the order of the delay groups
BATCH = 4  # circuits per QI batch: each delay group is 12 circuits, three whole batches
STEP3E = LD.STEPS["3e"]  # roles Q, F, R with E: read like step 3e
SIGN = 1  # theta(E=1) - theta(E=0) = 2 SIGN beta: fixed by the simulation in tests/test_clock.py

TURN_MIN = 45.0  # deg: E must turn at least this much over the delays for the clock to be tested
RATE_TOL = 0.05  # the halves' phase and the ramsey angle move at one rate: within 3 errors or 5% of the rate
UNWRAP_MAX = 120.0  # deg between neighbouring delays: more and the unwrapping is unreliable
LINE_RMS = 10.0  # deg about the line: more is printed as not straight (drift between groups); it blocks nothing
LEN_ALONE = 0.5  # alone's vector at least this long at every delay
LEN_RAMSEY = 0.3  # ramsey's vector at least this long at every delay
E_SHARE = (0.2, 0.8)  # share of E = 1 in every clock circuit (E on the equator, then CX): q0's readout works
READOUT_MAX = 0.1  # each role's P(1|0) and P(0|1)
LEN_MAX = 1.1  # a Bloch vector longer than this: its X or Y readout is broken (e.g. a stuck qubit in one batch)
BATCHES = 55  # 218 circuits in batches of 4: a resumed run may split a delay group in time
Z_THREE = 3.0
R_TURN_MIN = 30.0  # deg over LONGEST cycles: R (q6, idle ~ -147 kHz, ~ -68 deg) shows the single-qubit waits run
CONTROL = "R"  # given E's prefix in the alone circuits and read in the same axis: not coupled to E (q0)


def rules() -> dict:
    return {"delays": list(DELAYS), "longest": LONGEST, "seed": SEED, "batch": BATCH, "sign": SIGN,
            "turn_min": TURN_MIN, "rate_tol": RATE_TOL, "unwrap_max": UNWRAP_MAX, "line_rms": LINE_RMS,
            "len_alone": LEN_ALONE, "len_ramsey": LEN_RAMSEY, "e_share": list(E_SHARE), "readout_max": READOUT_MAX,
            "hide": LD.HIDE, "keep": LD.KEEP, "z95": P.Z95, "shown_errors": P.RAYLEIGH_5SIGMA, "phases": P.PHASES,
            "z_three": Z_THREE, "r_turn_min": R_TURN_MIN, "control": CONTROL, "len_max": LEN_MAX}


def _tag(n: int | None) -> str:
    return "late" if n is None else f"n{n}"


def _prefix(qc: QuantumCircuit, q: dict[str, int], n: int | None, ghz: bool, roles: Sequence[str] = ("E",)) -> None:
    """Each of roles (E, and R in the alone circuits) waits LONGEST - n cycles in |0>, gets H and waits n cycles in |+>
    (n None: LONGEST cycles in |0>, no H); then, if ghz, H(Q), CX(Q,F), CX(F,R) as in step 3e, each behind a barrier."""
    for r in roles:
        e = q[r]
        if n is None:
            qc.delay(LONGEST, e, unit="dt")
        else:
            if LONGEST - n:
                qc.delay(LONGEST - n, e, unit="dt")
            qc.h(e)
            if n:
                qc.delay(n, e, unit="dt")
    qc.barrier()
    if ghz:
        qc.h(q["Q"])
        qc.barrier()
        qc.cx(q["Q"], q["F"])
        qc.barrier()
        qc.cx(q["F"], q["R"])
        qc.barrier()


def _measure(qc: QuantumCircuit, q: dict[str, int]) -> QuantumCircuit:
    qc.barrier()
    for i, r in enumerate(LD.ROLES):
        qc.measure(q[r], i)
    return qc


def circuit(n: int | None, layout: Sequence[int] = P.DEFAULT_LAYOUT, phi: float | None = None) -> QuantumCircuit:
    """The clock at delay n (None: E put in |+> just before CX(Q,E)); phi None: Z basis, else Q,F,R at phi."""
    if n is not None and n not in DELAYS:
        raise ValueError(f"delay {n} is not one of {DELAYS}")
    q = P.check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, len(LD.ROLES),
                        name=f"clock-{_tag(n)}-" + ("z" if phi is None else f"p{round(math.degrees(phi))}"))
    _prefix(qc, q, n, ghz=True)
    if n is None:
        qc.h(q["E"])
    qc.cx(q["Q"], q["E"])
    qc.barrier()
    if phi is not None:
        for r in STEP3E.roles:
            qc.rz(-phi, q[r])  # rz(-a) then h measures cos(a) X + sin(a) Y
            qc.h(q[r])
    return _measure(qc, q)


def ramsey(n: int, axis: str, ghz: bool, layout: Sequence[int] = P.DEFAULT_LAYOUT) -> QuantumCircuit:
    """E's Bloch vector at delay n, read in X or Y: where CX(Q,E) would act (ghz) or right after the prefix (alone).
    In the alone circuits R gets the same prefix and readout: its known idle turn shows the waits are run."""
    if n not in DELAYS or axis not in ("x", "y"):
        raise ValueError(f"no ramsey circuit for delay {n!r}, axis {axis!r}")
    q = P.check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, len(LD.ROLES), name=f"clock-{'ramsey' if ghz else 'alone'}-{_tag(n)}-{axis}")
    roles = ("E",) if ghz else ("E", CONTROL)
    _prefix(qc, q, n, ghz=ghz, roles=roles)
    for r in roles:
        if axis == "y":
            qc.rz(-math.pi / 2, q[r])
        qc.h(q[r])
    return _measure(qc, q)


def readout_circuit(layout: Sequence[int], ones: bool) -> QuantumCircuit:
    qc = LD.readout_circuit(layout, ones)
    qc.name = f"clock-readout-{int(ones)}"
    return qc


def group(n: int, layout: Sequence[int] = P.DEFAULT_LAYOUT) -> list[QuantumCircuit]:
    """The 12 circuits of delay n, three batches of 4: clock (Z and 3 phases), the four E readings (ramsey X, Y and
    alone X, Y: at the mean time of the clock circuits), clock (4 phases)."""
    clock = [circuit(n, layout)] + [circuit(n, layout, phi) for phi in P.phases()]
    reads = [ramsey(n, "x", True, layout), ramsey(n, "y", True, layout), ramsey(n, "x", False, layout),
             ramsey(n, "y", False, layout)]
    return [*clock[:4], *reads, *clock[4:]]


def order() -> list[int]:
    out = list(DELAYS)
    random.Random(SEED).shuffle(out)
    return out


def plan(layout: Sequence[int] = P.DEFAULT_LAYOUT) -> list[QuantumCircuit]:
    """Readout and the late clock first (12 circuits), the delay groups in a fixed random order, the readout again."""
    first = [readout_circuit(layout, False), readout_circuit(layout, True)]
    first += [circuit(None, layout)] + [circuit(None, layout, phi) for phi in P.phases()]
    first += [readout_circuit(layout, False), readout_circuit(layout, True)]
    first[-2].name, first[-1].name = "clock-readout-0b", "clock-readout-1b"
    out = first
    for n in order():
        out += group(n, layout)
    last = [readout_circuit(layout, False), readout_circuit(layout, True)]
    last[0].name, last[1].name = "clock-readout-0c", "clock-readout-1c"
    return out + last


def _share(counts: dict[str, int], bit: int = LD.E_BIT) -> float:
    n = sum(counts.values())
    return sum(v for k, v in counts.items() if LD.bits(k)[bit]) / n



@dataclass
class Vector:
    """A qubit's Bloch vector in the X-Y plane from its X and Y circuits, corrected for its readout."""
    x: float
    y: float
    se_x: float
    se_y: float

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def angle(self) -> float:
        return math.degrees(math.atan2(self.y, self.x))

    @property
    def angle_se(self) -> float:
        r2 = self.x ** 2 + self.y ** 2
        if r2 == 0:
            return math.inf
        return math.degrees(math.sqrt((self.y * self.se_x) ** 2 + (self.x * self.se_y) ** 2) / r2)


def vector(cx: dict[str, int], cy: dict[str, int], p10: float, p01: float, bit: int = LD.E_BIT) -> Vector:
    """<X> and <Y> of the qubit read on classical bit `bit` (E by default): measured m = (1 - p10 - p01) t +
    (p01 - p10), t the true value."""
    out = []
    for c in (cx, cy):
        shots = sum(c.values())
        m = 1 - 2 * _share(c, bit)
        k = 1 - p10 - p01
        out.append(((m - (p01 - p10)) / k, math.sqrt(max(1 - m * m, 1 / shots) / shots) / k))
    return Vector(out[0][0], out[1][0], out[0][1], out[1][1])


def unwrap(deg: Sequence[float], period: float = 360.0) -> list[float]:
    """Each value moved by whole periods to lie nearest the previous one."""
    out: list[float] = []
    for d in deg:
        if not out:
            out.append(float(d))
        else:
            out.append(out[-1] + ((d - out[-1] + period / 2) % period - period / 2))
    return out


def line(x: Sequence[float], y: Sequence[float], se: Sequence[float]) -> tuple[float, float, float, float]:
    """Weighted straight line: (intercept, slope, slope error, RMS of the residuals). The slope's error is the
    larger of the one from the points' errors and the one from their scatter about the line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = 1 / np.maximum(np.asarray(se, float), 1e-9) ** 2
    a = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(a.T @ (a * w[:, None]))
    b = cov @ (a.T @ (w * y))
    res = y - a @ b
    dof = max(len(x) - 2, 1)
    scale = max(1.0, float((w * res ** 2).sum()) / dof)
    return float(b[0]), float(b[1]), float(math.sqrt(cov[1, 1] * scale)), float(math.sqrt((res ** 2).mean()))


def _counts_by_name(names: Sequence[str], counts: Sequence[dict[str, int]]) -> dict[str, dict[str, int]]:
    if len(names) != len(counts) or len(set(names)) != len(names):
        raise ValueError("names and counts do not match one to one")
    return dict(zip(names, counts, strict=True))


def _readout(by: dict[str, dict[str, int]]) -> tuple[list[tuple[float, float]], dict[str, list[tuple[float, float]]]]:
    """Each role's (P(1|0), P(0|1)) pooled over the three readout pairs, and each pair's own."""
    pairs = {s: LD.readout_flips(by[f"clock-readout-0{s}"], by[f"clock-readout-1{s}"]) for s in ("", "b", "c")}
    zero = {}
    one = {}
    for s in ("", "b", "c"):
        for k, v in by[f"clock-readout-0{s}"].items():
            zero[k] = zero.get(k, 0) + v
        for k, v in by[f"clock-readout-1{s}"].items():
            one[k] = one.get(k, 0) + v
    return LD.readout_flips(zero, one), pairs


def _clock_result(by: dict[str, dict[str, int]], n: int | None) -> LD.Result:
    tag = _tag(n)
    z = by[f"clock-{tag}-z"]
    par = [by[f"clock-{tag}-p{round(math.degrees(phi))}"] for phi in P.phases()]
    return LD.step_result(STEP3E, z, par)


def _wrap(d: float) -> float:
    return (d + 180) % 360 - 180


def _turn(vecs: dict[int, Vector], ns: Sequence[int]) -> dict:
    """The unwrapped angles of a qubit's vector over the delays and the straight line through them."""
    ang = unwrap([vecs[n].angle for n in ns])
    a0, b, b_se, rms = line(ns, ang, [vecs[n].angle_se for n in ns])
    return {"unwrapped": ang, "intercept": a0, "rate": b, "rate_se": b_se, "rms": rms,
            "max_step": max(abs(y - x) for x, y in zip(ang, ang[1:])), "shortest": min(vecs[n].length for n in ns),
            "f_khz": b / (360 * 20e-9) / 1e3, "f_se_khz": b_se / (360 * 20e-9) / 1e3}


def analyze_counts(names: Sequence[str], counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    by = _counts_by_name(names, counts)
    expected = {qc.name for qc in plan()}
    if set(by) != expected:
        missing, extra = sorted(expected - set(by)), sorted(set(by) - expected)
        raise ValueError(f"not the clock's plan: missing {missing[:4]}, extra {extra[:4]}")
    flips, pairs = _readout(by)
    e_bit, r_bit = LD.E_BIT, LD.ROLES.index(CONTROL)
    p10, p01 = flips[e_bit]
    if max(p10, p01) > READOUT_MAX:  # no correction from a broken readout; the flag below blocks the verdict
        p10 = p01 = 0.0
    r10, r01 = flips[r_bit]
    if max(r10, r01) > READOUT_MAX:  # the same for R: its readout flag below blocks the verdict
        r10 = r01 = 0.0
    ns = list(DELAYS)
    res = {n: _clock_result(by, n) for n in ns}
    late = _clock_result(by, None)
    ram = {n: vector(by[f"clock-ramsey-n{n}-x"], by[f"clock-ramsey-n{n}-y"], p10, p01) for n in ns}
    alone = {n: vector(by[f"clock-alone-n{n}-x"], by[f"clock-alone-n{n}-y"], p10, p01) for n in ns}
    ctl = {n: vector(by[f"clock-alone-n{n}-x"], by[f"clock-alone-n{n}-y"], r10, r01, bit=r_bit) for n in ns}
    verdicts = {n: LD.e_verdict(res[n]) for n in ns}
    flags: list[str] = []
    lines = ["E's clock: E gets its H n cycles (20 ns) before step 3e's GHZ part; |c| of Q,F,R over all shots and in "
             "the halves split by E's Z outcome; E's Bloch vector where CX(Q,E) would act (ramsey) and with no GHZ "
             f"part (alone, with {CONTROL} given the same prefix as a check that the waits run)"]
    metrics: dict = {"rules": rules(), "delays": {}}

    # flags: E's readout, the readout of the roles read, the waits themselves
    shares = [(name, _share(by[name])) for name in by if name.startswith(("clock-n", "clock-late"))]
    bad = [(name, v) for name, v in shares if not E_SHARE[0] <= v <= E_SHARE[1]]
    if bad:
        flags.append(f"E's readout: share of E = 1 outside {list(E_SHARE)} in {len(bad)} clock circuits, e.g. "
                     f"{bad[0][0]} {bad[0][1]:.3f}: q0's readout may have broken (docs/tuna9-notes.md)")
    read = (*STEP3E.roles, "E")  # the roles the analysis reads (R also as the waits' check); A, M, P only wait in |0>
    worst = max((max(flips[LD.ROLES.index(r)]), r) for r in read)
    if worst[0] > READOUT_MAX:
        flags.append(f"readout: {worst[1]}'s P(1|0) or P(0|1) is {worst[0]:.3f} > {READOUT_MAX} (pooled over three "
                     "pairs)")
    for tag, fl in pairs.items():
        e10, e01 = fl[e_bit]
        if max(e10, e01) > READOUT_MAX:
            flags.append(f"E's readout in pair '{tag or 'a'}': P(1|0) {e10:.3f}, P(0|1) {e01:.3f} > {READOUT_MAX}")
    control = _turn(ctl, ns)
    moved_r = abs(control["rate"]) * LONGEST
    lines.append(f"Waits: {CONTROL} (q{P.DEFAULT_LAYOUT[P.ROLES.index(CONTROL)]} in the default layout), given E's "
                 f"prefix in the alone circuits, turns {control['rate']:+.3f} +- {control['rate_se']:.3f} deg per "
                 f"cycle = {control['f_khz']:+.0f} +- {control['f_se_khz']:.0f} kHz, {moved_r:.0f} deg over {LONGEST} "
                 f"cycles, RMS {control['rms']:.1f} deg, shortest vector {control['shortest']:.3f}")
    why_r = []  # written as "not ok" so that a NaN fails too
    if not moved_r >= R_TURN_MIN:
        why_r.append(f"turns {moved_r:.0f} deg over {LONGEST} cycles (< {R_TURN_MIN:.0f})")
    if not abs(control["rate"]) > Z_THREE * control["rate_se"]:
        why_r.append("its rate is within 3 errors of zero")
    if not control["shortest"] >= LEN_ALONE:
        why_r.append(f"vector {control['shortest']:.3f} (< {LEN_ALONE})")
    if not control["max_step"] <= UNWRAP_MAX:
        why_r.append(f"a step of {control['max_step']:.0f} deg between neighbouring delays (> {UNWRAP_MAX:.0f})")
    if why_r:
        flags.append(f"waits: {CONTROL} " + "; ".join(why_r) + ": the single-qubit waits are not shown to run, and "
                     "a still E could not be told from skipped ones")
    longest = max((v.length, f"{key} n={n}") for key, vecs in (("ramsey", ram), ("alone", alone), (CONTROL, ctl))
                  for n, v in vecs.items())
    if longest[0] > LEN_MAX:
        flags.append(f"vector length: {longest[1]} is {longest[0]:.2f} long (> {LEN_MAX}): an X or Y readout is broken")
    metrics["control"] = control

    for n in ns:
        r, v, a = res[n], ram[n], alone[n]
        keep, keep_se = r.split
        d, d_se = r.dtheta
        ratio = abs(r.all.c) / keep if keep else math.nan
        lines.append(f"  n={n:2d} ({n * 20:4d} ns): |c| all {abs(r.all.c):.4f} +- {r.all.se:.4f}, halves {keep:.4f} +- "
                     f"{keep_se:.4f}, all/halves {ratio:.3f}, theta(E=1) - theta(E=0) {d:+.1f} +- {d_se:.1f} deg; "
                     f"ramsey {v.angle:+.1f} +- {v.angle_se:.1f} deg, length {v.length:.3f}, |cos| "
                     f"{abs(math.cos(math.radians(v.angle))):.3f}; alone {a.angle:+.1f} +- {a.angle_se:.1f} deg, length "
                     f"{a.length:.3f}; {verdicts[n].split(':')[0]}")
        metrics["delays"][n] = {"all_abs": abs(r.all.c), "all_se": r.all.se, "all_phase_deg": math.degrees(cmath.phase(r.all.c)),
                                "halves": keep, "halves_se": keep_se, "ratio": ratio, "dtheta_deg": d, "dtheta_se": d_se,
                                "e_one": r.e_one, "pop": r.pop, "verdict": verdicts[n],
                                "ramsey": {"x": v.x, "y": v.y, "angle": v.angle, "angle_se": v.angle_se, "length": v.length},
                                "alone": {"x": a.x, "y": a.y, "angle": a.angle, "angle_se": a.angle_se, "length": a.length},
                                "control": {"angle": ctl[n].angle, "angle_se": ctl[n].angle_se, "length": ctl[n].length}}
    lk, lk_se = late.split
    lines.append(f"  late (E in |+> just before CX(Q,E)): |c| all {abs(late.all.c):.4f} +- {late.all.se:.4f}, halves "
                 f"{lk:.4f}; {LD.e_verdict(late)}")
    metrics["late"] = {"all_abs": abs(late.all.c), "all_se": late.all.se, "halves": lk, "halves_se": lk_se,
                       "verdict": LD.e_verdict(late)}
    lines.append("Readout, P(1|0) / P(0|1) pooled over three pairs: " + ", ".join(
        f"{r} {a:.3f}/{b:.3f}" for r, (a, b) in zip(LD.ROLES, flips, strict=True)))
    metrics["readout"] = {r: {"0to1": a, "1to0": b} for r, (a, b) in zip(LD.ROLES, flips, strict=True)}

    # rule 1: E's turn, where CX(Q,E) would act (this one holds rule 3) and alone; the lines' RMS is printed only
    turn: dict[str, dict] = {}
    for key, vecs, lmin in (("ramsey", ram, LEN_RAMSEY), ("alone", alone, LEN_ALONE)):
        t = _turn(vecs, ns)
        why = []
        if t["shortest"] < lmin:
            why.append(f"vector shorter than {lmin} ({t['shortest']:.3f})")
        if t["max_step"] > UNWRAP_MAX:
            why.append(f"a step of {t['max_step']:.0f} deg between neighbouring delays (> {UNWRAP_MAX:.0f})")
        t["ok"] = not why
        turn[key] = t
        bent = f" (not a straight line: RMS above {LINE_RMS:.0f} deg, drift between groups?)" if t["rms"] > LINE_RMS else ""
        lines.append(f"E's turn, {key}: {t['intercept']:+.1f} deg at n=0, {t['rate']:+.3f} +- {t['rate_se']:.3f} deg per "
                     f"cycle = {t['f_khz']:+.0f} +- {t['f_se_khz']:.0f} kHz, RMS {t['rms']:.1f} deg{bent}, shortest "
                     f"vector {t['shortest']:.3f}" + (": UNREADABLE: " + "; ".join(why) if why else ""))
    metrics["turn"] = turn

    # rule 2: does the delay switch the coherence on and off? (the ladder's E verdict at each delay)
    hides = [n for n in ns if verdicts[n].startswith("E HIDES")]
    keeps = [n for n in ns if verdicts[n].startswith("E DOES NOT HIDE")]
    if hides and keeps:
        toggle = (f"THE DELAY SWITCHES IT: E hides the coherence at n = {', '.join(map(str, hides))} and does not at "
                  f"n = {', '.join(map(str, keeps))}")
    elif len(hides) == len(ns):
        toggle = "ALWAYS HIDDEN: E hides the coherence at every delay"
    elif len(keeps) == len(ns):
        toggle = "NEVER HIDDEN: E does not hide the coherence at any delay"
    else:
        toggle = (f"NOT SWITCHED: E hides it at n = {', '.join(map(str, hides)) or 'none'}, does not at n = "
                  f"{', '.join(map(str, keeps)) or 'none'}, the rest PARTLY or unreadable")
    lines.append("Switch: " + toggle)

    # rule 3: one clock? the halves' phase split over 2 SIGN against ramsey's angle, delay by delay
    rate = turn["ramsey"]["rate"]
    moved = abs(rate) * LONGEST
    halves_shown = all(res[n].e0.shown and res[n].e1.shown for n in ns)
    d0 = d1 = d1_se = d_rms = math.nan
    if halves_shown:
        # dtheta / 2 is known modulo 180 deg only, and so is the difference: unwrap it with that period
        diff = unwrap([_wrap(res[n].dtheta[0] / (2 * SIGN) - turn["ramsey"]["unwrapped"][i]) for i, n in enumerate(ns)],
                      180.0)
        diff_se = [math.hypot(res[n].dtheta[1] / 2, ram[n].angle_se) for n in ns]
        d0, d1, d1_se, d_rms = line(ns, diff, diff_se)
    metrics["one_clock"] = {"offset": d0, "slope": d1, "slope_se": d1_se, "rms": d_rms, "ramsey_turn": moved,
                            "halves_rate": rate + d1}
    if not turn["ramsey"]["ok"]:
        clock = "CANNOT: E's turn where CX(Q,E) acts is unreadable (rule 1)"
    elif not halves_shown:
        clock = (f"CANNOT: an E half shows no coherence (|c| <= {P.RAYLEIGH_5SIGMA} errors) at some delay: its phase "
                 "is not read")
    elif moved < TURN_MIN:
        clock = (f"CANNOT: E turns by {moved:.0f} deg over {LONGEST} cycles where CX(Q,E) acts (less than "
                 f"{TURN_MIN:.0f}): too slow a clock to test")
    elif abs(d1) <= max(Z_THREE * d1_se, RATE_TOL * abs(rate)):
        clock = (f"ONE CLOCK: the halves' phase split moves at {rate + d1:+.3f} deg per cycle (halved), E's ramsey "
                 f"angle at {rate:+.3f}: they differ by {d1:+.3f} +- {d1_se:.3f} (within 3 errors or "
                 f"{RATE_TOL:.0%}); constant offset {d0:+.1f} deg")
    else:
        clock = (f"TWO CLOCKS: the halves' phase split moves at {rate + d1:+.3f} deg per cycle (halved), E's "
                 f"ramsey angle at {rate:+.3f}: they differ by {d1:+.3f} +- {d1_se:.3f}")
    lines.append("Clock: " + clock)

    # descriptive
    off = 0.0 if math.isnan(d0) else d0
    obs = [metrics["delays"][n]["ratio"] for n in ns]
    rms_off = math.sqrt(np.mean([(o - abs(math.cos(math.radians(ram[n].angle + off)))) ** 2
                                 for o, n in zip(obs, ns, strict=True)]))
    rms_raw = math.sqrt(np.mean([(o - abs(math.cos(math.radians(ram[n].angle)))) ** 2 for o, n in zip(obs, ns, strict=True)]))
    lines.append(f"  (descriptive) all/halves against |cos(ramsey angle + offset)|: RMS {rms_off:.3f}; with no offset "
                 f"{rms_raw:.3f}")
    hv = [res[n].split for n in ns]
    h0 = hv[0][0]
    l0 = ram[ns[0]].length
    follow = math.sqrt(np.mean([(h / h0 - ram[n].length / l0) ** 2 for (h, _), n in zip(hv, ns, strict=True)]))
    lines.append(f"  (descriptive) halves |c| from {hv[0][0]:.4f} (n=0) to {hv[-1][0]:.4f} (n={ns[-1]}); halves(n)/halves(0) "
                 f"against ramsey length(n)/length(0): RMS {follow:.3f} (the halves follow E's vector length at CX(Q,E), "
                 "which falls with n as E dephases)")
    gap = [_wrap(turn["ramsey"]["unwrapped"][i] - turn["alone"]["unwrapped"][i]) for i in range(len(ns))]
    gmean = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(g)) for g in gap)))
    lratio = float(np.mean([ram[n].length / alone[n].length for n in ns]))
    ar, ar_se = turn["alone"]["rate"], turn["alone"]["rate_se"]
    period = abs(360 / ar) if ar else math.inf
    implied = (gmean / ar) % period * 20 if abs(ar) > Z_THREE * ar_se else math.nan
    at_rate = (f"at E's idle rate that is {implied:.0f} ns, modulo {period * 20:.0f} ns" if not math.isnan(implied)
               else "E's idle rate is not told from zero")
    lines.append(f"  (descriptive) the GHZ part turns E by {gmean:+.1f} deg (ramsey minus alone; {at_rate}) and leaves "
                 f"{lratio:.3f} of its vector (at most |cos zeta|: ZZ to Q's branches, plus E's dephasing and the "
                 "neighbours' pulses during the GHZ part)")
    best = max(ns, key=lambda n: abs(math.cos(math.radians(ram[n].angle + off))))
    lines.append(f"  (descriptive) the delay where E records least: n = {best} (|cos| "
                 f"{abs(math.cos(math.radians(ram[best].angle + off))):.3f})")
    metrics["descriptive"] = {"ratio_rms_offset": rms_off, "ratio_rms": rms_raw, "halves_follow_rms": follow,
                              "ghz_turn": gmean, "ghz_length_ratio": lratio, "ghz_time_ns": implied,
                              "least_record_delay": best}
    if flags:
        lines += ["FLAG: " + f for f in flags]
        lines.append("NO VERDICT: " + flags[0].split(":")[0] + " (the rules' verdicts above are printed, not counted)")
    metrics["flags"] = flags
    metrics["verdicts"] = {"switch": toggle, "clock": clock, "counted": not flags}
    return lines, metrics
