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
  alone     E's prefix only, then E read in X and in Y: E's own turn with every other qubit in |0>, its idle frequency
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
LINE_RMS = 10.0  # deg: E's turn must grow linearly with the delay
LEN_ALONE = 0.5  # alone's vector at least this long at every delay
LEN_RAMSEY = 0.3  # ramsey's vector at least this long at every delay
E_SHARE = (0.2, 0.8)  # share of E = 1 in every clock circuit (E on the equator, then CX): q0's readout works
READOUT_MAX = 0.1  # each role's P(1|0) and P(0|1)
Z_THREE = 3.0


def rules() -> dict:
    return {"delays": list(DELAYS), "longest": LONGEST, "seed": SEED, "batch": BATCH, "sign": SIGN,
            "turn_min": TURN_MIN, "rate_tol": RATE_TOL, "unwrap_max": UNWRAP_MAX, "line_rms": LINE_RMS,
            "len_alone": LEN_ALONE, "len_ramsey": LEN_RAMSEY, "e_share": list(E_SHARE), "readout_max": READOUT_MAX,
            "hide": LD.HIDE, "keep": LD.KEEP, "z95": P.Z95, "shown_errors": P.RAYLEIGH_5SIGMA, "phases": P.PHASES}


def _tag(n: int | None) -> str:
    return "late" if n is None else f"n{n}"


def _prefix(qc: QuantumCircuit, q: dict[str, int], n: int | None, ghz: bool) -> None:
    """E waits LONGEST - n cycles in |0>, gets H and waits n cycles in |+> (n None: LONGEST cycles in |0>, no H);
    then, if ghz, H(Q), CX(Q,F), CX(F,R) as in step 3e, each behind a barrier."""
    e = q["E"]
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
    """E's Bloch vector at delay n, read in X or Y: where CX(Q,E) would act (ghz) or right after the prefix (alone)."""
    if n not in DELAYS or axis not in ("x", "y"):
        raise ValueError(f"no ramsey circuit for delay {n!r}, axis {axis!r}")
    q = P.check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, len(LD.ROLES), name=f"clock-{'ramsey' if ghz else 'alone'}-{_tag(n)}-{axis}")
    _prefix(qc, q, n, ghz=ghz)
    if axis == "y":
        qc.rz(-math.pi / 2, q["E"])
    qc.h(q["E"])
    return _measure(qc, q)


def readout_circuit(layout: Sequence[int], ones: bool) -> QuantumCircuit:
    qc = LD.readout_circuit(layout, ones)
    qc.name = f"clock-readout-{int(ones)}"
    return qc


def group(n: int, layout: Sequence[int] = P.DEFAULT_LAYOUT) -> list[QuantumCircuit]:
    """The 12 circuits of delay n, three batches of 4, each kind of reading spread over them."""
    clock = [circuit(n, layout)] + [circuit(n, layout, phi) for phi in P.phases()]
    rx, ry = ramsey(n, "x", True, layout), ramsey(n, "y", True, layout)
    ax, ay = ramsey(n, "x", False, layout), ramsey(n, "y", False, layout)
    return [*clock[:3], rx, *clock[3:6], ay, *clock[6:], ry, ax]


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


def _e_share(counts: dict[str, int]) -> float:
    n = sum(counts.values())
    return sum(v for k, v in counts.items() if LD.bits(k)[LD.E_BIT]) / n


@dataclass
class Vector:
    """E's Bloch vector in the X-Y plane from its X and Y circuits, corrected for E's readout."""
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


def vector(cx: dict[str, int], cy: dict[str, int], p10: float, p01: float) -> Vector:
    """<X> and <Y> of E: measured m = (1 - p10 - p01) t + (p01 - p10), t the true value."""
    out = []
    for c in (cx, cy):
        shots = sum(c.values())
        m = 1 - 2 * _e_share(c)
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


def analyze_counts(names: Sequence[str], counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    by = _counts_by_name(names, counts)
    expected = {qc.name for qc in plan()}
    if set(by) != expected:
        missing, extra = sorted(expected - set(by)), sorted(set(by) - expected)
        raise ValueError(f"not the clock's plan: missing {missing[:4]}, extra {extra[:4]}")
    flips, pairs = _readout(by)
    p10, p01 = flips[LD.E_BIT]
    if max(p10, p01) > READOUT_MAX:  # no correction from a broken readout; the flag below blocks the verdict
        p10 = p01 = 0.0
    res = {n: _clock_result(by, n) for n in DELAYS}
    late = _clock_result(by, None)
    ram = {n: vector(by[f"clock-ramsey-n{n}-x"], by[f"clock-ramsey-n{n}-y"], p10, p01) for n in DELAYS}
    alone = {n: vector(by[f"clock-alone-n{n}-x"], by[f"clock-alone-n{n}-y"], p10, p01) for n in DELAYS}
    verdicts = {n: LD.e_verdict(res[n]) for n in DELAYS}
    flags: list[str] = []
    lines = ["E's clock: E gets its H n cycles (20 ns) before step 3e's GHZ part; |c| of Q,F,R over all shots and in "
             "the halves split by E's Z outcome; E's Bloch vector where CX(Q,E) would act (ramsey) and with no GHZ "
             "part (alone)"]
    metrics: dict = {"rules": rules(), "delays": {}}

    shares = [(name, _e_share(by[name])) for name in by if name.startswith("clock-n") or name.startswith("clock-late")]
    bad = [(name, v) for name, v in shares if not E_SHARE[0] <= v <= E_SHARE[1]]
    if bad:
        flags.append(f"E's readout: share of E = 1 outside {list(E_SHARE)} in {len(bad)} clock circuits, e.g. "
                     f"{bad[0][0]} {bad[0][1]:.3f}: q0's readout may have broken (docs/tuna9-notes.md)")
    read = (*STEP3E.roles, "E")  # the roles the analysis reads; A, M, P only wait in |0>
    worst = max((max(flips[LD.ROLES.index(r)]), r) for r in read)
    if worst[0] > READOUT_MAX:
        flags.append(f"readout: {worst[1]}'s P(1|0) or P(0|1) is {worst[0]:.3f} > {READOUT_MAX} (pooled over three "
                     "pairs)")
    for s, fl in pairs.items():
        e10, e01 = fl[LD.E_BIT]
        if max(e10, e01) > READOUT_MAX:
            flags.append(f"E's readout in pair '{s or 'a'}': P(1|0) {e10:.3f}, P(0|1) {e01:.3f} > {READOUT_MAX}")

    for n in DELAYS:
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
                                "alone": {"x": a.x, "y": a.y, "angle": a.angle, "angle_se": a.angle_se, "length": a.length}}
    lk, lk_se = late.split
    lines.append(f"  late (E in |+> just before CX(Q,E)): |c| all {abs(late.all.c):.4f} +- {late.all.se:.4f}, halves "
                 f"{lk:.4f}; {LD.e_verdict(late)}")
    metrics["late"] = {"all_abs": abs(late.all.c), "all_se": late.all.se, "halves": lk, "halves_se": lk_se,
                       "verdict": LD.e_verdict(late)}
    lines.append("Readout, P(1|0) / P(0|1) pooled over three pairs: " + ", ".join(
        f"{r} {a:.3f}/{b:.3f}" for r, (a, b) in zip(LD.ROLES, flips, strict=True)))
    metrics["readout"] = {r: {"0to1": a, "1to0": b} for r, (a, b) in zip(LD.ROLES, flips, strict=True)}

    ns = list(DELAYS)
    # rule 1: E's own turn, alone and where CX(Q,E) would act
    turn: dict[str, dict] = {}
    control_ok = True
    for key, vecs, lmin in (("alone", alone, LEN_ALONE), ("ramsey", ram, LEN_RAMSEY)):
        ang = unwrap([vecs[n].angle for n in ns])
        steps = [abs(b - a) for a, b in zip(ang, ang[1:])]
        a0, b, b_se, rms = line(ns, ang, [vecs[n].angle_se for n in ns])
        short = min(vecs[n].length for n in ns)
        f_khz = b / (360 * 20e-9) / 1e3
        turn[key] = {"unwrapped": ang, "intercept": a0, "rate": b, "rate_se": b_se, "rms": rms, "max_step": max(steps),
                     "shortest": short, "f_khz": f_khz, "f_se_khz": b_se / (360 * 20e-9) / 1e3}
        why = []
        if short < lmin:
            why.append(f"vector shorter than {lmin} ({short:.3f})")
        if max(steps) > UNWRAP_MAX:
            why.append(f"a step of {max(steps):.0f} deg between neighbouring delays (> {UNWRAP_MAX:.0f})")
        if rms > LINE_RMS:
            why.append(f"RMS {rms:.1f} deg about the line (> {LINE_RMS:.0f})")
        turn[key]["ok"] = not why
        control_ok &= not why
        lines.append(f"E's turn, {key}: {a0:+.1f} deg at n=0, {b:+.3f} +- {b_se:.3f} deg per cycle = {f_khz:+.0f} +- "
                     f"{turn[key]['f_se_khz']:.0f} kHz, RMS {rms:.1f} deg, shortest vector {short:.3f}"
                     + (": UNREADABLE: " + "; ".join(why) if why else ""))
    metrics["turn"] = turn

    # rule 2: does the delay switch the coherence on and off? (the ladder's E verdict at each delay)
    hides = [n for n in ns if verdicts[n].startswith("E HIDES")]
    keeps = [n for n in ns if verdicts[n].startswith("E DOES NOT HIDE")]
    if hides and keeps:
        toggle = (f"THE DELAY SWITCHES IT: E hides the coherence at n = {', '.join(map(str, hides))} and does not at "
                  f"n = {', '.join(map(str, keeps))}")
    elif hides and len(hides) == len(ns):
        toggle = "ALWAYS HIDDEN: E hides the coherence at every delay"
    elif keeps and len(keeps) == len(ns):
        toggle = "NEVER HIDDEN: E hides the coherence at no delay"
    else:
        toggle = (f"NOT SWITCHED: E hides it at n = {', '.join(map(str, hides)) or 'none'}, does not at n = "
                  f"{', '.join(map(str, keeps)) or 'none'}, the rest PARTLY or unreadable")
    lines.append("Switch: " + toggle)

    # rule 3: one clock? the halves' phase split over 2 SIGN against ramsey's angle, delay by delay
    rate = turn["ramsey"]["rate"]
    moved = abs(rate) * LONGEST
    d0 = d1 = d1_se = d_rms = math.nan
    if not any(math.isnan(res[n].dtheta[0]) for n in ns):
        # dtheta / 2 is known modulo 180 deg only, and so is the difference: unwrap it with that period
        diff = unwrap([_wrap(res[n].dtheta[0] / (2 * SIGN) - turn["ramsey"]["unwrapped"][i]) for i, n in enumerate(ns)],
                      180.0)
        diff_se = [math.hypot(res[n].dtheta[1] / 2, ram[n].angle_se) for n in ns]
        d0, d1, d1_se, d_rms = line(ns, diff, diff_se)
    metrics["one_clock"] = {"offset": d0, "slope": d1, "slope_se": d1_se, "rms": d_rms, "ramsey_turn": moved,
                            "halves_rate": rate + d1}
    if not control_ok:
        clock = "CANNOT: E's turn is unreadable (rule 1)"
    elif math.isnan(d1):
        clock = "CANNOT: a delay has an E half with no coherence to read a phase from"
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
    pred = [abs(math.cos(math.radians(ram[n].angle + off))) for n in ns]
    obs = [metrics["delays"][n]["ratio"] for n in ns]
    lines.append("  (descriptive) all/halves against |cos(ramsey angle + offset)|: RMS "
                 f"{math.sqrt(np.mean([(a - b) ** 2 for a, b in zip(obs, pred, strict=True)])):.3f}; with no offset "
                 f"{math.sqrt(np.mean([(a - abs(math.cos(math.radians(ram[n].angle)))) ** 2 for a, n in zip(obs, ns, strict=True)])):.3f}")
    hv = [res[n].split for n in ns]
    hm = float(np.average([h for h, _ in hv], weights=[1 / s ** 2 for _, s in hv]))
    chi = float(sum(((h - hm) / s) ** 2 for h, s in hv))
    lines.append(f"  (descriptive) halves |c| across delays: mean {hm:.4f}, chi2 {chi:.1f} for {len(ns) - 1} dof "
                 "(the GHZ part is the same at every delay)")
    gap = [_wrap(turn["ramsey"]["unwrapped"][i] - turn["alone"]["unwrapped"][i]) for i in range(len(ns))]
    gmean = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(g)) for g in gap)))
    lratio = float(np.mean([ram[n].length / alone[n].length for n in ns]))
    ar, ar_se = turn["alone"]["rate"], turn["alone"]["rate_se"]
    implied = gmean / ar * 20 if abs(ar) > Z_THREE * ar_se else math.nan
    at_rate = (f"at E's idle rate that is {implied:.0f} ns, modulo {abs(360 / ar * 20):.0f} ns" if not math.isnan(implied)
               else "E's idle rate is not told from zero")
    lines.append(f"  (descriptive) the GHZ part turns E by {gmean:+.1f} deg (ramsey minus alone; {at_rate}) and leaves "
                 f"{lratio:.3f} of its vector (|cos zeta|, a ZZ coupling to Q's branches)")
    best = max(ns, key=lambda n: abs(math.cos(math.radians(ram[n].angle + off))))
    lines.append(f"  (descriptive) the delay where E records least: n = {best} (|cos| "
                 f"{abs(math.cos(math.radians(ram[best].angle + off))):.3f})")
    metrics["descriptive"] = {"halves_mean": hm, "halves_chi2": chi, "ghz_turn": gmean, "ghz_length_ratio": lratio,
                              "ghz_time_ns": implied, "least_record_delay": best}
    if flags:
        lines += ["FLAG: " + f for f in flags]
        lines.append("NO VERDICT: " + flags[0].split(":")[0])
    metrics["flags"] = flags
    metrics["verdicts"] = {"switch": toggle, "clock": clock}
    return lines, metrics
