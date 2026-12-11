"""Quantum microphone, record 1: replay the archive's Bell programs and check their notes with rules fixed before the run.

The archive (README, "Слушаем шум Tuna-9", exploratory) heard each Bell program on the triple 4-2-5 play its own note:
a pure sinusoid of 2.5-2.8 % in the outcome probability, in the same bin of 131072 shots on Dec 6, 9 and 10 (the same
cQASM each day). The reading that fits: f = frac(F x T_c), the shot period T_c of program c sampling a clock F of the
control electronics. Three rules, in this order:
  parallelogram  the shift mediated - direct is the same D in the three bases (YY/XY, XX, ZZ): a deterministic test
                 of f = frac(F x T_c), whatever F is today (D itself is compared with the archive descriptively)
  padding        bellp-direct-ZZ with 2, 4, 6 X pulses on the idle q5 (a longer shot, the same state): the note moves
                 by the same step per pair of pulses, or does not move, or moves but not in steps
  notes          the archive's absolute notes: repeated, partly, or not (they can move with a recalibration of F)
A line is the strongest bin of a stream above DRIFT_BAND whose global p (null: mean of REPLAY_COPIES Exp(1), times the
bins and the streams) is below LINE_P. A real sequence cannot tell f from 1 - f, so every comparison allows folding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit

LINE_P = 1e-6  # a line: global p below this
DRIFT_BAND = 5e-3  # cycles/shot: below this it is drift (the lowest archived note is at 0.0146)
SHOT_US = 420.0  # one shot on Tuna-9, from QI job times in the archive (descriptive: converts to Hz)

REPLAY_TRIPLE = (4, 2, 5)  # A = q4, M = q2, B = q5, as in the fdnc runs of 2026-12-06, 09 and 10
NOTES = {  # the archive's line per (program, classical bit), in bins of 131072 shots: the same bin on every day it ran
    "fdnc-bellp-direct-ZZ": {0: 52103, 1: 52103},  # 0.397514 cycles/shot, ~100x white (Dec 6)
    "fdnc-bellp-direct-XX": {0: 33914, 1: 33914},  # 0.258743, ~80x (Dec 6)
    "fdnc-bellp-direct-YY": {0: 12808, 1: 12808},  # 0.097717, 71-92x (Dec 6)
    "fdnc-bellp-mediated-ZZ": {1: 63001, 2: 63001},  # 0.480659, 46-60x (Dec 6, 9, 10)
    "fdnc-bellp-mediated-XY": {0: 42180, 1: 1910},  # 0.321808 and 0.014572, 23-81x (Dec 6, 9, 10)
    "fdnc-bellp-mediated-XX": {0: 33334, 1: 44812},  # 0.254318 and 0.341888, 28-78x (Dec 6, 9, 10)
}
NOTE_BINS = 2  # a note repeats if the line sits within this many bins of the archive's
REPLAY_COPIES = 2
REPLAY_SHOTS = 131072  # the archive's bins are in units of 1/131072 cycles/shot
PADS = (2, 4, 6)  # bellp-direct-ZZ with this many X pulses on the idle q5 before the readout
LAYER_SHIFT = -18189  # bins: the archive's shift of a note per single-qubit layer (for the descriptive predictions)
PARALLEL_PAIRS = (("fdnc-bellp-direct-YY", "fdnc-bellp-mediated-XY"), ("fdnc-bellp-direct-XX", "fdnc-bellp-mediated-XX"),
                  ("fdnc-bellp-direct-ZZ", "fdnc-bellp-mediated-ZZ"))
PARALLEL_BITS = (0, 1)  # the direct program's bit 0 (q4) against the mediated program's bit 1
PARALLEL_TOL = 3  # bins: the three D agree within this
ARCHIVE_D = 10898  # D in the archive (Dec 6, 9, 10), the same in all three bases


def gamma_sf(x: float, m: int) -> float:
    """P(mean of m independent Exp(1) >= x)."""
    y = m * x
    if y > 700:
        return 0.0
    s = term = 1.0
    for k in range(1, m):
        term *= y / k
        s += term
    return math.exp(-y) * s


def spectrum(x: np.ndarray) -> np.ndarray:
    """Power per bin 1 .. n/2 (white noise = 1), mean removed."""
    p = float(x.mean())
    return np.abs(np.fft.rfft(x.astype(float) - p)[1:]) ** 2 / (x.size * p * (1 - p))


def hz(f: float) -> str:
    rate = 1e6 / SHOT_US
    return f"{f * rate:.0f} Hz (or k x {rate:.0f} +- that)"


def wrap(d: int, n: int) -> int:
    """d mod n into [-n/2, n/2)."""
    return (d + n // 2) % n - n // 2


def fold(b: int, n: int) -> int:
    """The apparent bin (1 .. n/2) of a true frequency b / n."""
    b %= n
    return min(b, n - b)


def _bell(variant: str, basis: str) -> QuantumCircuit:
    from qlab import fdnc as F

    return F.circuit(F.Setting(variant, 1, basis=basis), REPLAY_TRIPLE)


def padded(pad: int) -> QuantumCircuit:
    """bellp-direct-ZZ with `pad` X pulses on q5 (an even number: q5 ends in |0>), each between barriers."""
    from qiskit import ClassicalRegister, QuantumRegister

    a, m, b = REPLAY_TRIPLE
    qc = QuantumCircuit(QuantumRegister(max(REPLAY_TRIPLE) + 1, "q"), ClassicalRegister(2, "c"),
                        name=f"fdnc-bellp-direct-ZZ-pad{pad}")
    qc.h(a)
    qc.barrier(a, m, b)
    qc.cx(a, m)
    qc.barrier(a, m, b)
    for _ in range(pad):
        qc.x(b)
        qc.barrier(a, m, b)
    qc.measure(a, 0)
    qc.measure(m, 1)
    return qc


def replay_plan() -> list[QuantumCircuit]:
    """The archive's programs (the same cQASM, renamed per copy) and the padded ZZ, copies one after another."""
    out = []
    for c in range(1, REPLAY_COPIES + 1):
        base = [_bell(*name[5:].rsplit("-", 1)) for name in NOTES] + [padded(p) for p in PADS]
        for qc in base:
            qc.name = f"listen-replay-{c}-{qc.name}"
            out.append(qc)
    return out


def predicted_pads(base: int, n: int) -> dict[str, list[int]]:
    """Descriptive: the padded notes if one X shifts like a single-qubit layer, or like half of one."""
    return {"X = one layer": [fold(base + p * LAYER_SHIFT, n) for p in PADS],
            "X = half a layer": [fold(base + p // 2 * LAYER_SHIFT, n) for p in PADS]}


def parallelogram(lines: dict[str, int], n: int) -> tuple[int, int]:
    """Best common D (folded) of the pairs and the largest mismatch: each line is +-bin, D and -D are the same."""
    cands = []
    for direct, mediated in PARALLEL_PAIRS:
        a_d, a_m = lines[direct], lines[mediated]
        cands.append([wrap(sm * a_m - sd * a_d, n) for sd in (1, -1) for sm in (1, -1)])
    best = (n, 0)
    for x in cands[0]:
        mis = max(min(abs(wrap(x - y, n)) for y in ys) for ys in cands[1:])
        if mis < best[0]:
            best = (mis, fold(x, n))
    return best[1], best[0]


def pad_shifts(base: int, found: dict[int, int], n: int) -> tuple[str, int]:
    """'did not move', 'linear' or 'not linear', with the mismatch (bins) of the best folding choice."""
    if all(abs(found[p] - base) <= NOTE_BINS for p in PADS):
        return "did not move", max(abs(found[p] - base) for p in PADS)
    first, rest = PADS[0], PADS[1:]
    best: tuple[bool, int] | None = None
    for s1 in (1, -1):
        d1 = wrap(s1 * found[first] - base, n)  # the step per `first` pulses (the base's sign fixed: D and -D agree)
        ms = [min(abs(wrap(sp * found[p] - base - p // first * d1, n)) for sp in (1, -1)) for p in rest]
        cand = (not all(m <= NOTE_BINS * (1 + p // first) for m, p in zip(ms, rest, strict=True)), max(ms))
        best = cand if best is None or cand < best else best
    return ("not linear" if best[0] else "linear"), best[1]


def analyze_replay(shots: Sequence[np.ndarray]) -> tuple[list[str], dict]:
    """shots in the order of replay_plan(): bool arrays [shots, clbits], column j = classical bit j."""
    plan = replay_plan()
    if len(shots) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(shots)}")
    n = min(int(s.shape[0]) for s in shots)
    if n != REPLAY_SHOTS:
        raise ValueError(f"the archive's notes are in bins of {REPLAY_SHOTS} shots; this run has {n}")
    bins = n // 2 - 1  # bins 1 .. n/2 - 1: the Nyquist bin has another null distribution
    low = max(1, int(DRIFT_BAND * n))
    groups: dict[str, list[np.ndarray]] = {}
    for qc, s in zip(plan, shots, strict=True):
        groups.setdefault(qc.name.split("-", 3)[3], []).append(s[:n])
    n_pred = sum(len(v) for v in NOTES.values())
    n_streams = sum(s[0].shape[1] for s in groups.values())

    def spec(name: str, bit: int) -> np.ndarray:
        return np.mean([spectrum(s[:, bit])[:bins] for s in groups[name]], axis=0)

    def strongest(name: str, bit: int) -> tuple[int, float, float]:
        sp = spec(name, bit)
        k = low + int(np.argmax(sp[low:]))
        return k + 1, float(sp[k]), min(1.0, gamma_sf(float(sp[k]), REPLAY_COPIES) * bins * n_streams)

    lines = [f"Replay: {len(NOTES)} programs of the archive (the same cQASM) and bellp-direct-ZZ padded with "
             f"{', '.join(map(str, PADS))} X pulses on q5, {REPLAY_COPIES} copies x {n} shots; a line: global p < "
             f"{LINE_P:g} (x {bins} bins x {n_streams} streams), above {DRIFT_BAND:g} cycles/shot"]
    metrics: dict = {"notes": {}, "pads": {}, "parallelogram": {}}

    # parallelogram
    par: dict[str, int] = {}
    for pair in PARALLEL_PAIRS:
        for name, bit in zip(pair, PARALLEL_BITS, strict=True):
            b, pw, g = strongest(name, bit)
            if g < LINE_P:
                par[name] = b
            lines.append(f"  {name} bit {bit}: strongest line {b} ({b / n:.6f}, {pw:.0f}x white, global p {g:.1g})"
                         + ("" if g < LINE_P else ": no line"))
    if len(par) == 2 * len(PARALLEL_PAIRS):
        d, mis = parallelogram(par, n)
        holds = mis <= PARALLEL_TOL
        same = abs(d - ARCHIVE_D) <= PARALLEL_TOL
        par_verdict = ((f"HOLDS: mediated - direct = {d} bins in all three bases (mismatch {mis}): the notes are "
                        "frac(F x shot period), a clock of the control electronics read through the shot timing; "
                        + ("D as in the archive" if same else f"D moved from the archive's {ARCHIVE_D}: F or the "
                           "timing changed since"))
                       if holds else f"BROKEN: the three bases give different shifts (best D {d}, mismatch {mis} bins)")
        metrics["parallelogram"] = {"D": d, "mismatch": mis, "holds": holds, "archive_D": ARCHIVE_D,
                                    "same_as_archive": same}
    else:
        par_verdict = "CANNOT be tested: no line in " + ", ".join(
            f"{name} bit {bit}" for pair in PARALLEL_PAIRS for name, bit in zip(pair, PARALLEL_BITS, strict=True)
            if name not in par)
        metrics["parallelogram"] = {"holds": None}

    # padding
    base = par.get("fdnc-bellp-direct-ZZ")
    found: dict[int, int] = {}
    for pad in PADS:
        b, pw, g = strongest(f"fdnc-bellp-direct-ZZ-pad{pad}", 0)
        if g < LINE_P:
            found[pad] = b
        lines.append(f"  fdnc-bellp-direct-ZZ-pad{pad} bit 0: strongest line {b} ({b / n:.6f}, {pw:.0f}x white, "
                     f"global p {g:.1g})" + ("" if g < LINE_P else ": no line"))
        metrics["pads"][pad] = {"bin": b, "power": pw, "p": g}
    if base is not None and len(found) == len(PADS):
        kind, mis = pad_shifts(base, found, n)
        pads_verdict = {"did not move": "DID NOT MOVE: the added pulses do not change the note",
                        "linear": "LINEAR: the note moves by the same step per pair of pulses",
                        "not linear": "NOT LINEAR: the note moves, but not by equal steps"}[kind] + f" (mismatch {mis})"
        pred = predicted_pads(base, n)
        seen = [found[p] for p in PADS]
        for label, bins_p in pred.items():
            hit = all(abs(a - b) <= NOTE_BINS * (1 + p // PADS[0]) for a, b, p in zip(seen, bins_p, PADS, strict=True))
            lines.append(f"  prediction from the base {base} if {label}: {bins_p}; seen {seen}"
                         + (": MATCHES" if hit else ""))
        metrics["pads"].update({"base": base, "kind": kind, "mismatch": mis, "predicted": pred})
    else:
        pads_verdict = "CANNOT be tested: " + ("no line in bellp-direct-ZZ bit 0" if base is None
                                               else "no line in " + ", ".join(f"pad{p}" for p in PADS
                                                                             if p not in found))
        metrics["pads"]["kind"] = None

    # the archive's absolute notes
    whole = []
    repeated = 0
    for name, want in NOTES.items():
        ok_all = True
        for bit, b0 in want.items():
            sp = spec(name, bit)
            k0 = b0 - 1
            lo, hi = k0 - NOTE_BINS, k0 + NOTE_BINS + 1
            k = lo + int(np.argmax(sp[lo:hi]))
            p_local = min(1.0, gamma_sf(float(sp[k]), REPLAY_COPIES) * (2 * NOTE_BINS + 1) * n_pred)
            ok = p_local < LINE_P
            repeated += ok
            ok_all &= ok
            lines.append(f"  {name} bit {bit}: archive {b0} ({b0 / n:.6f}, {hz(b0 / n)}); now {k + 1} "
                         f"({sp[k]:.0f}x white, p {p_local:.1g}): " + ("REPEATED" if ok else "not there"))
            metrics["notes"][f"{name}/{bit}"] = {"archive_bin": b0, "bin": k + 1, "power": float(sp[k]),
                                                 "p": p_local, "repeated": bool(ok)}
        if ok_all:
            whole.append(name)
    if len(whole) == len(NOTES):
        notes_verdict = "REPEATED: every program plays its archived note on every bit"
    elif repeated == 0:
        notes_verdict = ("NOT repeated: none of the archive's notes is there (they move if F or the timing changed; "
                         "the parallelogram says whether the structure stayed)")
    else:
        notes_verdict = (f"PARTLY: {len(whole)} of {len(NOTES)} programs repeat on every bit ({repeated} of {n_pred} "
                         f"notes): " + (", ".join(whole) if whole else "none whole"))
    lines.append(f"Rule 1 (parallelogram, fixed before the run): {par_verdict}")
    lines.append(f"Rule 2 (padding, fixed before the run): {pads_verdict}")
    lines.append(f"Rule 3 (the archive's notes, fixed before the run): {notes_verdict}")
    metrics.update({"repeated": repeated, "programs_repeated": whole,
                    "verdicts": {"parallelogram": par_verdict, "padding": pads_verdict, "notes": notes_verdict}})
    return lines, metrics
