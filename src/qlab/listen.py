"""Quantum microphone, record 1: replay the archive's Bell programs and check their notes with rules fixed before the run.

The archive (docs/noise/README.md, "Слушаем шум Tuna-9", exploratory) heard each Bell program on the triple 4-2-5 play its own note:
a pure sinusoid of 2.5-2.8 % in the outcome probability, in the same bin of 131072 shots on Dec 6, 9 and 10 (the same
cQASM each day). The reading that fits: f = frac(F x T_c), the shot period T_c of program c sampling a clock F of the
control electronics. Three rules, in this order (rules 1 and 2 are about q4's notes; in the mediated programs q2,
measured mid-circuit, has notes of its own):
  parallelogram  the shift mediated - direct is the same D in the three bases (YY/XY, XX, ZZ): the notes add up, a
                 note = a part set by the basis + a part set by the variant, as frac(F x T_c) predicts whatever F is
                 today; it does not tell shot time from a phase gained per gate (rule 2 does); if the notes repeated,
                 it follows from the archive and is no new test
  padding        bellp-direct-ZZ with 2, 4, 6 X pulses on the idle q5 (a longer program, the same state): the note
                 moves by the same step per pair of pulses, or does not move, or moves but not in steps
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
PARALLEL_TOL = 3  # bins: the three D lie within +-this of their middle (a circular spread of at most 2 x this)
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
    """Descriptive: the padded notes if one X shifts like a single-qubit layer, or like half of one (the archive's
    sign convention: meaningful only while the base is the archive's note)."""
    return {"X = one layer": [fold(base + p * LAYER_SHIFT, n) for p in PADS],
            "X = half a layer": [fold(base + p // 2 * LAYER_SHIFT, n) for p in PADS]}


def spread(xs: Sequence[int], n: int) -> tuple[int, int]:
    """The shortest arc (mod n) holding all xs: its length and its middle."""
    v = sorted(x % n for x in xs)
    if v[0] == v[-1]:
        return 0, v[0]
    gaps = [(v[(i + 1) % len(v)] - v[i]) % n for i in range(len(v))]  # the gap after v[i], the last one wraps
    i = max(range(len(v)), key=lambda k: gaps[k])
    length = n - gaps[i]
    return length, (v[(i + 1) % len(v)] + length // 2) % n


def parallelogram(lines: dict[str, int], n: int) -> tuple[int, int]:
    """Common D (folded) of the pairs and the circular spread of the three D: each line is +-bin, D and -D agree."""
    cands = []
    for direct, mediated in PARALLEL_PAIRS:
        a_d, a_m = lines[direct], lines[mediated]
        cands.append([sm * a_m - sd * a_d for sd in (1, -1) for sm in (1, -1)])
    best = (n, 0)
    for x in cands[0]:
        for y in cands[1]:
            for z in cands[2]:
                length, mid = spread((x, y, z), n)
                if length < best[0]:
                    best = (length, fold(mid, n))
    return best[1], best[0]


def pad_step(base: int, found: dict[int, int], n: int, steps: Sequence[int] = PADS) -> tuple[bool, int, int]:
    """The best reading of the shifts as equal steps: (not linear, mismatch in bins, step per `steps[0]`). The base's
    sign is fixed (D and -D agree), each shifted line may be folded."""
    first, rest = steps[0], steps[1:]
    best: tuple[bool, int, int] | None = None
    for s1 in (1, -1):
        d1 = wrap(s1 * found[first] - base, n)
        ms = [min(abs(wrap(sp * found[p] - base - p // first * d1, n)) for sp in (1, -1)) for p in rest]
        cand = (not all(m <= NOTE_BINS * (1 + p // first) for m, p in zip(ms, rest, strict=True)), max(ms), d1)
        best = cand if best is None or cand[:2] < best[:2] else best
    return best


def pad_shifts(base: int, found: dict[int, int], n: int, steps: Sequence[int] = PADS) -> tuple[str, int]:
    """'did not move', 'unresolved' (a step of a few bins), 'linear' or 'not linear', and the mismatch in bins.
    `steps` are the added lengths (record 1: X pulses, record 2: wait cycles), each a whole multiple of the first."""
    if all(abs(found[p] - base) <= NOTE_BINS for p in steps):
        return "did not move", max(abs(found[p] - base) for p in steps)
    if all(abs(found[p] - base) <= 2 * NOTE_BINS for p in steps):
        return "unresolved", max(abs(found[p] - base) for p in steps)  # a jitter of a few bins: neither still nor steps
    bad, mis, d1 = pad_step(base, found, n, steps)
    if bad:
        return "not linear", mis
    # a constant offset c passes as steps when 2|c| fits the tolerance: a step must be larger than that
    return ("linear" if abs(d1) > 2 * NOTE_BINS else "unresolved"), mis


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
    metrics: dict = {"notes": {}, "pads": {"lines": {}}, "parallelogram": {"lines": {}}}

    # parallelogram (q4's notes: direct bit 0, mediated bit 1)
    par: dict[str, int] = {}
    for pair in PARALLEL_PAIRS:
        for name, bit in zip(pair, PARALLEL_BITS, strict=True):
            b, pw, g = strongest(name, bit)
            if g < LINE_P:
                par[name] = b
            metrics["parallelogram"]["lines"][f"{name}/{bit}"] = {"bin": b, "power": pw, "p": g, "line": g < LINE_P}
            lines.append(f"  {name} bit {bit}: strongest line {b} ({b / n:.6f}, {pw:.0f}x white, global p {g:.1g})"
                         + ("" if g < LINE_P else ": no line"))
    implied = all(abs(par.get(name, -n) - NOTES[name][bit]) <= NOTE_BINS
                  for pair in PARALLEL_PAIRS for name, bit in zip(pair, PARALLEL_BITS, strict=True))
    if len(par) == 2 * len(PARALLEL_PAIRS):
        d, mis = parallelogram(par, n)
        holds = mis <= 2 * PARALLEL_TOL
        same = abs(d - ARCHIVE_D) <= PARALLEL_TOL
        if holds:
            par_verdict = (f"HOLDS: mediated - direct = {d} bins in all three bases (spread {mis}): the notes add up, "
                           "as frac(F x T) predicts; shot time or a phase per gate, rule 2 tells; "
                           + ("D as in the archive" if same else f"D moved from the archive's {ARCHIVE_D}")
                           + ("; implied by the repeated notes, no new test" if implied else ""))
        else:
            par_verdict = f"BROKEN: the three bases give different shifts (closest D {d}, spread {mis} bins)"
        metrics["parallelogram"].update({"D": d, "spread": mis, "holds": holds, "archive_D": ARCHIVE_D,
                                         "same_as_archive": same, "implied_by_notes": implied})
    else:
        missing = [f"{name} bit {bit}" for pair in PARALLEL_PAIRS for name, bit in zip(pair, PARALLEL_BITS, strict=True)
                   if name not in par]
        par_verdict = "CANNOT be tested: no line in " + ", ".join(missing)
        metrics["parallelogram"].update({"holds": None, "missing": missing})

    # padding
    base = par.get("fdnc-bellp-direct-ZZ")
    found: dict[int, int] = {}
    for pad in PADS:
        b, pw, g = strongest(f"fdnc-bellp-direct-ZZ-pad{pad}", 0)
        if g < LINE_P:
            found[pad] = b
        lines.append(f"  fdnc-bellp-direct-ZZ-pad{pad} bit 0: strongest line {b} ({b / n:.6f}, {pw:.0f}x white, "
                     f"global p {g:.1g})" + ("" if g < LINE_P else ": no line"))
        metrics["pads"]["lines"][str(pad)] = {"bin": b, "power": pw, "p": g, "line": g < LINE_P}
    if base is not None and len(found) == len(PADS):
        kind, mis = pad_shifts(base, found, n)
        pads_verdict = {"did not move": "DID NOT MOVE: the added pulses do not change the note",
                        "unresolved": "UNRESOLVED: the note moves by a few bins only, too little to tell steps from "
                                      "an offset",
                        "linear": "LINEAR: the note moves by the same step per pair of pulses",
                        "not linear": "NOT LINEAR: the note moves, but not by equal steps"}[kind] + f" (mismatch {mis})"
        seen = [found[p] for p in PADS]
        archive_base = NOTES["fdnc-bellp-direct-ZZ"][0]
        if abs(base - archive_base) <= NOTE_BINS:
            pred = predicted_pads(base, n)
            for label, bins_p in pred.items():
                hit = all(abs(a - b) <= NOTE_BINS * (1 + p // PADS[0])
                          for a, b, p in zip(seen, bins_p, PADS, strict=True))
                lines.append(f"  prediction from the base {base} if {label}: {bins_p}; seen {seen}"
                             + (": MATCHES" if hit else ""))
        else:
            pred = {}
            lines.append(f"  predictions skipped: the base {base} is not the archive's {archive_base} (their sign "
                         "and the layer shift belong to the archive)")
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
    elif repeated == 0 and not par:
        notes_verdict = "NOT repeated: none of the archive's notes is there, and q4 has no line to compare either"
    elif repeated == 0 and metrics["parallelogram"]["holds"] is None:
        notes_verdict = ("NOT repeated: none of the archive's notes is there, and the parallelogram cannot be tested "
                         "(no line in " + ", ".join(metrics["parallelogram"]["missing"]) + ")")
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
