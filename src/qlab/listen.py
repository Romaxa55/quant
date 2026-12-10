"""Quantum microphone: listen to Tuna-9's per-shot noise with the rules written before the data.

The archive (README, "Слушаем шум Tuna-9", exploratory) heard tones of 2-6 % in the outcome probability, only where the
readout is phase-sensitive, steady carriers whose frequency depends on the circuit set (a shot lasts about 420 us, so
the shots sample a continuous source at about 2.4 kHz). Here, on fresh data, four kinds of circuit, three copies each,
interleaved in time (y-all, z-all, y-q4, y-q2, y-all, ...):
  y-all  all nine qubits in |+>, read in Y: P(0) = 1/2 and every outcome moves with the qubit's phase
  z-all  all nine in |+>, read in Z: the same P(0) = 1/2, blind to the phase (the control for the readout chain)
  y-q4   only q4 in |+>, read in Y; the other eight stay in |0> and are read in Z (no phase, only the readout chain)
  y-q2   the same with q2
Every (kind, qubit) is a stream: the power spectrum of its outcome sequence (mean removed, white noise = 1 in every bin)
averaged over the three copies. A line is a bin whose global p (null: mean of 3 Exp(1), times the bins and the streams)
is below LINE_P; bins below DRIFT_BAND cycles/shot are slow drift, not tones.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit

ALL = tuple(range(9))
KINDS = ("y-all", "z-all", "y-q4", "y-q2")
COPIES = 3
SHOTS = 131072
LINE_P = 1e-6  # a line: global p below this (bins x streams)
ABSENT_P = 1e-3  # a y-all line is absent in z-all if z-all's local p (5 bins around it) is above this
NEAR_BINS = 2  # the same line in another stream: within this many bins
DRIFT_BAND = 1e-3  # cycles/shot: below this it is drift, not a tone
MIN_VAR = 0.005  # streams with p (1 - p) below this (a qubit pinned to one outcome) are silent, not analysed
WINDOW = 1024  # shots per window for the envelope of a tone
SHUFFLES = 10000  # window-order shuffles for the envelope null (floor 1e-4 per tone)
MODULATION_P = 0.01  # an envelope line: permutation p (times the tones tested) below this
SHOT_US = 420.0  # one shot on Tuna-9, from QI job times in the archive (descriptive: converts to Hz)
SEED = 20261211


def active(kind: str) -> tuple[int, ...]:
    return ALL if kind.endswith("-all") else (int(kind.rsplit("q", 1)[1]),)


def circuit(kind: str, copy: int) -> QuantumCircuit:
    qc = QuantumCircuit(len(ALL), len(ALL), name=f"listen-{kind}-{copy}")
    on = active(kind)
    for q in on:
        qc.h(q)
    qc.barrier()  # QI runs single-qubit gates as late as possible: the readout rotation stays a separate step
    if not kind.startswith("z"):
        for q in on:
            qc.sdg(q)
            qc.h(q)
    qc.barrier()
    qc.measure(list(ALL), list(ALL))
    return qc


def plan() -> list[QuantumCircuit]:
    return [circuit(kind, c) for c in range(1, COPIES + 1) for kind in KINDS]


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
    p = float(x.mean())
    return np.abs(np.fft.rfft(x.astype(float) - p)[1:]) ** 2 / (x.size * p * (1 - p))


def longest_printable(bits: np.ndarray) -> int:
    n = bits.size // 8
    b = np.packbits(bits[: n * 8].astype(np.uint8))
    ok = ((b >= 32) & (b < 127)).astype(np.int8)
    if not ok.any():
        return 0
    d = np.diff(np.concatenate(([0], ok, [0])))
    return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max())


def hz(f: float) -> str:
    rate = 1e6 / SHOT_US
    return f"{f * rate:.0f} Hz (or k x {rate:.0f} +- that)"


def _envelope_p(xs: Sequence[np.ndarray], f: float, rng: np.random.Generator) -> tuple[float, float]:
    """Is the tone's amplitude steady? Max power of the window-amplitude spectrum against window-order shuffles."""
    amps = []
    for x in xs:
        y = x.astype(float) - x.mean()
        ref = np.exp(-2j * np.pi * f * np.arange(y.size))
        w = y.size // WINDOW
        amps.append(np.abs((y[: w * WINDOW] * ref[: w * WINDOW]).reshape(w, WINDOW).sum(axis=1)) * 2 / WINDOW)

    def peak(series: Sequence[np.ndarray]) -> float:
        return float(np.mean([np.abs(np.fft.rfft(a - a.mean())[1:]) ** 2 for a in series], axis=0).max())

    real = peak(amps)
    null = [peak([rng.permutation(a) for a in amps]) for _ in range(SHUFFLES)]
    return (sum(v >= real for v in null) + 1) / (SHUFFLES + 1), float(np.mean([a.mean() for a in amps]))


def analyze(shots: Sequence[np.ndarray]) -> tuple[list[str], dict]:
    """shots in the order of plan(): bool arrays [shots, 9], column q = qubit q's outcome."""
    names = [qc.name for qc in plan()]
    if len(shots) != len(names):
        raise ValueError(f"expected {len(names)} circuits, got {len(shots)}")
    by_kind = {kind: [s for s, nm in zip(shots, names, strict=True) if nm.startswith(f"listen-{kind}-")]
               for kind in KINDS}
    n = min(int(s.shape[0]) for s in shots)
    streams: dict[tuple[str, int], list[np.ndarray]] = {}
    silent = []
    for kind in KINDS:
        for q in ALL:
            xs = [s[:n, q] for s in by_kind[kind]]
            p = float(np.mean([x.mean() for x in xs]))
            if p * (1 - p) < MIN_VAR:
                silent.append(f"{kind} q{q}")
                continue
            streams[(kind, q)] = xs
    n_streams = len(streams)
    bins = n // 2
    low = max(1, int(DRIFT_BAND * n))
    mean = {key: np.mean([spectrum(x)[:bins] for x in xs], axis=0) for key, xs in streams.items()}
    lines = [f"Quantum microphone: {len(shots)} circuits x {n} shots; {n_streams} streams (kind x qubit), "
             f"{len(silent)} pinned to one outcome and not analysed; a line needs global p < {LINE_P:g} "
             f"(x {bins} bins x {n_streams} streams); frequencies in cycles/shot, Hz at {SHOT_US:.0f} us per shot"]
    found: dict[tuple[str, int], list[tuple[int, float, float]]] = {}
    for key, sp in mean.items():
        hits = []
        for k in np.argsort(sp[low:])[::-1] + low:
            g = min(1.0, gamma_sf(float(sp[k]), COPIES) * bins * n_streams)
            if g >= LINE_P:
                break
            if all(abs(int(k) - h) > NEAR_BINS for h, _, _ in hits):
                hits.append((int(k), float(sp[k]), g))
        if hits:
            found[key] = sorted(hits)
    metrics: dict = {"streams": n_streams, "silent": silent, "lines": [], "verdicts": {}}
    rng = np.random.default_rng(SEED)
    phase, readout = [], []
    for (kind, q), hits in sorted(found.items()):
        for k, power, g in hits:
            f = (k + 1) / n
            row = {"kind": kind, "qubit": q, "freq": f, "power": power, "global_p": g}
            text = f"  {kind} q{q}: line at {f:.5f} ({hz(f)}), {power:.1f} x white, global p {g:.1g}"
            if kind == "y-all":
                z = mean.get(("z-all", q))
                if z is not None:
                    lo, hi = max(0, k - NEAR_BINS), min(bins, k + NEAR_BINS + 1)
                    zp = min(1.0, min(gamma_sf(float(v), COPIES) for v in z[lo:hi]) * (hi - lo))
                    row["z_local_p"] = zp
                    text += f"; in z-all {float(z[lo:hi].max()):.1f} x white (local p {zp:.2g})"
                    if zp > ABSENT_P:
                        phase.append(row)
                        text += ": PHASE TONE"
                alone = mean.get((f"y-q{q}", q))
                if alone is not None:
                    lo, hi = max(0, k - NEAR_BINS), min(bins, k + NEAR_BINS + 1)
                    row["alone_power"] = float(alone[lo:hi].max())
                    text += f"; alone {row['alone_power']:.1f} x white"
            elif kind == "z-all" or q not in active(kind):
                readout.append(row)
                text += ": READOUT TONE (no phase in this stream)"
            metrics["lines"].append(row)
            lines.append(text)
    if not found:
        lines.append("  no line in any stream")
    for row in phase:
        xs = streams[("y-all", row["qubit"])]
        p_env, amp = _envelope_p(xs, row["freq"], rng)
        p_env = min(1.0, p_env * len(phase))
        row["envelope_p"], row["amplitude"] = p_env, amp
        lines.append(f"  envelope of y-all q{row['qubit']} at {row['freq']:.5f}: amplitude {amp:.3f} per window, "
                     f"modulation p {p_env:.2g} ("
                     + ("MODULATED: something rides on this carrier" if p_env < MODULATION_P
                        else "steady carrier: it carries nothing beyond its frequency") + ")")
    real = {key: max(longest_printable(x) for x in xs) for key, xs in streams.items()}
    best = max(real, key=real.get)
    xs = streams[best]
    null = [max(longest_printable(rng.permutation(x)) for x in xs) for _ in range(200)]
    p_text = min(1.0, (sum(v >= real[best] for v in null) + 1) / 201 * n_streams)
    lines.append(f"  text: longest printable ASCII run {real[best]} in {best[0]} q{best[1]} (shuffled median "
                 f"{int(np.median(null))}, global p {p_text:.2g}): "
                 + ("TEXT beyond chance" if p_text < LINE_P else "no text"))
    metrics["text"] = {"stream": f"{best[0]} q{best[1]}", "longest": real[best], "global_p": p_text}
    if phase and readout:
        verdict = "MIXED: phase-sensitive tones confirmed, and the readout chain has tones of its own"
    elif readout:
        verdict = "READOUT: tones without phase sensitivity only; the archive's reading (phase-sensitive tones) is wrong"
    elif phase:
        verdict = "CONFIRMED: tones only where the readout sees the phase, none in the readout chain"
    elif found:
        verdict = "UNCLEAR: lines in y-all that are not clearly absent in z-all"
    else:
        verdict = "NOT reproduced: no tone on these circuits"
    lines.append(f"Rule (archive's hypothesis: phase-sensitive tones): {verdict}")
    metrics["verdicts"] = {"hypothesis": verdict, "phase_tones": len(phase), "readout_tones": len(readout)}
    return lines, metrics


# ---------------------------------------------------------------- replay: does the same program play the same note?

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
PADS = (2, 4)  # bellp-direct-ZZ with this many X pulses on the idle q5 before the readout: a longer shot, the same state
REPLAY_SHOTS = 131072  # the archive's bins are in units of 1/131072 cycles/shot


def _bell(variant: str, basis: str) -> QuantumCircuit:
    from qlab import fdnc as F

    return F.circuit(F.Setting(variant, 1, basis=basis), REPLAY_TRIPLE)


def padded(pad: int) -> QuantumCircuit:
    """bellp-direct-ZZ with `pad` X pulses on q5 (an even number: q5 ends in |0>), each between barriers."""
    from qiskit import ClassicalRegister, QuantumRegister

    a, _, b = REPLAY_TRIPLE
    m = REPLAY_TRIPLE[1]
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


def analyze_replay(shots: Sequence[np.ndarray]) -> tuple[list[str], dict]:
    """shots in the order of replay_plan(): bool arrays [shots, clbits], column j = classical bit j."""
    plan = replay_plan()
    if len(shots) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(shots)}")
    n = min(int(s.shape[0]) for s in shots)
    if n != REPLAY_SHOTS:
        raise ValueError(f"the archive's notes are in bins of {REPLAY_SHOTS} shots; this run has {n}")
    bins = n // 2
    low = max(1, int(DRIFT_BAND * n))
    groups: dict[str, list[np.ndarray]] = {}
    for qc, s in zip(plan, shots, strict=True):
        groups.setdefault(qc.name.split("-", 3)[3], []).append(s[:n])
    n_pred = sum(len(v) for v in NOTES.values())
    n_streams = sum(s[0].shape[1] for s in groups.values())

    def spec(name: str, bit: int) -> np.ndarray:
        return np.mean([spectrum(s[:, bit])[:bins] for s in groups[name]], axis=0)

    lines = [f"Replay: {len(NOTES)} programs of the archive (the same cQASM) and bellp-direct-ZZ padded with "
             f"{', '.join(map(str, PADS))} X pulses on q5, {REPLAY_COPIES} copies x {n} shots; a note repeats if a line "
             f"sits within {NOTE_BINS} bins of the archive's (local p x {2 * NOTE_BINS + 1} bins x {n_pred} notes "
             f"< {LINE_P:g})"]
    metrics: dict = {"notes": {}, "pads": {}}
    repeated = 0
    for name, want in NOTES.items():
        for bit, b0 in want.items():
            sp = spec(name, bit)
            k0 = b0 - 1
            lo, hi = k0 - NOTE_BINS, k0 + NOTE_BINS + 1
            k = lo + int(np.argmax(sp[lo:hi]))
            p_local = min(1.0, gamma_sf(float(sp[k]), REPLAY_COPIES) * (2 * NOTE_BINS + 1) * n_pred)
            kmax = low + int(np.argmax(sp[low:]))
            g = min(1.0, gamma_sf(float(sp[kmax]), REPLAY_COPIES) * bins * n_streams)
            ok = p_local < LINE_P
            repeated += ok
            lines.append(f"  {name} bit {bit}: archive {b0} ({b0 / n:.6f}); now {k + 1} ({sp[k]:.0f}x white, p "
                         f"{p_local:.1g}): " + ("REPEATED" if ok else "not there")
                         + f"; strongest line {kmax + 1} ({sp[kmax]:.0f}x, global p {g:.1g})")
            metrics["notes"][f"{name}/{bit}"] = {"archive_bin": b0, "bin": k + 1, "power": float(sp[k]),
                                                 "p": p_local, "repeated": bool(ok), "strongest_bin": kmax + 1,
                                                 "strongest_power": float(sp[kmax]), "strongest_p": g}
    base = "fdnc-bellp-direct-ZZ"
    f0 = NOTES[base][0]
    found = {0: f0}
    for pad in PADS:
        name = f"{base}-pad{pad}"
        sp = spec(name, 0)
        kmax = low + int(np.argmax(sp[low:]))
        g = min(1.0, gamma_sf(float(sp[kmax]), REPLAY_COPIES) * bins * n_streams)
        found[pad] = kmax + 1 if g < LINE_P else None
        lines.append(f"  {name} bit 0: strongest line {kmax + 1} ({(kmax + 1) / n:.6f}, {sp[kmax]:.0f}x, global p "
                     f"{g:.1g})" + ("" if g < LINE_P else ": no line"))
        metrics["pads"][pad] = {"bin": kmax + 1, "power": float(sp[kmax]), "p": g}
    if all(found.get(p) is not None for p in PADS):
        def fold(b: int) -> list[int]:
            return [b, n - b]  # an apparent frequency f is also 1 - f before folding
        best = min(abs(((a2 - f0 + n // 2) % n - n // 2) * 2 - ((a4 - f0 + n // 2) % n - n // 2))
                   for a2 in fold(found[PADS[0]]) for a4 in fold(found[PADS[1]]))
        linear = best <= 3 * NOTE_BINS
        lines.append(f"  padding: the note moves {'LINEARLY with the pulses added' if linear else 'but not linearly'} "
                     f"(mismatch {best} bins, folding allowed)")
        metrics["pads"]["linear"] = bool(linear)
    verdict = ("REPEATED: each program plays its own note, the same as in the archive" if repeated == n_pred
               else "NOT repeated: the archive's notes belonged to those days" if repeated == 0
               else f"PARTLY: {repeated} of {n_pred} notes repeated")
    lines.append(f"Rule (the archive's notes, fixed before the run): {verdict}")
    metrics["repeated"] = repeated
    metrics["verdict"] = verdict
    return lines, metrics
