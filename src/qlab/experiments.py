"""Experiments: which circuits to run and how to read the counts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from qiskit import QuantumCircuit

from qlab import circuits as C
from qlab import clock as CL
from qlab import fdnc as F
from qlab import ladder as LD
from qlab import listen as L
from qlab import mic2 as M
from qlab import phone as P
from qlab import whisper as W
from qlab.backends import Execution

CLASSICAL_CHSH_BOUND = 2.0
TSIRELSON_BOUND = 2 * math.sqrt(2)
CLASSICAL_GAME_WIN = 0.75
QUANTUM_GAME_WIN = math.cos(math.pi / 8) ** 2


@dataclass
class Report:
    title: str
    lines: list[str]
    metrics: dict = field(default_factory=dict)


@dataclass
class Experiment:
    name: str
    circuits: list[QuantumCircuit]
    analyze: Callable[[Execution], Report]
    shots: int = 4096
    memory: bool = False
    tags: list[str] = field(default_factory=list)
    transpile: dict = field(default_factory=dict)  # e.g. pinned physical qubits
    save_shots: bool = False  # keep every shot in runs/*.json (open data), not only the counts
    meta: dict = field(default_factory=dict)
    max_batch: int | None = None  # at most this many circuits per batch


def _top(counts: dict[str, int], k: int = 8) -> list[str]:
    n = sum(counts.values())
    rows = sorted(counts.items(), key=lambda kv: -kv[1])[:k]
    return [f"  {key}  {v:6d}  {v / n:6.1%}" for key, v in rows]


def bell() -> Experiment:
    def analyze(ex: Execution) -> Report:
        r = ex.results[0]
        p = (r.counts.get("00", 0) + r.counts.get("11", 0)) / r.shots
        return Report(
            "Bell state (|00> + |11>)/sqrt2",
            [*_top(r.counts),
             f"P(00) + P(11) = {p:.3f}  (ideal 1.000; the rest is hardware error)",
             "Each qubit alone is a fair coin, yet the two always agree: that is entanglement."],
            {"p_correlated": p},
        )

    return Experiment("bell", [C.bell()], analyze)


def ghz(n: int) -> Experiment:
    def analyze(ex: Execution) -> Report:
        r = ex.results[0]
        p = (r.counts.get("0" * n, 0) + r.counts.get("1" * n, 0)) / r.shots
        return Report(
            f"GHZ state on {n} qubits",
            [*_top(r.counts),
             f"P(0..0) + P(1..1) = {p:.3f}  (ideal 1.000; drops as the chain of CNOTs grows)"],
            {"n": n, "p_ghz": p},
        )

    return Experiment(f"ghz{n}", [C.ghz(n)], analyze, tags=[f"n={n}"])


def correlator(counts: dict[str, int]) -> float:
    n = sum(counts.values())
    return sum(v if key.count("1") % 2 == 0 else -v for key, v in counts.items()) / n


def chsh() -> Experiment:
    def analyze(ex: Execution) -> Report:
        es, sig2 = [], []
        for r in ex.results:
            e = correlator(r.counts)
            es.append(e)
            sig2.append((1 - e * e) / r.shots)
        s = es[0] + es[1] + es[2] - es[3]
        sigma = math.sqrt(sum(sig2))
        z = (s - CLASSICAL_CHSH_BOUND) / sigma if sigma > 0 else None
        labels = ["E(a0,b0)", "E(a0,b1)", "E(a1,b0)", "E(a1,b1)"]
        lines = [f"  {lab} = {e:+.3f}" for lab, e in zip(labels, es, strict=True)]
        lines.append(f"S = {s:.3f} +- {sigma:.3f}   classical limit 2, quantum max {TSIRELSON_BOUND:.3f}")
        win = 0.5 + s / 8  # mean over the four settings; equals the pooled rate for equal shots
        lines.append(f"As the CHSH game: won {win:.1%} of rounds "
                     f"(best classical strategy {CLASSICAL_GAME_WIN:.1%}, quantum limit {QUANTUM_GAME_WIN:.1%})")
        if z is not None and z > 3:
            lines.append(f"Bell inequality violated by {z:.1f} sigma: no local hidden-variable model explains this.")
        else:
            lines.append("No significant violation: noise ate the quantum correlations (or too few shots).")
        return Report("CHSH Bell test", lines, {"E": es, "S": s, "sigma": sigma, "z": z, "win_rate": win})

    return Experiment("chsh", C.chsh_set(), analyze)


def grover(marked: str, iterations: int | None = None) -> Experiment:
    n = len(marked)
    k = C.grover_iterations(n) if iterations is None else iterations

    def analyze(ex: Execution) -> Report:
        r = ex.results[0]
        p = r.counts.get(marked, 0) / r.shots
        best = max(r.counts, key=r.counts.get)
        ideal = C.grover_success_probability(n, k)
        return Report(
            f"Grover search for {marked} among {2 ** n} items, {k} iteration(s)",
            [*_top(r.counts),
             f"P(found {marked}) = {p:.3f}  (ideal {ideal:.3f}, random guess {1 / 2 ** n:.3f})",
             f"Most frequent answer: {best} -> {'correct' if best == marked else 'wrong'}"],
            {"marked": marked, "iterations": k, "p_success": p, "p_ideal": ideal, "best": best},
        )

    return Experiment(f"grover_{marked}", [C.grover(marked, k)], analyze, tags=[f"marked={marked}"])


def von_neumann(bits: list[int]) -> list[int]:
    """Debias i.i.d. bits: 01 -> 0, 10 -> 1, 00/11 dropped."""
    return [a for a, b in zip(bits[0::2], bits[1::2]) if a != b]


def qrng(nbytes: int, qubits: int = 4) -> Experiment:
    if nbytes < 1 or qubits < 1:
        raise ValueError("qrng needs --bytes >= 1 and --qubits >= 1")
    need_bits = nbytes * 8
    shots = math.ceil(need_bits * 4 * 1.3 / qubits)

    def analyze(ex: Execution) -> Report:
        rows = ex.results[0].bitstrings or []
        streams = [[int(s[-1 - q]) for s in rows] for q in range(qubits)]
        bias = [sum(st) / len(st) for st in streams]
        out: list[int] = []
        for st in streams:
            out.extend(von_neumann(st))
        got = len(out) // 8
        data = bytes(
            int("".join(map(str, out[i * 8:(i + 1) * 8])), 2) for i in range(min(got, nbytes))
        )
        source = "quantum hardware" if ex.is_hardware else "simulator (pseudo-random, for testing only)"
        lines = [
            "Raw P(1) per qubit: " + ", ".join(f"q{q}={b:.3f}" for q, b in enumerate(bias)),
            f"After von Neumann debiasing: {len(out)} bits -> {len(data)} bytes",
            f"Source: {source}",
            f"Random bytes (hex): {data.hex()}",
        ]
        if len(data) < nbytes:
            lines.append(f"Got {len(data)} of {nbytes} requested bytes; rerun with more --bytes headroom.")
        return Report("Quantum random number generator", lines,
                      {"bias": bias, "hex": data.hex(), "source": source})

    return Experiment(f"qrng{nbytes}", [C.qrng(qubits)], analyze, shots=shots, memory=True,
                      tags=[f"bytes={nbytes}"])


def fdnc(triple: tuple[int, int, int], rounds: list[int], window: int = 4096,
         preps: tuple[tuple[int, int], ...] = F.SIGNS, phase_bell: bool = False,
         mid_barrier: bool = False, mid_only: bool = False, twirl: int = 0, copies: int = 16,
         twirl_window_a: str = "IXYZ", probe: int = 0, probe_rounds: tuple[int, ...] = (),
         factorial: int = 0, reading: int = 0, reading_qubits: tuple[int, ...] = (), m_state: int = 0,
         clean_record: bool = False, clean_drop: bool = False) -> Experiment:
    """Kalai's fully depolarizing noise conjecture: joint noise on a pair that never interacted.

    mid_barrier: the mediated witness with and without a barrier before M's measurement, no direct gate.
    mid_only: the mediated witness with the barrier and the same rounds with no CX (M measured only), no direct gate.
    twirl: that many Pauli-twirled instances of the mediated witness with the barrier per k and preparation (the
    verdict's), next to `copies` identical untwirled copies of it and of the no-gate circuits; no direct gate.
    twirl_window_a: "IZ" gives A only I or Z in M's measurement window (docs/kalai/run-7b-iz.md).
    probe, probe_rounds: probes of that many twirled instances per k in probe_rounds and preparation, with A's window
    Pauli flipped (A waits for M's measurement in |1 - sa>): B's error as a function of A's state (docs/kalai/run-7c.md).
    factorial: run 8 (docs/kalai/run-8.md), that many copies per k and preparation of each of four families (with or
    without the CX, M measured or A, M, B waiting as long), A=|0> only.
    reading, reading_qubits: run 9 (docs/kalai/run-9.md), that many copies per k and preparation of run 8's rounds
    without the CX with the window between the barriers varied (A, M, B wait; M read in X; M read in Z; each qubit of
    reading_qubits read in Z), A=|0> only, even k only, no Bell circuits (there is no CX).
    m_state: run 10 (docs/kalai/run-10.md), that many identical copies per k and preparation of run 9's rounds with M
    in one state in every round, |0> or |1>, waiting or read in Z; A=|0> only, even k only, no Bell circuits.
    clean_record (with m_state): run 11 (docs/kalai/run-11.md), the same circuits named rc-*; the verdict on the shots
    whose record of M equals its state at every reading.
    clean_drop (with m_state): run 12 (docs/kalai/run-12.md), the same circuits named rd-*; the verdict as in run 11,
    but a circuit with few clean shots is dropped with its pair instead of blocking its family.
    """
    triple = F.check_triple(triple)
    if sum((mid_barrier, mid_only, twirl > 0, factorial > 0, reading > 0, m_state > 0)) > 1:
        raise ValueError("--mid-barrier, --mid-only, --twirl, --factorial, --reading and --m-state are different runs: "
                         "pick one")
    if reading_qubits and not reading:
        raise ValueError("--reading-qubits goes with --reading")
    if reading and phase_bell:
        raise ValueError("--reading has no CX and no Bell circuits: drop --phase-robust-bell")
    if m_state and phase_bell:
        raise ValueError("--m-state has no CX and no Bell circuits: drop --phase-robust-bell")
    if clean_record and not m_state:
        raise ValueError("--clean-record goes with --m-state")
    if clean_drop and not m_state:
        raise ValueError("--clean-drop goes with --m-state")
    if clean_record and clean_drop:
        raise ValueError("--clean-record (run 11) and --clean-drop (run 12) name the same circuits differently: "
                         "pick one")
    if any(q in triple for q in reading_qubits):
        raise ValueError(f"--reading-qubits {list(reading_qubits)}: the qubits read must not be A, M or B {triple}")
    for on, flag in ((mid_barrier, "--mid-barrier"), (mid_only, "--mid-only"), (twirl > 0, "--twirl"),
                     (factorial > 0, "--factorial")):
        if on and not phase_bell:
            raise ValueError(f"{flag} needs --phase-robust-bell: only those Bell circuits have the same barrier")
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))
    variants = (("mediated", "mediated-barrier") if mid_barrier else ("mediated-barrier", "mid-only") if mid_only
                else F.VARIANTS)
    if twirl_window_a != "IXYZ" and not twirl:
        raise ValueError("--twirl-window-a goes with --twirl")
    if (probe or probe_rounds) and not twirl:
        raise ValueError("--probe goes with --twirl")
    settings = (F.plan_mstate(rounds, m_state, preps=preps, seed=2028 if clean_drop else 2027 if clean_record else 2026,
                              clean=clean_record, drop=clean_drop)
                if m_state
                else F.plan_readout(rounds, reading, reading_qubits, preps=preps) if reading
                else F.plan_factorial(rounds, factorial, preps=preps) if factorial
                else F.plan_twirl(rounds, twirl, copies, preps=preps, window_a=twirl_window_a, probe=probe,
                                  probe_rounds=probe_rounds) if twirl
                else F.plan(rounds, variants=variants, preps=preps, phase_bell=phase_bell))
    extra = {}
    if tuple(preps) != F.SIGNS:
        extra["preps"] = [F._prep_key(*p) for p in preps]
    if phase_bell:
        extra["bell"] = "phase-robust: ZZ, XX, YY, XY, YX, barrier before M's measurement"
    if mid_barrier:
        extra["witness"] = ("mediated-barrier (the verdict's) and mediated without the barrier (a control); "
                            "no direct gate")
    if mid_only:
        extra["witness"] = ("mediated-barrier (the verdict's) and mid-only: the same rounds with no CX, M measured "
                            "only (the measurement-only reading and the gate check); no direct gate")
    if twirl:
        extra["witness"] = (f"twirled (the verdict's): {twirl} Pauli-twirled instances per k and preparation, "
                            f"covariance of their mixture; {copies} identical untwirled copies of mediated-barrier "
                            "and of spam (drift between circuits, secondary untwirled reading); no direct gate")
        extra["twirl"] = {"instances": twirl, "copies": copies}
        if twirl_window_a != "IXYZ":
            extra["twirl"]["window_a"] = twirl_window_a
            extra["witness"] += f"; in M's measurement window A gets only {' or '.join(twirl_window_a)}"
        if probe:
            extra["twirl"]["probe"] = {"pairs": probe, "rounds": sorted(set(probe_rounds))}
            extra["witness"] += (f"; {probe} probes per k in {sorted(set(probe_rounds))} and preparation: twirled "
                                 "instances with A's window Pauli flipped (B's error as a function of A's state)")
    if factorial:
        extra["witness"] = (f"run 8: {factorial} untwirled copies per k and preparation of fx-gate-mid, fx-mid, "
                            "fx-gate, fx-idle (with or without CX(A,M), CX(M,B); M measured or A, M, B waiting "
                            f"{F.MEAS_CYCLES} cycles; M's state by a pattern per copy where M is not measured, a fixed "
                            "echo of B in rounds 2, 4, 6 where there is no CX); spam copies; no direct gate")
        extra["factorial"] = {"copies": factorial, "meas_cycles": F.MEAS_CYCLES, "gate_fill": F.GATE_FILL,
                              "m_patterns": {s.name: "".join(map(str, s.m_pattern)) for s in settings if s.m_pattern},
                              "e_patterns": {s.name: "".join(map(str, s.e_pattern)) for s in settings if s.e_pattern}}
    if reading:
        fams = ", ".join(dict.fromkeys(s.variant for s in sorted(settings, key=lambda s: s.name) if s.readout))
        extra["witness"] = (f"run 9: {reading} untwirled copies per k and preparation of {fams} (no CX; in the window "
                            f"between the barriers A, M, B wait {F.MEAS_CYCLES} cycles, or M is read in X, or M is read "
                            "in Z, or another qubit, left in |0>, is read in Z; M's state by a pattern per copy where "
                            "it is not read in X; a fixed echo of B in rounds 2, 4, 6); spam copies; no Bell circuits, "
                            "no direct gate")
        extra["reading"] = {"copies": reading, "qubits": list(dict.fromkeys(reading_qubits)),
                            "meas_cycles": F.MEAS_CYCLES, "gate_fill": F.GATE_FILL,
                            "m_patterns": {s.name: "".join(map(str, s.m_pattern)) for s in settings if s.m_pattern},
                            "e_patterns": {s.name: "".join(map(str, s.e_pattern)) for s in settings if s.e_pattern}}
    if m_state:
        fams = F.MSTATE_DROP if clean_drop else F.MSTATE_CLEAN if clean_record else F.MSTATE
        extra["witness"] = (f"run {12 if clean_drop else 11 if clean_record else 10}: {m_state} identical untwirled "
                            "copies per k and "
                            f"preparation of {', '.join(fams)} (no CX; M in |0> or in |1> in every round, an X on M "
                            f"before round 1 for |1>; in the window between the barriers A, M, B wait {F.MEAS_CYCLES} "
                            "cycles, or M is read in Z; a fixed echo of B, X in every even round); spam copies; no Bell "
                            "circuits, no direct gate")
        if clean_record or clean_drop:
            extra["witness"] += ("; the verdict on the shots whose record of M equals its state at every reading "
                                 "(M waiting keeps every shot)")
        if clean_drop:
            extra["witness"] += (f"; a circuit of M read in Z with fewer than {F.mclean.DROP_MIN} clean shots is "
                                 "dropped with its copy in the other preparation, a family with more than "
                                 f"{F.mclean.DROP_SHARE:.0%} of its copies dropped at some k is blocked")
        extra["m_state"] = {"copies": m_state, "meas_cycles": F.MEAS_CYCLES, "gate_fill": F.GATE_FILL,
                            "m_patterns": {s.name: "".join(map(str, s.m_pattern)) for s in settings if s.m_pattern},
                            "e_patterns": {s.name: "".join(map(str, s.e_pattern)) for s in settings if s.e_pattern}}
        if clean_record or clean_drop:
            extra["m_state"]["clean_record"] = True
        if clean_drop:
            extra["m_state"]["drop"] = {"min_clean": F.mclean.DROP_MIN, "max_share": F.mclean.DROP_SHARE}
    title = ("does reading M add a joint part while M stays in |1>: run 11 again, a circuit with few clean shots "
             "dropped, not its family" if clean_drop
             else "does reading M add a joint part while M stays in |1>: the verdict on the shots with a clean record "
             "of M" if clean_record
             else "does reading M add the same joint part with M in |0> as in |1>" if m_state
             else "what in reading a qubit gives A and B joint flips: M read in X or Z, another qubit read, or waiting"
             if reading
             else "where the joint part comes from: CX and M's measurement, each on or off" if factorial
             else "mediated CNOT with and without a barrier before M's measurement" if mid_barrier
             else "mediated CNOT with a barrier vs the same rounds with no CX" if mid_only
             else "Pauli-twirled mediated CNOT vs identical untwirled copies" if twirl
             else "mediated vs direct CNOT")

    def analyze(ex: Execution) -> Report:
        res = F.analyze_strings(settings, [r.bitstrings or [] for r in ex.results], triple, window)
        return Report(f"Kalai fully depolarizing noise conjecture (arXiv:2609.33508): {title}", res.lines,
                      res.metrics)

    a, m, b = triple
    n_qubits = F.width(triple, settings)  # one width for every circuit: one layout pins them all
    return Experiment(
        f"fdnc_{a}-{m}-{b}", [F.circuit(s, triple, n_qubits) for s in settings], analyze, shots=32768, memory=True,
        tags=[f"triple={a}-{m}-{b}", "rounds=" + ",".join(map(str, sorted(set(rounds))))],
        transpile=F.transpile_options(triple, n_qubits), save_shots=True,
        meta={"triple": [a, m, b], "settings": [s.name for s in settings], "window": window, **extra,
              "shots_format": "per circuit: packbits of a shots x clbits bool matrix, column i = classical bit i"},
    )


def phone(layout: tuple[int, ...] = P.DEFAULT_LAYOUT, j: int = P.PHASES) -> Experiment:
    """Violaris's inter-branch message transfer on physical qubits Q,R,F,A,M,P,E, with a decoherence control."""
    P.check_layout(layout, None)

    def analyze(ex: Execution) -> Report:
        _, lines, metrics = P.analyze_counts([r.counts for r in ex.results], j)
        return Report("Inter-branch message transfer (Violaris, arXiv:2601.08102) with a decoherence control",
                      lines, metrics)

    circuits = P.plan(layout, j)
    return Experiment(
        "phone", circuits, analyze, shots=8192, memory=True, save_shots=True,  # per-shot data: --qi-batches resumes
        tags=["layout=" + ",".join(map(str, layout))],
        transpile={"optimization_level": 1, "initial_layout": list(range(max(layout) + 1)), "routing_method": "none"},
        meta={"layout": dict(zip(P.ROLES, layout, strict=True)), "phases": j, "circuits": [qc.name for qc in circuits],
              "counts_format": "classical bit i = Q,R,F,A,M,P for i = 0..5; bit 6 = Q's mid-circuit outcome"},
    )


def ladder(layout: tuple[int, ...] = P.DEFAULT_LAYOUT, j: int = P.PHASES) -> Experiment:
    """Coherence ladder for the phone: where does the six-qubit coherence go? (docs/everett-ladder.md)"""
    P.check_layout(layout, None)
    circuits = LD.plan(layout, j)

    def analyze(ex: Execution) -> Report:
        shots = [F.bits_from_strings(r.bitstrings, qc.num_clbits) for r, qc in zip(ex.results, circuits, strict=True)]
        _, lines, metrics = LD.analyze_counts([r.counts for r in ex.results], j, shots)
        return Report("Coherence ladder for the Everett phone: where does the six-qubit coherence go?", lines, metrics)

    return Experiment(
        "ladder", circuits, analyze, shots=LD.SHOTS, memory=True, save_shots=True,
        tags=["layout=" + ",".join(map(str, layout))],
        transpile={"optimization_level": 1, "initial_layout": list(range(max(layout) + 1)), "routing_method": "none"},
        meta={"layout": dict(zip(P.ROLES, layout, strict=True)), "phases": j, "circuits": [qc.name for qc in circuits],
              "rules": LD.rules(),
              "counts_format": "classical bit i = Q,R,F,A,M,P,E for i = 0..6 (E read in Z at the end)"},
    )


def clock(layout: tuple[int, ...] = P.DEFAULT_LAYOUT) -> Experiment:
    """E's clock: does the time E waits in |+> before CX(Q,E) switch the GHZ coherence on and off?
    (docs/everett-clock.md)"""
    P.check_layout(layout, None)
    circuits = CL.plan(layout)
    names = [qc.name for qc in circuits]

    def analyze(ex: Execution) -> Report:
        lines, metrics = CL.analyze_counts(names, [r.counts for r in ex.results])
        if ex.is_hardware and len(ex.job_ids) != CL.BATCHES:
            lines.append(f"warning: {len(ex.job_ids)} batches instead of {CL.BATCHES}: a delay group may be split in "
                         "time (a resumed run); the rules do not check this")
            metrics["batch_warning"] = len(ex.job_ids)
        return Report("E's clock: does the time E waits before CX(Q,E) switch the GHZ coherence on and off?",
                      lines, metrics)

    return Experiment(
        "clock", circuits, analyze, shots=CL.SHOTS, memory=True, save_shots=True,
        tags=["layout=" + ",".join(map(str, layout))],
        transpile={"optimization_level": 1, "initial_layout": list(range(max(layout) + 1)), "routing_method": "none"},
        meta={"layout": dict(zip(P.ROLES, layout, strict=True)), "circuits": names, "rules": CL.rules(),
              "counts_format": "classical bit i = Q,R,F,A,M,P,E for i = 0..6"},
        max_batch=CL.BATCH,
    )


def whisper(message: str | None = None, decoder: dict[int, float] | None = None) -> Experiment:
    """A message to untouched qubits through Tuna-9's measurement crosstalk; no message = the calibration."""
    transpile = {"optimization_level": 1, "initial_layout": list(range(W.WIDTH)), "routing_method": "none"}
    layout = {"receivers": list(W.RECEIVERS), "near": W.NEAR, "far": W.FAR}
    fmt = "classical bit 0 = the sender's mid-circuit outcome, bits 1, 2 = receivers " + ", ".join(
        f"q{r}" for r in W.RECEIVERS)
    if message is None:
        circuits = W.calibration_plan()

        def analyze_cal(ex: Execution) -> Report:
            lines, metrics = W.analyze_calibration([r.counts for r in ex.results])
            return Report("Whisper calibration: what measuring a neighbour does to untouched qubits", lines, metrics)

        return Experiment("whisper-cal", circuits, analyze_cal, shots=8192, memory=True, save_shots=True,
                          transpile=transpile,
                          meta={"whisper": layout, "circuits": [qc.name for qc in circuits], "counts_format": fmt})
    if decoder is None or set(decoder) != set(W.RECEIVERS):
        raise ValueError("a message needs the decoder angle of every receiver, from the calibration")
    bits = W.to_bits(message)
    circuits = W.message_plan(bits, decoder)

    def analyze_msg(ex: Execution) -> Report:
        shots = [r.bitstrings for r in ex.results] if all(r.bitstrings for r in ex.results) else None
        lines, metrics = W.analyze_message([r.counts for r in ex.results], bits, shots)
        return Report("Whisper: a message to qubits nobody touches", lines, metrics)

    return Experiment("whisper", circuits, analyze_msg, shots=8192, memory=True, save_shots=True, transpile=transpile,
                      meta={"whisper": layout, "circuits": [qc.name for qc in circuits], "bits": bits,
                            "decoder_deg": {f"q{r}": a for r, a in decoder.items()}, "counts_format": fmt})


def listen_replay() -> Experiment:
    """Quantum microphone, replay: the archive's Bell programs again (the same cQASM); does each play the same note?"""
    circuits = L.replay_plan()

    def analyze(ex: Execution) -> Report:
        shots = [F.bits_from_strings(r.bitstrings, qc.num_clbits) for r, qc in zip(ex.results, circuits, strict=True)]
        lines, metrics = L.analyze_replay(shots)
        return Report("Quantum microphone, replay: does the same program play the same note?", lines, metrics)

    return Experiment("listen-replay", circuits, analyze, shots=L.REPLAY_SHOTS, memory=True, save_shots=True,
                      transpile=F.transpile_options(L.REPLAY_TRIPLE),
                      meta={"circuits": [qc.name for qc in circuits], "triple": list(L.REPLAY_TRIPLE),
                            "notes": {name: {str(b): k for b, k in bits.items()} for name, bits in L.NOTES.items()},
                            "pads": list(L.PADS), "copies": L.REPLAY_COPIES,
                            "counts_format": "as in fdnc: classical bit j of each program (bellp-direct: 0 = q4, "
                                             "1 = q2; bellp-mediated: see fdnc)"})


def listen_rng() -> Experiment:
    """Quantum microphone, record 2: two random number generators on all nine qubits (docs/noise/microphone-2.md)."""
    circuits = M.rng_plan()

    def analyze(ex: Execution) -> Report:
        shots = [F.bits_from_strings(r.bitstrings, qc.num_clbits) for r, qc in zip(ex.results, circuits, strict=True)]
        lines, metrics = M.analyze_rng(shots)
        return Report("Quantum microphone, record 2: is the chip's coin a key?", lines, metrics)

    return Experiment("listen-rng", circuits, analyze, shots=M.SHOTS, memory=True, save_shots=True,
                      transpile={"optimization_level": 1, "initial_layout": list(range(M.WIDTH)),
                                 "routing_method": "none"},
                      meta={"circuits": [qc.name for qc in circuits], "copies": M.RNG_COPIES,
                            "wait_cycles": M.RNG_WAIT, "width": M.WIDTH, "rules": M.rules(),
                            "counts_format": "classical bit j = qubit j (bitstrings: bit 0 rightmost)"})


def listen_repeat() -> Experiment:
    """Quantum microphone, record 2: the archive's rules again, and does a pause move the note?"""
    circuits = M.repeat_plan()

    def analyze(ex: Execution) -> Report:
        shots = [F.bits_from_strings(r.bitstrings, qc.num_clbits) for r, qc in zip(ex.results, circuits, strict=True)]
        lines, metrics = M.analyze_repeat(shots)
        return Report("Quantum microphone, record 2: are the archive's rules there again?", lines, metrics)

    return Experiment("listen-repeat", circuits, analyze, shots=M.SHOTS, memory=True, save_shots=True,
                      transpile=F.transpile_options(M.REPEAT_TRIPLE),
                      meta={"circuits": [qc.name for qc in circuits], "triple": list(M.REPEAT_TRIPLE),
                            "copies": M.REPEAT_COPIES, "waits": list(M.WAITS), "rules": M.rules(),
                            "repeats": [{"name": r.name, "bit": r.bit, "part": r.part, "sign": r.sign}
                                        for r in M.REPEATS],
                            "counts_format": "as in fdnc: classical bit j of each program"})


def whisper_controls() -> Experiment:
    """Step 3 of whisper: the hearing map of the chip, a whisper to the past, a whisper through entanglement."""
    circuits = W.controls_plan()

    def analyze(ex: Execution) -> Report:
        lines, metrics = W.analyze_controls([r.counts for r in ex.results])
        return Report("Whisper, step 3: who hears whom, and what must not get through", lines, metrics)

    return Experiment("whisper-controls", circuits, analyze, shots=8192, memory=True, save_shots=True,
                      max_batch=W.CONTROLS_BATCH,
                      transpile={"optimization_level": 1, "initial_layout": list(range(len(W.ALL))),
                                 "routing_method": "none"},
                      meta={"whisper": {"receivers": list(W.RECEIVERS), "near": W.NEAR, "far": W.FAR,
                                        "bell": [W.NEAR, W.BELL_HELPER, W.BELL_FAR_END]},
                            "circuits": [qc.name for qc in circuits],
                            "counts_format": "past (first 8, ABBA per basis): bit 0 = q3 (measured last), bits 1, 2 = "
                                             "q1, q6; map (next 22, reference, q0..q8, reference): bit q = qubit q, bit 9 = the "
                                             "measured qubit's mid-circuit outcome; bell (last 6): bit 0 = sender, "
                                             "bit 1 = q0, bit 2 = q1"})


def whisper_pair() -> Experiment:
    """Step 3b of whisper: does measuring q3 leave q6 elsewhere than measuring q5 does (HELLO's open -3.8 sigma)?"""
    circuits = W.pair_plan()

    def analyze(ex: Execution) -> Report:
        lines, metrics = W.analyze_pair([r.counts for r in ex.results])
        if ex.is_hardware and len(ex.job_ids) != W.PAIR_BATCHES:
            lines.append(f"warning: {len(ex.job_ids)} batches instead of {W.PAIR_BATCHES}: the ABBA groups may be "
                         "split between batches; the verdicts are unclear until the grouping is checked")
            metrics["batch_warning"] = len(ex.job_ids)
        return Report("Whisper, step 3b: q6 and its neighbour", lines, metrics)

    return Experiment("whisper-pair", circuits, analyze, shots=8192, memory=True, save_shots=True,
                      max_batch=4,
                      transpile={"optimization_level": 1, "initial_layout": list(range(W.WIDTH)),
                                 "routing_method": "none"},
                      meta={"whisper": {"receivers": list(W.RECEIVERS), "near": W.NEAR, "far": W.FAR},
                            "circuits": [qc.name for qc in circuits],
                            "read_deg": {kind: {f"q{r}": a for r, a in angles.items()}
                                         for kind, angles in W.PAIR_SETS.items()},
                            "counts_format": "classical bit 0 = the sender's mid-circuit outcome (q3 or q5, see the "
                                             "circuit name), bits 1, 2 = receivers q1, q6"})


def whisper_pause(k: bool = False) -> Experiment:
    """Step 5 of whisper: does a measurement of q3 turn the receivers, or only the time it takes (wait of 800 ns)?
    k: the second, descriptive run with two and three measurements of q3 in a row."""
    circuits = W.pause_plan(k)

    def analyze(ex: Execution) -> Report:
        counts = [r.counts for r in ex.results]
        lines, metrics = W.analyze_pause_k(counts) if k else W.analyze_pause(counts)
        warning = W.pause_batch_warning(len(ex.job_ids), k) if ex.is_hardware else None
        if warning:
            lines.append(warning)
            metrics["batch_warning"] = len(ex.job_ids)
        title = "measurements in a row" if k else "measurement or pause"
        return Report(f"Whisper, step 5: {title}", lines, metrics)

    return Experiment("whisper-pause-k" if k else "whisper-pause", circuits, analyze, shots=W.PAUSE_SHOTS, memory=True,
                      save_shots=True, max_batch=4,
                      transpile={"optimization_level": 1, "initial_layout": list(range(W.WIDTH)),
                                 "routing_method": "none"},
                      meta={"whisper": {"receivers": list(W.RECEIVERS), "sender": W.PAUSE_SENDER},
                            "circuits": [qc.name for qc in circuits],
                            "pause": W.pause_meta(k),
                            "counts_format": "classical bits 0-2 = q3's measurements in a row (k2, k3; meas: bit 0), "
                                             "bits 3, 4 = receivers q1, q6"})


def whisper_idle() -> Experiment:
    """Step 6 of whisper: the receivers' idle frequency, from pauses of 100 ... 800 ns (step 5's were multiples of
    800 ns and leave it known only up to multiples of 1.25 MHz)."""
    circuits = W.idle_plan()

    def analyze(ex: Execution) -> Report:
        lines, metrics = W.analyze_idle([r.counts for r in ex.results])
        warning = W.idle_batch_warning(len(ex.job_ids)) if ex.is_hardware else None
        if warning:
            lines.append(warning)
            metrics["batch_warning"] = len(ex.job_ids)
        return Report("Whisper, step 6: idle frequency", lines, metrics)

    return Experiment("whisper-idle", circuits, analyze, shots=W.IDLE_SHOTS, memory=True, save_shots=True, max_batch=4,
                      transpile={"optimization_level": 1, "initial_layout": list(range(W.WIDTH)),
                                 "routing_method": "none"},
                      meta={"whisper": {"receivers": list(W.RECEIVERS)},
                            "circuits": [qc.name for qc in circuits],
                            "idle": W.idle_meta(),
                            "counts_format": "classical bits 0, 1 = receivers q1, q6"})


def whisper_beacon(kind: str, at: int, decoder: dict[int, float], now: float | None = None) -> Experiment:
    """Step 4 of whisper: listen before the time `at`, send `at` itself at that time, listen after."""
    import time as _time

    now = _time.time() if now is None else now
    if at != W.BEACON_T or decoder != W.BEACON_DECODER:
        raise ValueError(f"step 4's plan fixes the time {W.utc(W.BEACON_T)} and the decoder "
                         + ",".join(f"{r}:{a:g}" for r, a in W.BEACON_DECODER.items()) + "; a new time needs a new plan")
    if kind == "before" and now >= at - W.BEACON_MARGIN_S:
        raise ValueError(f"listening before the beacon must start at least {W.BEACON_MARGIN_S // 60} minutes before "
                         f"{W.utc(at)}; it is too late")
    if kind in ("send", "after") and now < at:
        raise ValueError(f"the beacon carries {W.utc(at)}: '{kind}' runs at that time or later, not before")
    if set(decoder) != set(W.RECEIVERS):
        raise ValueError("the beacon needs the decoder angle of every receiver, from the calibration (near vs none)")
    circuits = W.beacon_plan(kind, at, decoder)

    def analyze(ex: Execution) -> Report:
        lines, metrics = W.analyze_beacon([r.counts for r in ex.results], at, kind)
        return Report("Whisper, step 4: a beacon with the time", lines, metrics)

    return Experiment(f"whisper-beacon-{kind}", circuits, analyze, shots=8192, memory=True, save_shots=True,
                      transpile={"optimization_level": 1, "initial_layout": list(range(W.WIDTH)),
                                 "routing_method": "none"},
                      meta={"whisper": {"receivers": list(W.RECEIVERS), "near": W.NEAR, "far": W.FAR},
                            "beacon": {"kind": kind, "time": at, "utc": W.utc(at), "order": list(W.BEACON_ORDER),
                                       "bits": W.time_bits(at)},
                            "circuits": [qc.name for qc in circuits],
                            "decoder_deg": {f"q{r}": a for r, a in decoder.items()},
                            "counts_format": "classical bit 0 = q3's mid-circuit outcome (send, bit 1 only), bits 1, 2 "
                                             "= receivers q1, q6"})
