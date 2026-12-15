"""The local stim noise model, and the sign theorem's single-fault bookkeeping."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qlab.fdnc.schemas import Op, Setting, build_ops


@dataclass(frozen=True)
class Noise:
    """Independent-fault model for the stim simulation, plus Kalai's joint term."""

    p2: float = 0.0  # DEPOLARIZE2 after every CX
    p1: float = 0.0  # DEPOLARIZE1 after every single-qubit gate
    readout: float = 0.0  # flip probability of every measurement
    prep: float = 0.0  # X flip after initialisation
    idle: float = 0.0  # DEPOLARIZE1 on the other qubits while M is measured mid-circuit
    joint: float = 0.0  # weight of the conjectured joint depolarizing part after every round


def to_stim(ops: Sequence[Op], noise: Noise, active: Sequence[int]):
    """X measurements as on hardware: H, then a Z measurement that leaves the qubit in |m>."""
    import stim

    c = stim.Circuit()

    def add(name, targets, p=None):
        if p is None:
            c.append(name, list(targets))
        elif p > 0:
            c.append(name, list(targets), p)

    add("X_ERROR", active, noise.prep)
    for op in ops:
        kind, args = op[0], op[1:]
        if kind in ("x", "h"):
            add(kind.upper(), args)
            add("DEPOLARIZE1", args, noise.p1)
        elif kind == "pauli":
            add(args[1], args[:1])
            add("DEPOLARIZE1", args[:1], noise.p1)
        elif kind == "cx":
            add("CX", args)
            add("DEPOLARIZE2", args, noise.p2)
        elif kind in ("mid", "midz", "mx", "my", "mz"):
            if kind == "my":
                add("S_DAG", args[:1])
            if kind not in ("mz", "midz"):
                add("H", args[:1])
                add("DEPOLARIZE1", args[:1], noise.p1)
            c.append("M", [args[0]], noise.readout)
            if kind in ("mid", "midz"):
                add("DEPOLARIZE1", [q for q in active if q != args[0]], noise.idle)
        elif kind == "joint":
            add("DEPOLARIZE2", args, noise.joint * 15 / 16)
        elif kind == "wait":  # run 8: A, M, B wait as long as M's measurement (or the CX) would take
            add("DEPOLARIZE1", list(active), noise.idle)
        elif kind != "barrier":
            raise ValueError(f"unknown op {op}")
    return c


def simulate(settings: Sequence[Setting], triple: Sequence[int], noise: Noise, shots: int,
             seed: int = 0) -> list[np.ndarray]:
    """Per-shot bits (shots x clbits, column i = classical bit i) from the stim model."""
    out = []
    for i, s in enumerate(settings):
        c = to_stim(build_ops(s, triple), noise, triple)
        out.append(c.compile_sampler(seed=seed + i).sample(shots).astype(bool))
    return out


def single_fault_signature() -> tuple[list[str], list[str]]:
    """Residual Paulis on (A,B) that one fault in a mediated round can / cannot cause.

    Choi trick: reference qubits in Bell pairs with A and B, one deterministic fault injected, the ideal
    CNOT undone, the residual Pauli read by Bell measurement. Covers both gates' two-qubit faults, single
    faults on A, M, B before/between/after the gates, and a flipped mid-circuit readout of M.
    """
    import stim

    ra, a, m, b, rb = range(5)
    paulis = "IXYZ"

    def residual(step: int | None, fault: tuple[tuple[int, str], ...] = (), mflip: bool = False) -> str:
        c = stim.Circuit()
        for r, q in ((ra, a), (rb, b)):
            c.append("H", [r])
            c.append("CX", [r, q])

        def inject(at: int) -> None:
            if step == at:
                for q, p in fault:
                    if p != "I":
                        c.append(f"{p}_ERROR", [q], 1.0)

        inject(0)
        c.append("CX", [a, m])
        inject(1)
        c.append("CX", [m, b])
        inject(2)
        if mflip:
            c.append("Z_ERROR", [m], 1.0)
        c.append("MX", [m])
        c.append("CZ", [stim.target_rec(-1), a])
        inject(3)
        c.append("CX", [a, b])
        for r, q in ((ra, a), (rb, b)):
            c.append("CX", [r, q])
            c.append("H", [r])
        c.append("M", [ra, a, rb, b])
        s = c.compile_sampler(seed=1).sample(8)[:, -4:]
        if not (s == s[0]).all():
            raise AssertionError("residual Pauli is not deterministic")
        za, xa, zb, xb = (int(v) for v in s[0])
        name = {(0, 0): "I", (0, 1): "X", (1, 0): "Z", (1, 1): "Y"}
        return name[(za, xa)] + name[(zb, xb)]

    if residual(None) != "II":
        raise AssertionError("the noiseless mediated circuit is not CNOT(A->B)")
    reached: set[str] = {residual(None, mflip=True)}
    for step, pair in ((1, (a, m)), (2, (m, b))):
        for p, q in itertools.product(paulis, repeat=2):
            reached.add(residual(step, ((pair[0], p), (pair[1], q))))
    for step in range(4):
        for q in (a, m, b):
            if step == 3 and q == m:
                continue
            for p in paulis[1:]:
                reached.add(residual(step, ((q, p),)))
    everything = ["".join(t) for t in itertools.product(paulis, repeat=2)][1:]
    return sorted(reached - {"II"}), [p for p in everything if p not in reached]


def both_flip_mechanisms(s: Setting, triple: Sequence[int], crosstalk: Sequence[Sequence[int]] = (),
                         p: float = 0.001) -> list[str]:
    """Single fault mechanisms of the witness circuit that flip both final outcomes (stim error model).

    Every noise channel of the Noise model, plus depolarizing noise on A, M, B and on the given pairs after
    every operation. For 'mediated' this must be empty for any k; for 'direct' it is not.
    """
    import stim

    base = to_stim(build_ops(s, triple), Noise(p2=p, p1=p, readout=p, prep=p, idle=p), triple)
    c = stim.Circuit()
    for inst in base:
        c.append(inst)
        if inst.name in ("X_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"):
            continue
        c.append("DEPOLARIZE1", list(triple), p)
        for pair in crosstalk:
            c.append("DEPOLARIZE2", list(pair), p)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2)], 0)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 1)
    out = []
    for inst in c.detector_error_model(approximate_disjoint_errors=True).flattened():
        if inst.type == "error":
            obs = {t.val for t in inst.targets_copy() if t.is_logical_observable_id()}
            if obs == {0, 1}:
                out.append(str(inst))
    return out


def one_sided_faults(s: Setting, triple: Sequence[int], ops: Sequence[Op] | None = None) -> list[str]:
    """Single-qubit Paulis that break the premise of the sign theorem, tried before every elementary operation of
    the noiseless circuit: a Pauli on M that flips an outcome, one on A that flips the target's, one on the target
    that flips Z_A. Empty for the mediated witnesses and mid-only: Z_A and X_B, carried back through the circuit,
    stay on A and on B. So noise on M, on A-M, on M-B or on one of A, B alone cannot correlate the two outcomes;
    only an event that acts on A and B at the same moment can (see location_term). Run 9's rx-zq<Q>: Q is tried as M is."""
    import stim

    if not (s.mid_measured or s.factorial or s.readout):
        raise ValueError(f"{s.variant}: the premise is about the witnesses whose target is B")
    a, m, b = triple
    others = (m,) if s.readout_qubit < 0 else (m, s.readout_qubit)
    insts = []
    for inst in to_stim(build_ops(s, triple) if ops is None else ops, Noise(), triple):
        for group in inst.target_groups():  # stim merges consecutive gates of one kind: split them
            insts.append(stim.CircuitInstruction(inst.name, group, inst.gate_args_copy()))
    out = []
    for i, (q, p) in itertools.product(range(len(insts)), itertools.product((a, *others, b), "XYZ")):
        c = stim.Circuit()
        for j, inst in enumerate(insts):
            if j == i:
                c.append(f"{p}_ERROR", [q], 0.1)
            c.append(inst)
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2)], 0)
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 1)
        flips = set()
        for e in c.detector_error_model().flattened():
            if e.type == "error":
                flips |= {t.val for t in e.targets_copy() if t.is_logical_observable_id()}
        if (q in others and flips) or (q == a and 1 in flips) or (q == b and 0 in flips):
            out.append(f"{p} on {q} before {insts[i]} flips {sorted(flips)}")
    return out


def location_term(p10: float, p01: float, p11: float) -> float:
    """Exact contribution of one independent stochastic noise location to y = log(<zx> / (<z><x>)).

    p10, p01, p11: probabilities that it flips Z_A only, the target's X only, both. With a = p10 + p11 and
    b = p01 + p11 the term is log(1 + 4c / ((1-2a)(1-2b))), c = p11 - a*b: the covariance of the two flips at
    this location sets the sign. Zero when it cannot flip one of the outcomes (a = 0 or b = 0), negative when
    it can flip either (a, b > 0) but never both. Independent locations add, so y_k > 0 needs a location with c > 0, or
    noise outside the premise (non-Pauli, leakage, rates that vary between or inside shots).
    """
    a, b = p10 + p11, p01 + p11
    if min(p10, p01, p11) < 0 or p10 + p01 >= 0.5 or a >= 0.5 or b >= 0.5:
        raise ValueError(f"need non-negative probabilities with p10+p01, a, b < 1/2; got {p10}, {p01}, {p11}")
    return math.log((1 - 2 * (p10 + p01)) / ((1 - 2 * a) * (1 - 2 * b)))
