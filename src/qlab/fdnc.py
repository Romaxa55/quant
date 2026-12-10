"""Test of Kalai's fully depolarizing noise conjecture (FDNC) on a cloud QPU.

Kalai (arXiv:2609.33508) conjectures that the noise on entangled physical qubits always contains a joint
fully depolarizing part D_AB(rho) = I/4 (x) Tr_AB(rho) whose weight is comparable to a two-qubit gate
error. The sharp case (his §2.2) is a pair entangled only through a mediator: independent faults give such
a pair a joint part of order t^2, the conjecture gives order t.

Mediated CNOT (A-M and M-B coupled, A-B not), M starting the round in a computational state |c>:

    CX(A,M); CX(M,B); H(M); measure M -> m   =   CNOT(A->B), then Z_A^m and X_B^c (fixed in software)

After the measurement M is left in |m>, which is the c of the next round, so M is never reset. (On QI
Tuna-9 `reset` of one qubit re-initialises every qubit: probe job 977796. Do not use it mid-circuit.)

Witness (Kalai's own example, §2.2 footnote 2). A starts in a Z eigenstate, the target in an X eigenstate:
fixed points of the CNOT and untouched by both frame corrections. After k rounds measure Z_A and X_target.
No single fault in any round flips both outcomes (single_fault_signature; both_flip_mechanisms), so
independent faults leave the outcomes uncorrelated, while a joint depolarizing part of weight lam per round
gives <z x> (1 - lam)^k = <z><x>. Preparation and readout errors cancel in the ratio; the slope over k >= 1
removes anything that does not grow with the number of rounds.

Variants:
    mediated   witness, CNOT A->B through M: the case the conjecture is about
    direct     witness, CNOT on the coupled pair A->M: the joint weight of an ordinary gate (Kalai's t)
    spam       no gates: preparation/readout diagnostics of A, M and B (not used in the fit)
    bell-*     one round on A=|+>, target=|0>, measured in ZZ and XX: proves the gate entangles (§5.1)
    bellp-*    the same in ZZ, XX, YY, XY, YX, with a barrier before M's measurement: fidelity with the closest
               (|00> + e^{i theta}|11>)/sqrt2, so a fixed phase the pair picks up while M is measured (on Tuna-9
               q1 gains +133 deg while q3 is measured) does not hide entanglement
    mediated-barrier
               the mediated witness with the same barrier between CX(M,B) and M's measurement, so the target's last
               gate runs before M is read (QI may otherwise run it after: the target then waits out the measurement
               in |0> or |1>, depending on the preparation). In a run that has it, it is the verdict's witness (the
               gate bellp-mediated certifies) and `mediated` is a control that blocks nothing
    mid-only   the same rounds with no CX: M is measured every round exactly as in mediated-barrier, A and B wait.
               With A=|0> and the target in an X eigenstate the two CX are logically idle (CX(A,M) does nothing,
               CX(M,B) only puts a phase on M), so M enters each measurement in the same state in both; what differs is
               the physical gates. A covariance here needs no gate at all, so it is not what the conjecture is about
    twirled    mediated-barrier with Pauli twirling. Each instance puts random Paulis on A, M and B before each CX
               cycle and their images through it after (the idle qubit gets the same Pauli twice), and a random
               Pauli on A and on B before M's measurement window, undone after it; the ideal circuit is unchanged.
               Averaged over instances every cycle acts as a Pauli channel, so the sign theorem (one_sided_faults,
               location_term) also covers coherent errors of the gates and of idling. The covariance is taken over
               the mixture of instances (_analyze_twirl); identical untwirled copies of mediated-barrier and spam
               run next to it (plan_twirl). The Paulis follow from the circuit's name

Preparations: all four (A in |0>,|1> x target in |+>,|->) by default; `preps` restricts both the circuits and the
analysis, e.g. to A=|0>, which cannot relax.
"""

from __future__ import annotations

import base64
import itertools
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from decimal import ROUND_DOWN, Decimal

import numpy as np

VARIANTS = ("mediated", "direct")  # witness variants of a default run
WITNESSES = (*VARIANTS, "mediated-barrier", "mid-only", "twirled")  # every witness variant
SIGNS = tuple(itertools.product((0, 1), repeat=2))
BELL_PHASE_BASES = ("ZZ", "XX", "YY", "XY", "YX")
MEASURE = {"Z": "mz", "X": "mx", "Y": "my"}
Z95 = 1.959964  # two-sided 95%
Z95_ONE = 1.644854  # one-sided 95%
P_FLAG = 0.01  # goodness-of-fit / homogeneity p-value below which the result is flagged

# Op kinds: ("x", q) ("h", q) ("cx", c, t) ("mid", q, bit) mid-circuit X measurement (H, then Z measure)
#           ("mz", q, bit) ("mx", q, bit) ("my", q, bit) final Z / X / Y measurement ("barrier", *qs)
#           ("joint", a, b) conjectured joint depolarizing part: simulation only, no-op on hardware
#           ("pauli", q, "X" | "Y" | "Z") a twirl Pauli
Op = tuple


@dataclass(frozen=True)
class Setting:
    variant: str  # one of WITNESSES | "spam" | "bell-mediated" | "bell-direct" | "bellp-mediated" | "bellp-direct"
    rounds: int
    sa: int = 0  # witness: A prepared in |sa>, Z_A eigenvalue (-1)^sa
    sb: int = 0  # witness: target prepared in |+> or |->, X eigenvalue (-1)^sb
    basis: str = ""  # bell-*: "ZZ" or "XX"; bellp-*: one of BELL_PHASE_BASES (A's basis, then the target's)
    instance: int = -1  # >= 0: one of several instances of the same setting (twirled; copies in a twirl run)

    @property
    def name(self) -> str:
        if self.variant.startswith("bell"):
            return f"fdnc-{self.variant}-{self.basis}"
        tail = f"-t{self.instance}" if self.instance >= 0 else ""
        return f"fdnc-{self.variant}-k{self.rounds}-{'01'[self.sa]}{'+-'[self.sb]}{tail}"

    @property
    def mediated(self) -> bool:
        return "mediated" in self.variant.split("-") or self.variant == "twirled"

    @property
    def barrier_before_mid(self) -> bool:
        """A barrier between CX(M,B) and M's measurement keeps the target's last gate before M is read."""
        return self.variant in ("bellp-mediated", "mediated-barrier", "twirled")

    @property
    def mid_measured(self) -> bool:
        """M is measured every round and the target is B: the mediated witnesses and mid-only."""
        return self.mediated or self.variant == "mid-only"

    @property
    def n_mid(self) -> int:
        return self.rounds if self.mid_measured else 0

    @property
    def n_clbits(self) -> int:
        return 3 if self.variant == "spam" else self.n_mid + 2


def plan(rounds: Iterable[int] = (1, 2, 4), variants: Iterable[str] = VARIANTS, bell: bool = True,
         seed: int | None = 2026, preps: Iterable[Sequence[int]] = SIGNS, phase_bell: bool = False) -> list[Setting]:
    """All settings; shuffled (seeded) so that run order does not correlate with k or the variant.

    preps: (sa, sb) preparations of the witness and the no-gate diagnostic (default all four).
    phase_bell: entanglement check in five bases (bellp-*) instead of ZZ and XX (bell-*).
    variants: witness variants (WITNESSES); the Bell circuits of a pair (mediated or direct) are added once, after
    the first variant on that pair, so the default plan keeps the order (and shuffle) of earlier runs.
    """
    rounds, variants = sorted(set(rounds)), list(dict.fromkeys(variants))
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))  # order must not change the shuffle
    if len(preps) < 2 or any(p not in SIGNS for p in preps):
        raise ValueError(f"need at least two distinct preparations among 0+,0-,1+,1-, got {preps}")
    if len(rounds) < 2 or min(rounds) < 1:
        raise ValueError("need at least two round counts >= 1, e.g. 1,2 (the per-round weight is a slope; "
                         "k = 0 is a diagnostic and always included)")
    bad = [v for v in variants if v not in WITNESSES or v == "twirled"]
    if bad or not variants:
        raise ValueError(f"variants must be among {tuple(w for w in WITNESSES if w != 'twirled')}, got "
                         f"{bad or variants} (a twirled run is planned by plan_twirl, --twirl)")
    if "mediated-barrier" in variants and bell and not phase_bell:
        raise ValueError("mediated-barrier needs phase_bell: only the phase-robust Bell circuits have its barrier")
    if "mid-only" in variants and "mediated-barrier" not in variants:
        raise ValueError("mid-only is compared with mediated-barrier (the same barriers): run it next to it")
    if "mid-only" in variants and any(sa for sa, _ in preps):
        raise ValueError("mid-only needs A=|0> preparations (e.g. 0+,0-): with A=|1> the CX are not idle")
    out = [Setting("spam", 0, sa, sb) for sa, sb in preps]
    paired: set[str] = set()
    for v in variants:
        out += [Setting(v, k, sa, sb) for k in rounds for sa, sb in preps]
        if v == "mid-only":
            continue  # no gate: nothing to entangle
        pair = "mediated" if Setting(v, 1).mediated else "direct"
        if bell and pair not in paired:
            paired.add(pair)
            kind, bases = ("bellp", BELL_PHASE_BASES) if phase_bell else ("bell", ("ZZ", "XX"))
            out += [Setting(f"{kind}-{pair}", 1, basis=b) for b in bases]
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


TWIRL_MIN, COPIES_MIN = 8, 4  # instances per cell: the error of the mixture comes from their spread (jackknife)


def plan_twirl(rounds: Iterable[int], twirl: int, copies: int, preps: Iterable[Sequence[int]] = SIGNS,
               seed: int | None = 2026) -> list[Setting]:
    """A twirl run: the twirled witness (`twirl` random instances per k and preparation), identical untwirled copies
    of mediated-barrier and of spam (`copies` each) and the phase-robust Bell circuits, shuffled together so that
    drift between circuits hits every family alike."""
    rounds = sorted(set(rounds))
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))
    if len(preps) < 2 or any(p not in SIGNS for p in preps):
        raise ValueError(f"need at least two distinct preparations among 0+,0-,1+,1-, got {preps}")
    if len(rounds) < 2 or min(rounds) < 1:
        raise ValueError("need at least two round counts >= 1, e.g. 1,2")
    if twirl < TWIRL_MIN or copies < COPIES_MIN:
        raise ValueError(f"need at least {TWIRL_MIN} twirl instances and {COPIES_MIN} copies per cell: the error "
                         "of the mixture is estimated from their spread")
    out = [Setting("spam", 0, sa, sb, instance=t) for t in range(copies) for sa, sb in preps]
    out += [Setting("twirled", k, sa, sb, instance=t) for k in rounds for sa, sb in preps for t in range(twirl)]
    out += [Setting("mediated-barrier", k, sa, sb, instance=t) for k in rounds for sa, sb in preps
            for t in range(copies)]
    out += [Setting("bellp-mediated", 1, basis=b) for b in BELL_PHASE_BASES]
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


def _image_through_cx(pc: str, pt: str) -> tuple[str, str]:
    """Paulis (q_c, q_t) with CX (p_c x p_t) = (q_c x q_t) CX up to a phase."""
    bits = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
    name = {v: k for k, v in bits.items()}
    (xc, zc), (xt, zt) = bits[pc], bits[pt]
    return name[(xc, zc ^ zt)], name[(xt ^ xc, zt)]


def _paulis(on: dict[int, str]) -> list[Op]:
    return [("pauli", q, p) for q, p in on.items() if p != "I"]


def check_triple(triple: Sequence[int], edges: Iterable[Sequence[int]] | None = None) -> tuple[int, int, int]:
    """A-M and M-B must be coupled, A-B must not be (else 'mediated' is just a direct gate)."""
    if len(triple) != 3 or len(set(triple)) != 3 or min(triple) < 0:
        raise ValueError(f"need three distinct qubits A,M,B, got {tuple(triple)}")
    a, m, b = (int(q) for q in triple)
    if edges is not None:
        es = {frozenset(e) for e in edges}
        if frozenset((a, m)) not in es or frozenset((m, b)) not in es:
            raise ValueError(f"A-M ({a}-{m}) and M-B ({m}-{b}) must be coupled on this device")
        if frozenset((a, b)) in es:
            raise ValueError(f"A-B ({a}-{b}) are coupled directly; pick a triple where they are not")
    return a, m, b


def build_ops(s: Setting, triple: Sequence[int]) -> list[Op]:
    a, m, b = triple
    o: list[Op] = []
    if s.variant == "spam":
        if s.sa:
            o.append(("x", a))
        for q in (m, b):
            if s.sb:
                o.append(("x", q))
            o.append(("h", q))
        o.append(("barrier", a, m, b))
        return o + [("mz", a, 0), ("mx", m, 1), ("mx", b, 2)]

    tgt = b if s.mid_measured else m
    if s.variant.startswith("bell"):
        o.append(("h", a))
    else:
        if s.sa:
            o.append(("x", a))
        if s.sb:
            o.append(("x", tgt))
        o.append(("h", tgt))
    o.append(("barrier", a, m, b))
    rng = random.Random(f"fdnc-twirl:{s.name}") if s.variant == "twirled" else None
    for i in range(s.rounds):
        if s.variant == "mid-only":
            o.append(("mid", m, i))  # no CX: M is measured as in mediated-barrier, A and B wait
        elif rng is not None:
            # Every cycle is twirled on all three qubits: random Paulis before it, their images through it after.
            # The idle qubit gets the same Pauli twice. Barriers on both sides of the CX keep the transpiler from
            # cancelling that pair and the server from running the idle qubit's first Pauli late, after the CX
            # (QI runs an independent single-qubit gate as late as the next barrier allows).
            for (c, t), idle in (((a, m), b), ((m, b), a)):
                pc, pt, pi = rng.choice("IXYZ"), rng.choice("IXYZ"), rng.choice("IXYZ")
                o += [*_paulis({c: pc, t: pt, idle: pi}), ("barrier", a, m, b), ("cx", c, t), ("barrier", a, m, b),
                      *_paulis({**dict(zip((c, t), _image_through_cx(pc, pt))), idle: pi})]
            pa, pb = rng.choice("IXYZ"), rng.choice("IXYZ")  # M's measurement window: A and B idle
            o += [*_paulis({a: pa, b: pb}), ("barrier", a, m, b), ("mid", m, i), ("joint", a, b), ("barrier", a, m, b),
                  *_paulis({a: pa, b: pb})]
        elif s.mediated:
            o += [("cx", a, m), ("cx", m, b)]
            if s.barrier_before_mid:
                # the target's last H runs before M is measured: the pair then only picks up a phase
                o.append(("barrier", a, m, b))
            o += [("mid", m, i), ("joint", a, b)]
        else:
            o += [("cx", a, m), ("joint", a, m)]
        # Barriers keep the transpiler from deleting gates that are logically idle on these inputs
        # (e.g. a CZ right before Z measurements): we want their physical noise, not their logic.
        o.append(("barrier", a, m, b))
    n = s.n_mid
    if s.basis:
        return o + [(MEASURE[s.basis[0]], a, n), (MEASURE[s.basis[1]], tgt, n + 1)]
    return o + [("mz", a, n), ("mx", tgt, n + 1)]


def circuit(s: Setting, triple: Sequence[int]):
    """Qiskit circuit on physical qubits 0..max(triple); one classical register (QI numbers bits per register)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    qc = QuantumCircuit(QuantumRegister(max(triple) + 1, "q"), ClassicalRegister(s.n_clbits, "c"), name=s.name)
    for op in build_ops(s, triple):
        kind, args = op[0], op[1:]
        if kind == "x":
            qc.x(args[0])
        elif kind == "h":
            qc.h(args[0])
        elif kind == "cx":
            qc.cx(args[0], args[1])
        elif kind in ("mid", "mx"):
            qc.h(args[0])
            qc.measure(args[0], args[1])
        elif kind == "my":
            qc.sdg(args[0])
            qc.h(args[0])
            qc.measure(args[0], args[1])
        elif kind == "mz":
            qc.measure(args[0], args[1])
        elif kind == "barrier":
            qc.barrier(*args)
        elif kind == "pauli":
            getattr(qc, args[1].lower())(args[0])
        elif kind != "joint":
            raise ValueError(f"unknown op {op}")
    return qc


def transpile_options(triple: Sequence[int]) -> dict:
    """Pin A, M, B to the requested physical qubits; fail instead of routing through other qubits."""
    return {"optimization_level": 1, "initial_layout": list(range(max(triple) + 1)), "routing_method": "none"}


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
        elif kind in ("mid", "mx", "my", "mz"):
            if kind == "my":
                add("S_DAG", args[:1])
            if kind != "mz":
                add("H", args[:1])
                add("DEPOLARIZE1", args[:1], noise.p1)
            c.append("M", [args[0]], noise.readout)
            if kind == "mid":
                add("DEPOLARIZE1", [q for q in active if q != args[0]], noise.idle)
        elif kind == "joint":
            add("DEPOLARIZE2", args, noise.joint * 15 / 16)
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
    only an event that acts on A and B at the same moment can (see location_term)."""
    import stim

    if not s.mid_measured:
        raise ValueError(f"{s.variant}: the premise is about the witnesses whose target is B")
    a, m, b = triple
    insts = []
    for inst in to_stim(build_ops(s, triple) if ops is None else ops, Noise(), triple):
        for group in inst.target_groups():  # stim merges consecutive gates of one kind: split them
            insts.append(stim.CircuitInstruction(inst.name, group, inst.gate_args_copy()))
    out = []
    for i, (q, p) in itertools.product(range(len(insts)), itertools.product((a, m, b), "XYZ")):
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
        if (q == m and flips) or (q == a and 1 in flips) or (q == b and 0 in flips):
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


# ---------------------------------------------------------------- per-shot data

def bits_from_strings(strings: Sequence[str], n_clbits: int) -> np.ndarray:
    """Qiskit memory strings (classical bit 0 rightmost) -> bool array, column i = classical bit i."""
    if not strings:
        raise ValueError("no per-shot data")
    raw = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
    if raw.size != len(strings) * n_clbits or not np.isin(raw, (48, 49)).all():
        raise ValueError(f"expected {n_clbits}-character strings of 0/1, got e.g. {strings[0]!r}")
    return (raw.reshape(len(strings), n_clbits)[:, ::-1] - ord("0")).astype(bool)


def pack(bits: np.ndarray) -> dict:
    return {"shots": int(bits.shape[0]), "clbits": int(bits.shape[1]),
            "bits_b64": base64.b64encode(np.packbits(bits.reshape(-1))).decode("ascii")}


def unpack(d: dict) -> np.ndarray:
    flat = np.unpackbits(np.frombuffer(base64.b64decode(d["bits_b64"]), dtype=np.uint8),
                         count=d["shots"] * d["clbits"])
    return flat.reshape(d["shots"], d["clbits"]).astype(bool)


# ---------------------------------------------------------------- statistics helpers

def chi2_sf(x: float, dof: int) -> float:
    """P(chi^2_dof >= x) for integer dof (closed forms; no scipy)."""
    if dof < 1:
        return float("nan")
    if x <= 0:
        return 1.0
    h = x / 2
    if dof % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, dof // 2):
            term *= h / i
            total += term
        return math.exp(-h) * total
    total, term = 0.0, math.sqrt(x) * math.exp(-h) * math.sqrt(2 / math.pi)
    for i in range(1, (dof + 1) // 2):
        total += term
        term *= x / (2 * i + 1)
    return math.erfc(math.sqrt(h)) + total


def _ibeta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b): x^a (1-x)^b / (a B(a, b)) * 2F1(a+b, 1; a+1; x), a series of positive
    terms (no cancellation in small tails), on the side of the symmetry I_x(a, b) = 1 - I_{1-x}(b, a) where it
    converges fastest."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _ibeta(1.0 - x, b, a)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)) / a
    total, term, j = 1.0, 1.0, 0
    while term > 1e-17 * total and j < 100000:
        term *= x * (a + b + j) / (a + 1 + j)
        total += term
        j += 1
    return front * total


T_DOF_MAX = 2000.0


def t_sf(t: float, nu: float) -> float:
    """P(T_nu >= t), Student's t with nu > 0 degrees of freedom (nu need not be an integer). Above T_DOF_MAX (inf
    included) the tail of T_DOF_MAX is used: a little heavier than the true one, and the series stays short."""
    nu = min(nu, T_DOF_MAX)
    tail = 0.5 * _ibeta(nu / (nu + t * t), nu / 2, 0.5)
    return tail if t >= 0 else 1.0 - tail


def t_sigma(t: float, nu: float) -> float:
    """A t statistic with nu degrees of freedom, as the normal sigma with the same one-sided tail: a jackknife error
    from a few dozen instances has heavier tails than a normal one, so its 5 sigma is not the normal 5 sigma."""
    from statistics import NormalDist

    if math.isnan(t) or math.isnan(nu):
        return math.nan
    p = t_sf(abs(t), nu)
    return math.copysign(-NormalDist().inv_cdf(p) if p > 0 else math.inf, t)


def t_quantile(p: float, nu: float) -> float:
    """t with P(T_nu >= t) = p, 0 < p <= 1/2 (bisection)."""
    lo, hi = 0.0, 1.0
    while t_sf(hi, nu) > p:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf(mid, nu) > p else (lo, mid)
    return hi


def satterthwaite(parts: Iterable[tuple[float, float]]) -> float:
    """Effective degrees of freedom of a sum of independent variance estimates: parts = (variance, its dof).
    No variance at all (a noiseless simulation): inf."""
    parts = list(parts)
    den = sum(v * v / d for v, d in parts)
    return sum(v for v, _ in parts) ** 2 / den if den > 0 else math.inf


@dataclass
class Fit:
    slope: float
    slope_se: float
    chi2: float
    dof: int

    @property
    def p(self) -> float:
        return chi2_sf(self.chi2, self.dof) if self.dof > 0 else float("nan")


def _wls(ks: Sequence[float], ys: Sequence[float], ses: Sequence[float]) -> Fit:
    """Weighted straight-line fit y = a + slope * k."""
    k, y = np.asarray(ks, float), np.asarray(ys, float)
    w = 1.0 / np.square(np.maximum(np.asarray(ses, float), 1e-9))
    kb, yb = (w * k).sum() / w.sum(), (w * y).sum() / w.sum()
    sxx = float((w * (k - kb) ** 2).sum())
    if sxx <= 0:
        raise ValueError("need at least two different round counts k >= 1 for the slope")
    slope = float((w * (k - kb) * (y - yb)).sum() / sxx)
    chi2 = float((w * (y - yb - slope * (k - kb)) ** 2).sum())
    return Fit(slope, math.sqrt(1.0 / sxx), chi2, len(k) - 2)


# ---------------------------------------------------------------- analysis

@dataclass
class Stats:
    """Sign-corrected outcomes z (Z_A) and x (X_target); ideal value 1."""

    n: int
    z: float
    x: float
    zx: float
    cov: float  # covariance of z and x inside time windows (slow drift does not enter)
    cov_se: float
    lag: float  # covariance of z with the NEXT shot's x: bursts / shot-to-shot noise, not D
    lag_se: float
    flip_a: float
    flip_t: float
    flip_both: float

    def mean_se(self, v: float) -> float:
        return math.sqrt(max(1.0 - v * v, 1e-12) / self.n)

    @property
    def lam(self) -> float:
        return self.cov / self.zx if self.zx > 0.05 else float("nan")

    @property
    def lam_se(self) -> float:
        return self.cov_se / self.zx if self.zx > 0.05 else float("nan")


def _windowed_cov(pairs: Iterable[tuple[np.ndarray, np.ndarray]], window: int) -> tuple[float, float]:
    num = var = 0.0
    weight = 0
    for z, x in pairs:
        n_win = max(1, len(z) // window)
        for zw, xw in zip(np.array_split(z, n_win), np.array_split(x, n_win), strict=True):
            n = len(zw)
            if n < 2:
                continue
            d = (zw - zw.mean()) * (xw - xw.mean())
            c = float(d.mean()) * n / (n - 1)
            num += n * c
            var += n * max(float(np.mean(d * d)) - c * c, 0.0)
            weight += n
    if weight == 0:
        raise ValueError("not enough shots per window for a covariance")
    return num / weight, math.sqrt(var) / weight


def _stats(parts: Sequence[tuple[np.ndarray, np.ndarray]], window: int) -> Stats:
    z, x = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    cov, cov_se = _windowed_cov(parts, window)
    lag, lag_se = _windowed_cov([(pz[:-1], px[1:]) for pz, px in parts], window)
    return Stats(
        n=len(z), z=float(z.mean()), x=float(x.mean()), zx=float((z * x).mean()), cov=cov, cov_se=cov_se,
        lag=lag, lag_se=lag_se, flip_a=float(np.mean(z < 0)), flip_t=float(np.mean(x < 0)),
        flip_both=float(np.mean((z < 0) & (x < 0))),
    )


def _zx(s: Setting, bits: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
    if s.variant == "spam":
        a_col, t_col = 0, (1 if target == "M" else 2)
    else:
        a_col, t_col = s.n_mid, s.n_mid + 1
    z = (1 - 2 * bits[:, a_col].astype(np.int8)) * (1 - 2 * s.sa)
    x = (1 - 2 * bits[:, t_col].astype(np.int8)) * (1 - 2 * s.sb)
    return z.astype(np.float64), x.astype(np.float64)


def _bell_parity(s: Setting, bits: np.ndarray) -> np.ndarray:
    """Product of the two final outcomes as +-1, after the software frame of the mediated gate."""
    n = s.n_mid
    a, t = bits[:, n].astype(np.int8), bits[:, n + 1].astype(np.int8)
    if s.mediated and s.basis[0] in "XY":
        a = a ^ np.bitwise_xor.reduce(bits[:, :n].astype(np.int8), axis=1)  # Z_A^m flips X_A and Y_A
    # X_B^c (c = M's value at the start of a round) is the identity in round 1: M starts in |0>.
    return (1 - 2 * (a ^ t)).astype(np.float64)


def _decayed(g: Stats) -> bool:
    return not math.isfinite(g.lam)


def _lam_fit(groups: dict[int, Stats], what: str = "all preparations") -> Fit:
    ks = sorted(k for k in groups if k >= 1)
    ys, ses = [], []
    for k in ks:
        g = groups[k]
        if _decayed(g):
            raise ValueError(f"{what}, k={k}: <z x> = {g.zx:.3f}, the signal decayed; use fewer rounds")
        lam = min(g.lam, 0.999)
        ys.append(-math.log1p(-lam))
        ses.append(g.lam_se / (1 - lam))
    return _wls(ks, ys, ses)


def _per_round(f: Fit) -> tuple[float, float]:
    return -math.expm1(-f.slope), math.exp(-f.slope) * f.slope_se


@dataclass
class Variant:
    name: str
    target: str
    groups: dict[int, Stats]  # k -> pooled over the preparations; 0 = spam diagnostic
    fit: Fit
    lam: float
    lam_se: float
    per_prep: dict[str, tuple[float, float]]
    homog_chi2: float
    homog_p: float
    lag: float
    lag_se: float
    fid: dict[str, float]
    p_detect: float  # per round, probability that an error flips Z_A or X_t (<= total gate error)
    p_detect_se: float
    q_both: float  # per round, probability that it flips both
    q_both_se: float
    dropped: list[str]  # preparation/k cells left out of the homogeneity test because their signal decayed


def _variant(name: str, target: str, parts: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
             spam: list[tuple[np.ndarray, np.ndarray]], window: int) -> Variant:
    ks = sorted({k for k, _, _ in parts})
    groups = {k: _stats([v for (kk, _, _), v in parts.items() if kk == k], window) for k in ks}
    groups[0] = _stats(spam, window)
    fit = _lam_fit(groups, f"{name}, all preparations")
    lam, lam_se = _per_round(fit)

    per_prep, dropped = {}, []
    for sa, sb in sorted({(sa, sb) for _, sa, sb in parts}):
        key = f"{'01'[sa]}{'+-'[sb]}"
        cells = {k: _stats([parts[(k, sa, sb)]], window) for k in ks}
        live = {k: g for k, g in cells.items() if not _decayed(g)}
        dropped += [f"{key} k={k} (<z x> = {g.zx:.3f})" for k, g in cells.items() if _decayed(g)]
        if len(live) >= 2:
            per_prep[key] = _per_round(_lam_fit(live, key))
        else:
            dropped.append(f"{key}: fewer than two k left, preparation not tested")
    if len(per_prep) < 2:
        raise ValueError(f"{name}: fewer than two preparations keep a signal; use fewer rounds")
    w = {key: 1 / max(se, 1e-9) ** 2 for key, (_, se) in per_prep.items()}
    mean = sum(w[key] * v for key, (v, _) in per_prep.items()) / sum(w.values())
    homog = sum(w[key] * (v - mean) ** 2 for key, (v, _) in per_prep.items())

    lag_num = sum(groups[k].lag / groups[k].lag_se ** 2 for k in ks if groups[k].lag_se > 0)
    lag_w = sum(1 / groups[k].lag_se ** 2 for k in ks if groups[k].lag_se > 0)
    lag, lag_se = (lag_num / lag_w, math.sqrt(1 / lag_w)) if lag_w else (0.0, 0.0)

    fid, fid_se = {}, {}
    for key in ("z", "x", "zx"):
        means = [max(getattr(groups[k], key), 1e-6) for k in ks]
        f = _wls(ks, [math.log(v) for v in means], [groups[k].mean_se(v) / v for k, v in zip(ks, means, strict=True)])
        fid[key], fid_se[key] = math.exp(f.slope), math.exp(f.slope) * f.slope_se
    fa, ft, fat = fid["z"], fid["x"], fid["zx"]
    return Variant(
        name, target, groups, fit, lam, lam_se, per_prep, homog, chi2_sf(homog, len(per_prep) - 1), lag, lag_se,
        fid, p_detect=1 - (1 + fa + ft + fat) / 4, p_detect_se=sum(fid_se.values()) / 4,
        q_both=(1 - fa - ft + fat) / 4, q_both_se=sum(fid_se.values()) / 4, dropped=dropped,
    )


@dataclass
class Result:
    lines: list[str]
    metrics: dict


def analyze(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
            window: int = 4096, preps: Iterable[Sequence[int]] | None = None) -> Result:
    """preps: analyse only these (sa, sb) preparations of the witness and the no-gate diagnostic."""
    if len(settings) != len(bits):
        raise ValueError(f"{len(settings)} settings but {len(bits)} results")
    if preps is not None:
        keep = {(int(sa), int(sb)) for sa, sb in preps}
        avail = {(s.sa, s.sb) for s in settings if s.variant == "spam"}
        if not keep <= avail:
            raise ValueError(f"preparations {sorted(keep - avail)} are not in this run (it has {sorted(avail)})")
        pairs = [(s, arr) for s, arr in zip(settings, bits, strict=True)
                 if not (s.variant == "spam" or s.variant in WITNESSES) or (s.sa, s.sb) in keep]
        settings, bits = [s for s, _ in pairs], [arr for _, arr in pairs]
    if window < 2:
        raise ValueError("window must be >= 2 shots")
    a, m, b = triple
    for s, arr in zip(settings, bits, strict=True):
        if arr.ndim != 2 or arr.shape[1] != s.n_clbits:
            raise ValueError(f"{s.name}: expected {s.n_clbits} classical bits, got shape {arr.shape}")
    if any(s.instance >= 0 for s in settings):
        return _analyze_twirl(settings, bits, triple, window)
    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_preps = sorted({(s.sa, s.sb) for s, _ in spam})
    if len(spam_preps) < 2 or len(spam_preps) != len(spam):
        raise ValueError("no-gate (spam) settings of at least two distinct preparations are required")
    for v in WITNESSES:
        for k in sorted({s.rounds for s in settings if s.variant == v}):
            have = sorted({(s.sa, s.sb) for s in settings if s.variant == v and s.rounds == k})
            if have != spam_preps:
                raise ValueError(f"{v} k={k}: preparations {have} differ from the no-gate ones {spam_preps}")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "lam = joint fully depolarizing weight per round (z/x covariance witness, slope over k >= 1)."]
    metrics: dict = {"triple": [a, m, b], "window": window}
    if len(spam_preps) < len(SIGNS):
        keys = [_prep_key(*p) for p in spam_preps]
        lines.append(f"Preparations: {', '.join(keys)} only (of {', '.join(_prep_key(*p) for p in SIGNS)}).")
        metrics["preparations"] = keys
    # the verdict's witness: with the barrier when the run has it (the gate that bellp-mediated certifies)
    primary = "mediated-barrier" if any(s.variant == "mediated-barrier" for s in settings) else "mediated"
    flags: list[str] = []  # block the verdict on the mediated pair
    ref_flags: list[str] = []  # the direct gate cannot serve as a reference: no comparison with it at all
    direct_flags: list[str] = []  # the direct gate's covariance is unreliable: no comparison that uses it
    control_flags: list[str] = []  # the mediated witness without the barrier, next to the barrier one: blocks nothing
    mid_flags: list[str] = []  # block the measurement-only reading and the gate check, not the verdict

    # 1. does the gate entangle at all?  F(Phi+) >= (<XX> + <ZZ>)/2 > 1/2 proves entanglement
    entangled: dict[str, bool] = {}
    for name in ("bell-direct", "bell-mediated"):
        if any(s.variant == "bellp" + name[4:] for s in settings):
            ok = _phase_bell_check("bellp" + name[4:], settings, bits, lines, metrics)
            if ok is not None:
                entangled[name] = ok
            continue
        e = {}
        for s, arr in zip(settings, bits, strict=True):
            if s.variant == name:
                par = _bell_parity(s, arr)
                e[s.basis] = (float(par.mean()), math.sqrt(max(1 - par.mean() ** 2, 1e-12) / len(par)))
        if set(e) == {"XX", "ZZ"}:
            f_lo = (e["XX"][0] + e["ZZ"][0]) / 2
            f_se = math.hypot(e["XX"][1], e["ZZ"][1]) / 2
            ok = entangled[name] = f_lo - Z95 * f_se > 0.5
            pair = "A,B" if name.endswith("mediated") else "A,M"
            lines.append(f"Entanglement check, {name[5:]:8s} ({pair}): <XX>={e['XX'][0]:+.3f} <ZZ>={e['ZZ'][0]:+.3f}"
                         f"  ->  Bell fidelity >= {_down(f_lo, 3)} +- {_up(Z95 * f_se, 3)}  "
                         f"{'entangled' if ok else 'NOT shown to be entangled'}")
            metrics[name] = {"XX": e["XX"], "ZZ": e["ZZ"], "fidelity_lower": f_lo, "fidelity_se": f_se,
                             "entangled": ok}
    if not entangled.get("bell-mediated"):
        flags.append("entanglement of the mediated pair is not shown" +
                     ("" if "bell-mediated" in entangled else " (no bell-mediated circuits in this run)") +
                     ": the conjecture makes no prediction without it")
    if (primary == "mediated-barrier" and any(s.variant == "bell-mediated" for s in settings)
            and not any(s.variant == "bellp-mediated" for s in settings)):
        flags.append("entanglement was checked without the barrier the mediated-barrier witness has")
    if not entangled.get("bell-direct") and any(s.variant == "direct" for s in settings):
        ref_flags.append("the direct gate is not shown to entangle" +
                         ("" if "bell-direct" in entangled else " (no bell-direct circuits in this run)"))

    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")
        mid_flags.append(flags[-1])

    variants: dict[str, Variant] = {}
    for name, target in (("direct", "M"), ("mediated", "B"), ("mediated-barrier", "B"), ("mid-only", "B")):
        parts = {(s.rounds, s.sa, s.sb): _zx(s, arr, target)
                 for s, arr in zip(settings, bits, strict=True) if s.variant == name}
        if parts:
            try:
                variants[name] = _variant(name, target, parts, [_zx(s, arr, target) for s, arr in spam], window)
            except ValueError as exc:
                if name == primary:
                    raise
                if name == "direct":
                    ref_flags.append(f"no usable direct-gate fit: {exc}")  # a broken reference blocks only comparisons
                elif name == "mid-only":
                    mid_flags.append(f"no usable fit: {exc}")
                else:
                    control_flags.append(f"no usable fit: {exc}")

    for name, v in variants.items():
        ks = "  ".join(f"k={k}: {v.groups[k].lam:+.4f}" for k in sorted(v.groups))
        what = {"direct": "CNOT A->M directly  ", "mid-only": "M measured, no CX   "}.get(name, "CNOT A->B through M ")
        lines.append(f"{name:8s} {what} lam = {v.lam:+.4f} +- {Z95 * v.lam_se:.4f}   "
                     f"fit chi2/dof = {v.fit.chi2:.1f}/{v.fit.dof}   [{ks}]")
        pp = "  ".join(f"{key}: {lam:+.4f}" for key, (lam, _) in v.per_prep.items())
        lines.append(f"         per preparation {pp}   homogeneity p = {v.homog_p:.2g}   "
                     f"next-shot covariance {v.lag:+.5f} +- {v.lag_se:.5f} (1 sigma)")
        if v.dropped:
            lines.append(f"         ({name}: homogeneity test leaves out {'; '.join(v.dropped)})")
        if v.fit.dof == 0:
            lines.append(f"         ({name}: two round counts, so linearity in k is not tested)")
        metrics[name] = {
            "lam": v.lam, "lam_se": v.lam_se, "fit": asdict(v.fit), "fit_p": v.fit.p,
            "per_preparation": v.per_prep, "homogeneity_chi2": v.homog_chi2, "homogeneity_p": v.homog_p,
            "homogeneity_dropped": v.dropped, "lag_cov": v.lag, "lag_cov_se": v.lag_se, "fidelities": v.fid,
            "p_detect": v.p_detect, "p_detect_se": v.p_detect_se, "q_both": v.q_both, "q_both_se": v.q_both_se,
            "groups": {str(k): asdict(g) for k, g in sorted(v.groups.items())},
        }
        scope = (direct_flags if name == "direct" else flags if name == primary
                 else mid_flags if name == "mid-only" else control_flags)
        if v.fit.dof > 0 and v.fit.p < P_FLAG:
            scope.append(f"{name}: lam does not grow linearly with k (fit p = {v.fit.p:.2g})")
        if v.homog_p < P_FLAG:
            scope.append(f"{name}: lam differs between preparations (p = {v.homog_p:.2g}); a joint depolarizing "
                         "part would not depend on the input")
        if v.lag_se > 0 and abs(v.lag) > 3 * v.lag_se:
            scope.append(f"{name}: outcomes correlate across consecutive shots "
                         f"({_sigma(v.lag / v.lag_se, '+')} sigma): bursts or drift faster than the window")

    med, dire = variants.get(primary), variants.get("direct")
    if med is not None:
        sig = med.lam / med.lam_se if med.lam_se > 0 else 0.0
        lam_hi = max(med.lam, 0.0) + Z95_ONE * med.lam_se
        w_hi = 4 * (max(med.q_both, 0.0) + Z95_ONE * med.q_both_se)
        metrics.update(lam_sigma=sig, lam_upper95=lam_hi, w_markov_upper95=w_hi)
        lines.append(f"Mediated pair, both outcomes flipped per round: {med.q_both:+.4f} -> weight of D "
                     f"w <= {_up(w_hi, 4)} (95%; Pauli Markovian noise, every flip of both outcomes counted as D)")
        if sig < -3:
            flags.append(f"{primary}: lam is {_sigma(sig)} sigma below zero, which independent faults cannot do")
        if flags:
            lines += ["NO VERDICT: " + f for f in flags]
        elif sig >= 5:
            lines.append(f"EXCESS: joint part on a pair that never interacted, lam = {med.lam:.4f} "
                         f"({_sigma(sig)} sigma). Before any claim: rerun, other triples, another backend, "
                         "full process tomography (§5.1).")
        elif sig >= 3:
            lines.append(f"HINT ({_sigma(sig)} sigma), not a result: replicate before reading anything into it.")
        else:
            lines.append(f"Not detected ({_sigma(sig, '+')} sigma): lam({primary}) < {_up(lam_hi, 4)} per round "
                         "(95% one-sided).")
        lines += ["Direct gate unusable as a reference: " + f for f in ref_flags]
        lines += ["Direct gate flagged (its covariance enters nothing above): " + f for f in direct_flags]
        lines += ["Control without the barrier flagged (enters nothing above): " + f for f in control_flags]
        if dire is not None and not flags and not ref_flags:
            num = max(med.lam, 0.0) + Z95 * med.lam_se  # 97.5% here and 97.5% on the denominator: 95% jointly
            den = dire.p_detect - Z95 * dire.p_detect_se
            if den > 0:
                c_hi = metrics["c_vs_gate_error_upper95"] = num / den
                lines.append(f"Relative to the direct gate's detected error per round ({dire.p_detect:.4f}, "
                             f">= {_down(den, 4)}): c < {_up(c_hi, 2)} (95%). This is the abstract's wording; "
                             "§2.2 defines t as a channel-component weight, not the total gate error.")
                if c_hi >= 1:
                    lines.append("  The bound does not exclude a weight comparable to the gate error.")
            else:
                lines.append("The direct gate's error is not resolved: c relative to it is undefined.")
            d_lo = dire.lam - Z95 * dire.lam_se
            metrics["direct_lam_lower975"] = d_lo
            if direct_flags:
                lines.append("Kalai, §2.2 (t = joint weight of the direct gate): withheld, the direct gate is flagged.")
            elif d_lo > 0:
                metrics["c_vs_direct_joint_upper95"] = num / d_lo
                lines.append(f"Kalai, §2.2 (t = joint weight of the direct gate): lam(direct) = {dire.lam:.4f}, "
                             f"so lam({primary})/lam(direct) < {_up(num / d_lo, 2)} (95%).")
            else:
                lines.append(f"Kalai, §2.2: the direct gate's own joint weight is not resolved "
                             f"(lam = {dire.lam:+.4f} +- {Z95 * dire.lam_se:.4f}), "
                             "so the §2.2 ratio is undefined here.")
    if {"mediated", "mediated-barrier"} <= {s.variant for s in settings}:
        _barrier_check(settings, bits, variants, spam, window, lines, metrics)
    if any(s.variant == "mid-only" for s in settings):
        _mid_only_check(variants, primary, flags, mid_flags, lines, metrics)
    metrics.update(flags=flags, reference_flags=ref_flags, direct_flags=direct_flags)
    if primary == "mediated-barrier":
        metrics.update(verdict_witness=primary, control_flags=control_flags)
    return Result(lines, metrics)


@dataclass
class Mixture:
    """One family of a twirl run (the twirled instances, or identical copies), each k pooled over the preparations."""

    name: str
    y: dict[int, float]  # -log(1 - cov/<zx>), cov of the mixture of the family's circuits
    se: dict[int, float]  # jackknife over instances
    zx: dict[int, float]
    between: dict[int, float]  # covariance of the circuits' means / <zx>: the twirl, or drift between circuits
    between_se: dict[int, float]
    instances: dict[int, int]  # per preparation
    shot_se: dict[int, float]  # y's error from shot noise alone: the fixed weights of the fit
    fit: Fit
    lam: float
    lam_se: float
    dof: float  # of lam_se: Satterthwaite over the jackknife errors of the k >= 1 points (instances - 1 each)


def _sums(z: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """One circuit: shots, sums of z, x and z*x, shots times the covariance inside windows (as analyze has it), and
    the square of shots times its shot-noise error."""
    cov, se = _windowed_cov([(z, x)], window)
    return np.array([len(z), z.sum(), x.sum(), (z * x).sum(), len(z) * cov, (len(z) * se) ** 2], float)


def _mixture_point(cells: Sequence[dict[int, np.ndarray]], drop: int | None = None) -> tuple[float, float, float, float]:
    """cells: per preparation, instance -> _sums. Inside a preparation the covariance of the mixture of its
    instances is the mean covariance inside them plus the covariance of their means; preparations are pooled by
    shots, as analyze pools them. Returns (covariance, <zx>, covariance of the means, shot-noise variance of the
    covariance inside the instances)."""
    n_all = cov = zx = between = shot = 0.0
    for inst in cells:
        r = np.array([v for t, v in inst.items() if t != drop])
        n = r[:, 0].sum()
        btw = float(np.sum(r[:, 0] * (r[:, 1] / r[:, 0] - r[:, 1].sum() / n) * (r[:, 2] / r[:, 0] - r[:, 2].sum() / n)))
        cov += r[:, 4].sum() + btw
        between += btw
        zx += r[:, 3].sum()
        shot += r[:, 5].sum()
        n_all += n
    return cov / n_all, zx / n_all, between / n_all, shot / n_all ** 2


def _y(cov: float, zx: float) -> float:
    return -math.log1p(-min(cov / zx, 0.999))


def _cell_zx(cell: dict[int, np.ndarray]) -> float:
    r = np.array(list(cell.values()))
    return float(r[:, 3].sum() / r[:, 0].sum())


def _mixture_curve(by: dict[tuple[int, int, int], dict[int, np.ndarray]], preps: Sequence[tuple[int, int]],
                   ks: Sequence[int], name: str, need: int) -> Mixture:
    """y_k of the mixture for each k, its error from leaving out one instance number at a time (in every
    preparation at once: instances are independent draws), and the per-round weight from the slope over k >= 1."""
    y, se, zx, btw, btw_se, sizes, shot_se = {}, {}, {}, {}, {}, {}, {}
    for k in ks:
        cells = [by.get((k, sa, sb), {}) for sa, sb in preps]
        ts = sorted(cells[0])
        if any(sorted(c) != ts for c in cells):
            raise ValueError(f"{name}, k={k}: the preparations have different instances")
        least = need if k else COPIES_MIN  # k = 0: the spam copies
        if len(ts) < least:
            raise ValueError(f"{name}, k={k}: {len(ts)} instances per preparation, the error needs {least}")
        cov, zx_k, b, shot = _mixture_point(cells)
        if zx_k <= 0.05:
            raise ValueError(f"{name}, k={k}: <z x> = {zx_k:.3f}, the signal decayed; use fewer rounds")
        loo = np.array([(_y(c, z), bb / z) for c, z, bb, _ in (_mixture_point(cells, drop=t) for t in ts)])
        jk = math.sqrt((len(ts) - 1) / len(ts)) * np.sqrt(((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
        y[k], zx[k], btw[k], se[k], btw_se[k] = _y(cov, zx_k), zx_k, b / zx_k, float(jk[0]), float(jk[1])
        shot_se[k] = math.sqrt(shot) / zx_k / (1 - min(cov / zx_k, 0.999))
        sizes[k] = len(ts)
    pos = [k for k in ks if k >= 1]
    fit = _fit_fixed(pos, y, se, shot_se)
    lam, lam_se = _per_round(fit)
    return Mixture(name, y, se, zx, btw, btw_se, sizes, shot_se, fit, lam, lam_se,
                   _slope_dof(pos, se, shot_se, sizes))


def _slope_coeffs(ks: Sequence[int], weight_se: dict[int, float]) -> dict[int, float]:
    """c_k of the weighted least-squares slope sum_k c_k y_k, weights 1/weight_se^2."""
    w = {k: 1 / max(weight_se[k], 1e-9) ** 2 for k in ks}
    kb = sum(w[k] * k for k in ks) / sum(w.values())
    sxx = sum(w[k] * (k - kb) ** 2 for k in ks)
    if sxx <= 0:
        raise ValueError("need at least two different round counts k >= 1 for the slope")
    return {k: w[k] * (k - kb) / sxx for k in ks}


def _fit_fixed(ks: Sequence[int], y: dict[int, float], se: dict[int, float], weight_se: dict[int, float]) -> Fit:
    """Straight line y = a + slope * k with fixed weights (from shot noise) and the variance of the slope from the
    points' own errors se (jackknife). Weights taken from the same jackknife errors would favour points whose error
    came out low by chance and make the slope's error too small. The chi^2 of the linearity test is that of the best
    line in the errors se: the fixed-weight line does not minimise it, and its chi^2 would flag curvature too often."""
    c = _slope_coeffs(ks, weight_se)
    slope = sum(c[k] * y[k] for k in ks)
    chi2 = _wls(ks, [y[k] for k in ks], [se[k] for k in ks]).chi2
    return Fit(slope, math.sqrt(sum((c[k] * se[k]) ** 2 for k in ks)), chi2, len(ks) - 2)


def _slope_dof(ks: Sequence[int], se: dict[int, float], weight_se: dict[int, float], sizes: dict[int, int]) -> float:
    """Degrees of freedom of that slope: Satterthwaite over the points, each variance from a jackknife over
    sizes[k] instances."""
    c = _slope_coeffs(ks, weight_se)
    return satterthwaite(((c[k] * se[k]) ** 2, sizes[k] - 1) for k in ks)


def _family(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, window: int):
    """(k, sa, sb) -> instance -> _sums, and k -> the circuits' (z, x) for the next-shot covariance."""
    by: dict[tuple[int, int, int], dict[int, np.ndarray]] = {}
    raw: dict[int, list] = {}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant:
            continue
        if s.instance < 0:
            raise ValueError(f"{s.name}: in a twirl run every spam, twirled and mediated-barrier circuit is numbered")
        z, x = _zx(s, arr, "B")
        cell = by.setdefault((s.rounds, s.sa, s.sb), {})
        if s.instance in cell:
            raise ValueError(f"{s.name} appears twice")
        cell[s.instance] = _sums(z, x, window)
        raw.setdefault(s.rounds, []).append((z, x))
    return by, raw


def _lag(raw: dict[int, list], window: int) -> tuple[float, float]:
    """Covariance of z with the next shot's x inside each circuit, inverse-variance mean over k (as in analyze)."""
    parts = [_windowed_cov([(z[:-1], x[1:]) for z, x in raw[k]], window) for k in sorted(raw)]
    w = sum(1 / se ** 2 for _, se in parts if se > 0)
    if not w:
        return 0.0, 0.0
    return sum(c / se ** 2 for c, se in parts if se > 0) / w, math.sqrt(1 / w)


def _homogeneity(by, preps, ks, name, need) -> tuple[dict[str, tuple[float, float]], list[str], float]:
    """Per-round weight of each preparation alone (its decayed k left out) and the chi^2 p-value of their spread."""
    per, dropped = {}, []
    for p in preps:
        key = _prep_key(*p)
        live = [k for k in ks if _cell_zx(by[(k, *p)]) > 0.05]
        dropped += [f"{key} k={k}" for k in ks if k not in live]
        if len(live) >= 2:
            one = _mixture_curve(by, [p], live, f"{name} {key}", need)
            per[key] = (one.lam, one.lam_se)
    if len(per) < 2:
        return per, dropped, float("nan")
    w = {key: 1 / max(se, 1e-9) ** 2 for key, (_, se) in per.items()}
    mean = sum(w[key] * v for key, (v, _) in per.items()) / sum(w.values())
    chi2 = sum(w[key] * (v - mean) ** 2 for key, (v, _) in per.items())
    return per, dropped, chi2_sf(chi2, len(per) - 1)


def _t_sig(value: float, se: float, dof: float) -> float:
    """value / se as a normal sigma with the same t tail. An error of exactly 0 (no noise at all) gives +-inf, or 0
    for a zero value; NaN in either gives NaN. Callers flag anything that is not finite."""
    if math.isnan(value) or math.isnan(se):
        return math.nan
    if se > 0:
        return t_sigma(value / se, dof)
    return math.copysign(math.inf, value) if value else 0.0


def _reading(cur: Mixture) -> tuple[float, float, str]:
    """(sigma, 95% one-sided upper bound, words) of a mixture's lam; sigma from the t tail with its dof."""
    sig = _t_sig(cur.lam, cur.lam_se, cur.dof)
    if not math.isfinite(sig):
        return sig, math.nan, f"no reading (sigma {_sigma(sig)}: lam or its error is not a number, or the error is 0)"
    hi = max(cur.lam, 0.0) + t_quantile(0.05, cur.dof) * cur.lam_se
    if sig >= 5:
        return sig, hi, f"EXCESS-sized ({_sigma(sig)} sigma)"
    if sig >= 3:
        return sig, hi, f"HINT-sized ({_sigma(sig)} sigma)"
    return sig, hi, f"not detected ({_sigma(sig, '+')} sigma), lam < {_up(hi, 4)} (95% one-sided)"


TWIRL_FAMILIES = (("twirled", "twirled", TWIRL_MIN), ("mediated-barrier", "untwirled copies", COPIES_MIN))
DRIFT_RELEVANT = 0.25  # drift between circuits blocks the verdict if it could move lam by this many of its errors


def _analyze_twirl(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                   window: int) -> Result:
    """A twirl run (plan_twirl); analyze calls it when the circuits are numbered. The verdict reads the twirled
    witness: the covariance of the mixture of its instances (each instance alone keeps its own coherent errors;
    their mixture is what the twirl turns into a Pauli channel), error from the spread between instances
    (jackknife), thresholds as in analyze. The untwirled copies give drift between circuits (the covariance of
    their means) and a secondary reading of the untwirled witness."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "twirled"})
    if len(preps) < 2:
        raise ValueError("a twirl run needs the twirled witness in at least two preparations")
    for v in ("spam", "mediated-barrier"):
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the twirled ones {preps}")
    extra = sorted({s.variant for s in settings} - {"spam", "twirled", "mediated-barrier", "bellp-mediated"})
    if extra:
        raise ValueError(f"a twirl run has no {', '.join(extra)} circuits")
    ks = sorted({s.rounds for s in settings if s.variant == "twirled"})
    if sorted({s.rounds for s in settings if s.variant == "mediated-barrier"}) != ks:
        raise ValueError("the twirled witness and the untwirled copies must have the same k")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "lam = joint fully depolarizing weight per round, from the Pauli-twirled witness: covariance of the "
             "mixture of its instances, slope over k >= 1, error from the spread between instances (jackknife); "
             "sigma = the normal sigma with the same tail as that t statistic.",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    metrics: dict = {"triple": [a, m, b], "window": window, "verdict_witness": "twirled",
                     "preparations": [_prep_key(*p) for p in preps]}
    flags: list[str] = []  # block the verdict
    notes: list[str] = []  # flags of the untwirled copies: printed next to their reading, block nothing
    no_fit = ""  # the copies have no usable fit: no untwirled reading, no difference, drift unchecked

    ok = _phase_bell_check("bellp-mediated", settings, bits, lines, metrics)
    if not ok:
        flags.append("entanglement of the mediated pair is not shown" +
                     ("" if ok is not None else " (no bellp-mediated circuits in this run)") +
                     ": the conjecture makes no prediction without it")

    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")

    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for variant, label, need in TWIRL_FAMILIES:
        by, raw = _family(settings, bits, variant, window)
        scope = flags if variant == "twirled" else notes
        try:
            cur = _mixture_curve({**by, **spam_by}, preps, [0, *ks], label, need)
        except ValueError as exc:
            if variant == "twirled":
                raise
            no_fit = f"no usable fit: {exc}"
            continue
        curves[variant] = cur
        per, dropped, homog_p = _homogeneity(by, preps, ks, label, need)
        lag, lag_se = _lag(raw, window)
        lines.append(f"{label}: lam = {cur.lam:+.4f} +- {t_quantile(0.025, cur.dof) * cur.lam_se:.4f} (95%, "
                     f"{cur.dof:.0f} dof)   fit chi2/dof = {cur.fit.chi2:.1f}/{cur.fit.dof}   ["
                     + "  ".join(f"k={k}: {cur.y[k]:+.4f}" for k in sorted(cur.y)) + "]")
        lines.append(f"    instances per preparation: {min(n for k, n in cur.instances.items() if k)} at k >= 1, "
                     f"{cur.instances[0]} at k=0; covariance of the circuits' means / <zx>: "
                     + "  ".join(f"k={k}: {cur.between[k]:+.4f}" for k in sorted(cur.between)))
        lines.append("    per preparation " + "  ".join(f"{key}: {v:+.4f}" for key, (v, _) in per.items())
                     + f"   homogeneity p = {homog_p:.2g}   next-shot covariance {lag:+.5f} +- {lag_se:.5f} (1 sigma)")
        if dropped:
            lines.append(f"    (homogeneity test leaves out the decayed {'; '.join(dropped)})")
        if cur.fit.dof > 0 and cur.fit.p < P_FLAG:
            scope.append(f"{label}: lam does not grow linearly with k (fit p = {cur.fit.p:.2g})")
        if math.isnan(homog_p):
            scope.append(f"{label}: fewer than two preparations keep a signal, homogeneity not tested")
        elif homog_p < P_FLAG:
            scope.append(f"{label}: lam differs between preparations (p = {homog_p:.2g}); a joint depolarizing part "
                         "would not depend on the input")
        if lag_se > 0 and abs(lag) > 3 * lag_se:
            scope.append(f"{label}: outcomes correlate across consecutive shots ({_sigma(lag / lag_se, '+')} sigma): "
                         "bursts or drift faster than the window")
        metrics[variant] = {"lam": cur.lam, "lam_se": cur.lam_se, "lam_dof": cur.dof, "fit": asdict(cur.fit),
                            "fit_p": cur.fit.p,
                            "y": cur.y, "y_se": cur.se, "zx": cur.zx, "between": cur.between,
                            "between_se": cur.between_se, "instances": cur.instances, "per_preparation": per,
                            "homogeneity_p": homog_p, "homogeneity_dropped": dropped, "lag_cov": lag,
                            "lag_cov_se": lag_se}

    tw = curves["twirled"]
    copies = curves.get("mediated-barrier")
    if copies is None:
        flags.append("no usable untwirled copies: drift between circuits is not checked")
    else:  # identical circuits: their means differ only by drift between circuits (and shot noise)
        pos = [k for k in ks if k >= 1]
        d = _fit_fixed(pos, copies.between, copies.between_se, copies.shot_se)
        dsig = _t_sig(d.slope, d.slope_se, _slope_dof(pos, copies.between_se, copies.shot_se, copies.instances))
        metrics["drift_between_copies"] = {"slope": d.slope, "slope_se": d.slope_se, "sigma": dsig}
        lines.append(f"Drift between circuits: the covariance of the copies' means changes by {d.slope:+.5f} +- "
                     f"{d.slope_se:.5f} per round ({_sigma(dsig, '+')} sigma; twirled lam's error {tw.lam_se:.5f})")
        if not math.isfinite(dsig):
            flags.append("drift between circuits could not be computed")
        elif abs(dsig) > 3 and abs(d.slope) > DRIFT_RELEVANT * tw.lam_se:
            flags.append(f"identical copies drift together between circuits ({_sigma(dsig, '+')} sigma, "
                         f"{d.slope:+.5f} per round, more than {DRIFT_RELEVANT} of twirled lam's error): such drift "
                         "enters the twirled mixture too")

    sig, lam_hi, _ = _reading(tw)
    metrics.update(lam_sigma=sig, lam_upper95=lam_hi)
    if not math.isfinite(sig):
        flags.append("twirled: no finite sigma (lam or its error is not a number, or the error is 0)")
    elif sig < -3:
        flags.append(f"twirled: lam is {_sigma(sig)} sigma below zero, which independent Pauli faults cannot do")
    if flags:
        lines += ["NO VERDICT: " + f for f in flags]
    elif sig >= 5:
        lines.append(f"EXCESS: joint part on a pair that never interacted, after twirling, lam = {tw.lam:.4f} "
                     f"({_sigma(sig)} sigma). Before any claim: rerun, other triples, another backend.")
    elif sig >= 3:
        lines.append(f"HINT ({_sigma(sig)} sigma), not a result: replicate before reading anything into it.")
    else:
        lines.append(f"Not detected ({_sigma(sig, '+')} sigma): lam(twirled) < {_up(lam_hi, 4)} per round "
                     "(95% one-sided).")

    if copies is not None:
        usig, _, text = _reading(copies)
        diff, diff_se = copies.lam - tw.lam, math.hypot(copies.lam_se, tw.lam_se)
        nu = satterthwaite(((copies.lam_se ** 2, copies.dof), (tw.lam_se ** 2, tw.dof)))
        metrics["untwirled_sigma"] = usig
        lines.append(f"Untwirled copies (secondary, no verdict): {text}.")
        lines += [f"    untwirled copies flagged (descriptive, blocks nothing): {f}" for f in notes]
        if math.isfinite(diff) and math.isfinite(diff_se) and not math.isnan(nu):
            half = t_quantile(0.025, nu) * diff_se
            lo, hi = _down(diff - half, 5), _up(diff + half, 5)  # decided on the printed, outward-rounded bounds
            outcome = "positive" if float(lo) > 0 else "negative" if float(hi) < 0 else "not resolved"
            metrics["untwirled_minus_twirled"] = {"diff": diff, "diff_se": diff_se, "dof": nu, "lower95": float(lo),
                                                  "upper95": float(hi), "outcome": outcome}
            lines.append(f"Untwirled minus twirled: {diff:+.5f}, 95% [{lo}, {hi}]: {outcome} "
                         "(coherent errors, and the twirl's own extra single-qubit gates and barriers)")
        else:
            lines.append("Untwirled minus twirled withheld: the difference or its error is not a number")
    else:
        lines.append(f"Untwirled reading and the difference withheld: {no_fit}")

    lines.append("Growth with k of the twirled witness (secondary; k=0 = the spam copies):")
    ys = sorted(tw.y)
    for name, params, powers in SHAPE_MODELS:
        if len(ys) <= len(powers):
            continue
        beta, err, chi2, dof = _wls_poly(ys, [tw.y[k] for k in ys], [tw.se[k] for k in ys], powers)
        p = chi2_sf(chi2, dof)
        shown = ", ".join(f"{n} = {v:+.5f} +- {e:.5f}" for n, v, e in zip(params, beta, err, strict=True))
        lines.append(f"  {name:21s}: {shown}; chi2 {chi2:.2f} / {dof}, p {p:.3f}")
        metrics.setdefault("shape", {})[name] = {"params": dict(zip(params, beta.tolist(), strict=True)),
                                                 "se": dict(zip(params, err.tolist(), strict=True)),
                                                 "chi2": chi2, "dof": dof, "p": p}
    metrics.update(flags=flags, copies_notes=notes, copies_no_fit=no_fit)
    return Result(lines, metrics)


BARRIER_REPLICATED_SIGMA = 5.0  # the B=|-> excess without the barrier must be this clear before the ratio is read
BARRIER_RATIO = 0.5  # "most of the excess": the barrier keeps less than this fraction of it


def _flip_rate(x: np.ndarray, window: int) -> tuple[float, float]:
    """Share of flipped outcomes and the variance of that share: binomial, or from the spread between windows of
    `window` shots when that is larger (drift inside a circuit). Drift between circuits is not in it."""
    flipped = (x < 0).astype(np.float64)
    n = len(flipped)
    p = float(flipped.mean())
    var = p * (1 - p) / n
    n_win = n // window
    if n_win >= 2:
        parts = np.array_split(flipped, n_win)
        spread = sum((len(w) / n) ** 2 * (float(w.mean()) - p) ** 2 for w in parts) * n_win / (n_win - 1)
        var = max(var, spread)
    return p, var


def _barrier_check(settings: Sequence[Setting], bits: Sequence[np.ndarray], variants: dict[str, Variant],
                   spam: list, window: int, lines: list[str], metrics: dict) -> None:
    """Does the barrier remove the extra X_B flips of B=|-> (B waiting in |1> while M is measured)?

    Per A preparation with both B=|+> and B=|->, at the smallest k both witnesses have: the X_B flips one witness
    adds over the no-gate circuit, e(B) = flips(k) - flips(no gate); the asymmetry a = e(|->) - e(|+>) without and
    with the barrier; and r = a(with) / a(without), whose 95% interval decides. The shared no-gate circuits enter
    the covariance of the two asymmetries; the decision uses the printed (outward-rounded) bounds.
    """
    pairs = list(zip(settings, bits, strict=True))
    k = min({s.rounds for s, _ in pairs if s.variant == "mediated"}
            & {s.rounds for s, _ in pairs if s.variant == "mediated-barrier"}, default=None)
    zero = {(s.sa, s.sb): _flip_rate(_zx(s, arr, "B")[1], window) for s, arr in spam}
    both_signs = sorted({sa for sa, sb in zero if (sa, 1 - sb) in zero})
    if k is None or not both_signs:
        why = "no round count both witnesses have" if k is None else "no A preparation with both B=|+> and B=|->"
        lines.append(f"Barrier check -> not applicable: {why}")
        metrics["barrier_check"] = {"outcome": "not applicable", "why": why}
        return
    cell = {(s.variant, s.sa, s.sb): _flip_rate(_zx(s, arr, "B")[1], window) for s, arr in pairs
            if s.variant in ("mediated", "mediated-barrier") and s.rounds == k}
    witnesses = ("mediated", "mediated-barrier")
    out = {}
    for sa in both_signs:
        key = f"A=|{sa}>"
        e = {(v, sb): (cell[v, sa, sb][0] - zero[sa, sb][0], cell[v, sa, sb][1] + zero[sa, sb][1])
             for v in witnesses for sb in (0, 1)}
        var_zero = zero[sa, 0][1] + zero[sa, 1][1]  # the no-gate terms both asymmetries share
        asym = {v: (e[v, 1][0] - e[v, 0][0], cell[v, sa, 1][1] + cell[v, sa, 0][1] + var_zero) for v in witnesses}
        (a_nb, v_nb), (a_b, v_b) = asym["mediated"], asym["mediated-barrier"]
        sig_nb = a_nb / math.sqrt(v_nb) if v_nb > 0 else 0.0
        lines.append(f"Barrier check, {key}, k={k}: X_B flips one witness adds over the no-gate circuit, "
                     f"B=|->: {e['mediated', 1][0]:.2%} without the barrier, {e['mediated-barrier', 1][0]:.2%} with; "
                     f"B=|+>: {e['mediated', 0][0]:.2%}, {e['mediated-barrier', 0][0]:.2%}")
        row = {"k": k, "extra_flips": {f"{v} {'+-'[sb]}": (val, math.sqrt(var)) for (v, sb), (val, var) in e.items()},
               "asymmetry": {v: (a, math.sqrt(var)) for v, (a, var) in asym.items()}, "asymmetry_sigma": sig_nb}
        text = (f"  asymmetry B=|-> minus B=|+>: {a_nb:+.2%} +- {Z95 * math.sqrt(v_nb):.2%} without, "
                f"{a_b:+.2%} +- {Z95 * math.sqrt(v_b):.2%} with (95%)")
        if sig_nb < BARRIER_REPLICATED_SIGMA:
            outcome = "not applicable"
            lines.append(text)
            lines.append(f"  -> not applicable: no clear B=|-> excess without the barrier "
                         f"({_sigma(sig_nb, '+')} sigma < {BARRIER_REPLICATED_SIGMA:.0f}), the ratio is not read")
        else:
            r = a_b / a_nb
            r_se = math.sqrt(max(v_b - 2 * r * var_zero + r * r * v_nb, 0.0)) / a_nb
            lo, hi = _down(r - Z95 * r_se, 3), _up(r + Z95 * r_se, 3)
            row.update(ratio=r, ratio_se=r_se, ratio_lower95=float(lo), ratio_upper95=float(hi))
            lines.append(f"{text}; ratio with/without {r:.3f}, 95% [{lo}, {hi}]")
            if float(hi) < BARRIER_RATIO:
                outcome = "removed"
                lines.append(f"  -> removed: the barrier removes most of the B=|-> excess (ratio < {BARRIER_RATIO}, "
                             "95%), consistent with B waiting in |1> while M is measured")
            elif float(lo) > BARRIER_RATIO:
                outcome = "kept"
                lines.append(f"  -> kept: the barrier removes less than half of the B=|-> excess (ratio > "
                             f"{BARRIER_RATIO}, 95%), so B waiting in |1> while M is measured is not its main cause")
            else:
                outcome = "inconclusive"
                lines.append(f"  -> inconclusive: the 95% interval of the ratio contains {BARRIER_RATIO}")
        row["outcome"] = outcome
        lam = {}
        for v in witnesses:
            pp = variants[v].per_prep if v in variants else {}
            minus, plus = pp.get(f"{sa}-"), pp.get(f"{sa}+")
            if minus and plus:
                lam[v] = (minus[0] - plus[0], math.hypot(minus[1], plus[1]))
        row["lam_asymmetry"] = lam
        if len(lam) == 2:
            (d_nb, s_nb), (d_b, s_b) = lam["mediated"], lam["mediated-barrier"]
            lines.append(f"  lam(B=|->) - lam(B=|+>): {d_nb:+.4f} +- {Z95 * s_nb:.4f} without the barrier, "
                         f"{d_b:+.4f} +- {Z95 * s_b:.4f} with (95%); difference {d_nb - d_b:+.4f} "
                         f"+- {Z95 * math.hypot(s_nb, s_b):.4f}")
        else:
            lines.append("  lam(B=|->) - lam(B=|+>): not available, a witness has no per-preparation fit")
        out[key] = row
    metrics["barrier_check"] = out


def _mid_only_check(variants: dict[str, Variant], primary: str, flags: list[str], mid_flags: list[str],
                    lines: list[str], metrics: dict) -> None:
    """Do A and B correlate without any gate, and do the gates add to it?

    mid-only measures M every round as the verdict's witness does, with no CX (see the module docstring). Its
    reading uses the verdict's thresholds and flags. The gate check is lam(verdict's witness) - lam(mid-only) with
    its 95% interval (independent circuits), decided on the printed, outward-rounded bounds; five decimals, so the
    rounding moves the decision threshold by at most 1e-5.
    """
    mo, med = variants.get("mid-only"), variants.get(primary)
    head = "Measurement only (M measured every round, no CX)"
    row: dict = {}
    if mo is None:
        outcome = "not applicable"
        lines.append(f"{head} -> not applicable: " + "; ".join(mid_flags))
    else:
        sig = mo.lam / mo.lam_se if mo.lam_se > 0 else 0.0
        hi = max(mo.lam, 0.0) + Z95_ONE * mo.lam_se
        row.update(lam_sigma=sig, lam_upper95=hi)
        if sig < -3:
            mid_flags.append(f"mid-only: lam is {_sigma(sig)} sigma below zero, which independent faults cannot do")
        if mid_flags:
            outcome = "no reading"
            lines += [f"{head}, NO READING: {f}" for f in mid_flags]
        elif sig >= 5:
            outcome = "excess"
            lines.append(f"{head}: EXCESS ({_sigma(sig)} sigma), lam = {mo.lam:.4f}: "
                         "A and B correlate with no gate at all")
        elif sig >= 3:
            outcome = "hint"
            lines.append(f"{head}: HINT ({_sigma(sig)} sigma), not a result")
        else:
            outcome = "not detected"
            lines.append(f"{head}: not detected ({_sigma(sig, '+')} sigma), lam(mid-only) < {_up(hi, 4)} "
                         "per round (95% one-sided)")
    row.update(outcome=outcome, flags=list(mid_flags))
    metrics["mid_only_check"] = row

    gate: dict = {}
    if med is None or mo is None:
        gate.update(outcome="not applicable", why=f"no fit of {primary if med is None else 'mid-only'}")
    elif flags or mid_flags:
        gate.update(outcome="not applicable", why=f"{'the verdict' if flags else 'mid-only'} is flagged")
    if gate:
        lines.append(f"Gate check -> not applicable: {gate['why']}")
    else:
        d, se = med.lam - mo.lam, math.hypot(med.lam_se, mo.lam_se)
        lo, hi = _down(d - Z95 * se, 5), _up(d + Z95 * se, 5)
        gate.update(diff=d, diff_se=se, lower95=float(lo), upper95=float(hi))
        lines.append(f"Gate check: lam({primary}) - lam(mid-only) = {d:+.5f}, 95% [{lo}, {hi}]")
        if float(lo) > 0:
            gate["outcome"] = "gate adds"
            lines.append("  -> gate adds: with the gates A and B correlate more than with M's measurement alone (95%); "
                         "the gates or the time they take")
        elif float(hi) < 0:
            gate["outcome"] = "measurement alone more"
            lines.append("  -> measurement alone more: without the gates A and B correlate more (95%); "
                         "not expected, check the circuits first")
        else:
            gate["outcome"] = "not resolved"
            lines.append("  -> not resolved: the 95% interval contains 0")
    metrics["gate_check"] = gate


def _prep_key(sa: int, sb: int) -> str:
    return f"{'01'[sa]}{'+-'[sb]}"


def parse_preps(text: str) -> tuple[tuple[int, int], ...]:
    """'0+,0-' -> ((0, 0), (0, 1))."""
    out = []
    for key in (t.strip() for t in text.split(",") if t.strip()):
        if len(key) != 2 or key[0] not in "01" or key[1] not in "+-":
            raise ValueError(f"preparation {key!r}: use 0+, 0-, 1+ or 1- (A's Z eigenstate, the target's X sign)")
        out.append((int(key[0]), int(key[1] == "-")))
    if len(set(out)) < 2:
        raise ValueError("need at least two distinct preparations")
    return tuple(sorted(set(out)))


RAYLEIGH_975 = math.sqrt(-2 * math.log(0.025))  # isotropic 2-D Gaussian: P(|noise| > t sigma) = 2.5%


def bell_fidelity_any_phase(e: dict[str, tuple[float, float]]) -> tuple[float, float, float]:
    """Fidelity with the closest (|00> + e^{i theta}|11>)/sqrt2: estimate, 95% lower bound, theta in degrees.

    F(theta) = (1 + <ZZ>)/4 + ((<XX> - <YY>) cos theta + (<XY> + <YX>) sin theta)/4; its maximum over theta is
    (1 + <ZZ>)/4 + r/4 with r = |(<XX> - <YY>, <XY> + <YX>)|. Every such state is maximally entangled, so F > 1/2
    proves entanglement whatever the phase. theta comes from the same data, so the bound avoids the delta method:
    r >= r_hat - 2.72 sigma (sigma = the larger component error; a 2-D Gaussian tail, valid also for r near 0)
    and <ZZ> >= <ZZ>_hat - 1.96 se (normal approximation: it under-covers slightly when |<ZZ>| is within ~0.01
    of 1), each 97.5%, jointly >= 95%. All five bases must see the same state: drift between circuits is assumed away.
    """
    zz, zz_se = e["ZZ"]
    u, u_var = e["XX"][0] - e["YY"][0], e["XX"][1] ** 2 + e["YY"][1] ** 2
    v, v_var = e["XY"][0] + e["YX"][0], e["XY"][1] ** 2 + e["YX"][1] ** 2
    r = math.hypot(u, v)
    r_lo = max(r - RAYLEIGH_975 * math.sqrt(max(u_var, v_var)), 0.0)
    return (1 + zz) / 4 + r / 4, (1 + zz - Z95 * zz_se) / 4 + r_lo / 4, math.degrees(math.atan2(v, u))


def _phase_bell_check(name: str, settings: Sequence[Setting], bits: Sequence[np.ndarray], lines: list[str],
                      metrics: dict) -> bool | None:
    e = {}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant == name:
            par = _bell_parity(s, arr)
            e[s.basis] = (float(par.mean()), math.sqrt(max(1 - par.mean() ** 2, 1e-12) / len(par)))
    if not set(BELL_PHASE_BASES) <= set(e):
        return None
    f, f_lo, theta = bell_fidelity_any_phase(e)
    ok = f_lo > 0.5
    pair = "A,B" if name.endswith("mediated") else "A,M"
    corr = " ".join(f"<{bs}>={e[bs][0]:+.3f}" for bs in BELL_PHASE_BASES)
    lines.append(f"Entanglement check, {name[6:]:8s} ({pair}): {corr}  ->  fidelity with the closest "
                 f"(|00>+e^(i {round(theta):+d} deg)|11>)/sqrt2 = {f:.3f}, >= {_down(f_lo, 3)} (95%)  "
                 f"{'entangled' if ok else 'NOT shown to be entangled'}")
    metrics[name] = {**{bs: e[bs] for bs in BELL_PHASE_BASES}, "fidelity": f, "fidelity_lower95": f_lo,
                     "phase_deg": theta, "entangled": ok}
    return ok


def _up(x: float, digits: int) -> str:
    """Upper bounds are rounded up, so a printed bound is never tighter than the computed one."""
    q = 10 ** digits
    return f"{math.ceil(x * q - 1e-9) / q:.{digits}f}"


def _sigma(x: float, sign: str = "") -> str:
    """Distances in sigma are cut toward zero (exactly, via Decimal), so a printed value never reaches a verdict
    or flag threshold the computed one did not reach: 4.954 prints as 4.9 next to HINT, not 5.0. No "-0.0"."""
    if not math.isfinite(x):
        return format(x, f"{sign}.1f")
    return format(Decimal(x).quantize(Decimal("0.1"), rounding=ROUND_DOWN), f"{sign}z.1f")


def _down(x: float, digits: int) -> str:
    """Lower bounds are rounded down, so a printed bound is never tighter than the computed one."""
    q = 10 ** digits
    return f"{math.floor(x * q + 1e-9) / q:.{digits}f}"


def setting_from_name(name: str) -> Setting:
    """Inverse of Setting.name, for re-analysing saved runs."""
    parts = name.split("-")
    if parts[:2] == ["fdnc", "bell"] and len(parts) == 4:
        return Setting(f"bell-{parts[2]}", 1, basis=parts[3])
    import re

    m = re.fullmatch(r"fdnc-bellp-(direct|mediated)-(ZZ|XX|YY|XY|YX)", name)
    if m:
        return Setting(f"bellp-{m[1]}", 1, basis=m[2])
    m = re.fullmatch(r"fdnc-(spam|mediated-barrier|mediated|direct|mid-only|twirled)-k(\d+)-([01])([+-])(?:-t(\d+))?",
                     name)
    if not m or (m[1] == "twirled" and m[5] is None):  # a twirled circuit is always one of its instances
        raise ValueError(f"not an fdnc circuit name: {name!r}")
    return Setting(m[1], int(m[2]), int(m[3]), int(m[4] == "-"), instance=int(m[5]) if m[5] else -1)


def load_run(path) -> tuple[list[Setting], list[np.ndarray], tuple[int, int, int], dict]:
    import json
    from pathlib import Path

    d = json.loads(Path(path).read_text())
    if "shots" not in d or "meta" not in d:
        raise ValueError(f"{path}: no per-shot data / meta (not an fdnc run)")
    settings = [setting_from_name(n) for n in d["meta"]["settings"]]
    if len(settings) != len(d["shots"]):
        raise ValueError(f"{path}: {len(settings)} circuits in meta but {len(d['shots'])} shot records")
    bad = [f"{s.name}: {x['error']}" for s, x in zip(settings, d["shots"], strict=True) if "error" in x]
    if bad:
        raise ValueError(f"{path}: per-shot data missing or unreadable for " + "; ".join(bad))
    return settings, [unpack(x) for x in d["shots"]], tuple(d["meta"]["triple"]), d


def select_rounds(settings: Sequence[Setting], bits: Sequence[np.ndarray], rounds: Iterable[int]):
    """Keep the witness settings with the given k (plus spam and bell); for runs where long k decayed."""
    keep = set(rounds)
    pairs = [(s, b) for s, b in zip(settings, bits, strict=True) if s.variant not in WITNESSES or s.rounds in keep]
    return [s for s, _ in pairs], [b for _, b in pairs]


SHAPE_MODELS = (("c + lam*k", ("c", "lam"), (0, 1)), ("c + beta*k^2", ("c", "beta"), (0, 2)),
                ("c + lam*k + beta*k^2", ("c", "lam", "beta"), (0, 1, 2)))


def _wls_poly(ks: Sequence[int], ys: Sequence[float], ses: Sequence[float], powers: Sequence[int]):
    k = np.asarray(ks, float)
    x = np.column_stack([k ** p for p in powers])
    w = 1.0 / np.square(np.maximum(np.asarray(ses, float), 1e-9))
    cov = np.linalg.inv(x.T @ (x * w[:, None]))
    beta = cov @ x.T @ (w * np.asarray(ys, float))
    r = np.asarray(ys, float) - x @ beta
    return beta, np.sqrt(np.diag(cov)), float((w * r * r).sum()), len(k) - len(powers)


def growth_shape(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, window: int = 4096,
                 preps: Iterable[Sequence[int]] | None = None) -> Result:
    """Exploratory, not part of any verdict: how y_k = -log(1 - cov/<zx>) grows with k.

    k = 0 is the spam circuits (A and B prepared and read out, no round): the offset is still fitted, but this
    point pins it. Under independent stochastic Pauli noise y_k = 0 for these witnesses (one_sided_faults,
    location_term). A joint event in every round adds a straight line through 0. Error rates of A's and B's side
    that change together add no linear term: ~ k^2 when the changes are small and frequent, while rare strong
    bursts saturate and can look straight. Changes that outlast a shot also enter the covariance of z with the
    next shot's x, whose slope is printed next to y's.
    """
    if variant not in ("mediated", "mediated-barrier", "mid-only"):
        raise ValueError(f"{variant}: the growth check is for the witnesses whose target is B")
    if any(s.instance >= 0 for s in settings):
        raise ValueError("a twirl run: its analysis prints the growth with k of the mixture itself")
    keep = {(s.sa, s.sb) for s in settings if s.variant == variant}  # k=0 with the variant's own preparations
    if preps is not None:
        keep &= {(int(sa), int(sb)) for sa, sb in preps}
    by_k: dict[int, list] = {}
    for s, arr in zip(settings, bits, strict=True):
        if (s.sa, s.sb) not in keep:
            continue
        if s.variant == "spam":
            by_k.setdefault(0, []).append(_zx(s, arr, "B"))
        elif s.variant == variant:
            by_k.setdefault(s.rounds, []).append(_zx(s, arr, "B"))
    if 0 not in by_k or len(by_k) < 3:
        raise ValueError(f"{variant}: need the spam circuits and at least two k >= 1")
    lines = [f"Growth with k ({variant}; exploratory, not part of the verdict; k=0 = the spam circuits):"]
    ks, ys, ses, lag_k, lag, lag_se = [], [], [], [], [], []
    for k in sorted(by_k):
        g = _stats(by_k[k], window)
        if _decayed(g):
            lines.append(f"  k={k}: <z x> = {g.zx:.3f}, the signal decayed; left out")
            continue
        lam = min(g.lam, 0.999)
        ks.append(k)
        ys.append(-math.log1p(-lam))
        ses.append(g.lam_se / (1 - lam))
        lines.append(f"  k={k}: y = {ys[-1]:+.5f} +- {ses[-1]:.5f}")
        if k >= 1 and g.lag_se > 0:
            lag_k.append(k)
            lag.append(g.lag / g.zx)
            lag_se.append(g.lag_se / g.zx)
    metrics: dict = {"variant": variant, "window": window, "k": ks, "y": ys, "se": ses, "fits": {}}
    for name, params, powers in SHAPE_MODELS:
        if len(ks) <= len(powers):
            continue
        beta, err, chi2, dof = _wls_poly(ks, ys, ses, powers)
        p = chi2_sf(chi2, dof)
        metrics["fits"][name] = {"params": dict(zip(params, beta.tolist(), strict=True)),
                                 "se": dict(zip(params, err.tolist(), strict=True)), "chi2": chi2, "dof": dof, "p": p}
        shown = ", ".join(f"{n} = {v:+.5f} +- {e:.5f}" for n, v, e in zip(params, beta, err, strict=True))
        lines.append(f"  {name:21s}: {shown}; chi2 {chi2:.2f} / {dof}, p {p:.3f}")
    if not metrics["fits"]:
        lines.append(f"  only k = {ks} left: too few points for a fit")
    pos = [i for i, k in enumerate(ks) if k >= 1]
    if len(pos) >= 2 and len(lag_k) >= 2:
        fy = _wls([ks[i] for i in pos], [ys[i] for i in pos], [ses[i] for i in pos])
        fl = _wls(lag_k, lag, lag_se)
        metrics["slope_y"], metrics["slope_y_se"] = fy.slope, fy.slope_se
        metrics["slope_next_shot"], metrics["slope_next_shot_se"] = fl.slope, fl.slope_se
        lines.append(f"  next shot: slope of cov(z, next shot's x)/<zx> = {fl.slope:+.5f} +- {fl.slope_se:.5f}, "
                     f"of y = {fy.slope:+.5f} +- {fy.slope_se:.5f} (k >= 1); drift that outlasts a shot enters both")
    return Result(lines, metrics)


def analyze_strings(settings: Sequence[Setting], strings: Sequence[Sequence[str]], triple: Sequence[int],
                    window: int = 4096) -> Result:
    return analyze(settings, [bits_from_strings(st, s.n_clbits) for s, st in zip(settings, strings, strict=True)],
                   triple, window)
