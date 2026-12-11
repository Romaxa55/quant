"""The circuits: variants, settings, the plan of a run, the mediated CNOT rounds and the twirl."""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

VARIANTS = ("mediated", "direct")  # witness variants of a default run
WITNESSES = (*VARIANTS, "mediated-barrier", "mid-only", "twirled")  # every witness variant
SIGNS = tuple(itertools.product((0, 1), repeat=2))
BELL_PHASE_BASES = ("ZZ", "XX", "YY", "XY", "YX")
MEASURE = {"Z": "mz", "X": "mx", "Y": "my"}


# Op kinds: ("x", q) ("h", q) ("cx", c, t) ("mid", q, bit) mid-circuit X measurement (H, then Z measure)
#           ("wait", cycles, *qubits) the qubits idle that many cycles of 20 ns (run 8: A, M and B all wait, as in
#           the calibration of wait(40) against a measurement, docs/whisper/step-5-pause.md)
#           ("mz", q, bit) ("mx", q, bit) ("my", q, bit) final Z / X / Y measurement ("barrier", *qs)
#           ("joint", a, b) conjectured joint depolarizing part: simulation only, no-op on hardware
#           ("pauli", q, "X" | "Y" | "Z") a twirl Pauli
Op = tuple


WINDOWS_A = ("IXYZ", "IZ")  # A's Paulis in M's measurement window: the full twirl, or only I and Z

# Run 8 (docs/kalai/run-8.md): untwirled copies, A=|0>, with or without the CX, with M measured or waiting instead.
# fx-gate-mid is mediated-barrier. Where M is not measured its state follows a pattern fixed per copy (m_pattern); where
# there is no CX, B gets X as CX(M,B) would give it, by another pattern (e_pattern), so B's echo is distributed alike in
# all four and goes with M's state only where CX(M,B) ties them.
FACTORIAL = ("fx-gate-mid", "fx-mid", "fx-gate", "fx-idle")
MEAS_CYCLES = 40  # 800 ns: as long as a mid-circuit measurement on Tuna-9 (docs/tuna9-notes.md, step 5 of whisper)
GATE_FILL = 10  # 200 ns: what the families without CX wait in their place (CX(A,M) and CX(M,B); an estimate)


@dataclass(frozen=True)
class Setting:
    variant: str  # WITNESSES | FACTORIAL | "spam" | "probe" | "bell-mediated" | "bell-direct" | "bellp-*"
    rounds: int
    sa: int = 0  # witness: A prepared in |sa>, Z_A eigenvalue (-1)^sa
    sb: int = 0  # witness: target prepared in |+> or |->, X eigenvalue (-1)^sb
    basis: str = ""  # bell-*: "ZZ" or "XX"; bellp-*: one of BELL_PHASE_BASES (A's basis, then the target's)
    instance: int = -1  # >= 0: one of several instances of the same setting (twirled; copies in a twirl run)
    window_a: str = "IXYZ"  # twirled: the Paulis A may get in M's measurement window ("IZ": A waits there in |sa>)
    # probe: the twirled instance "-iz" of the same k, preparation and number with A's window Pauli I -> X, Z -> Y, all
    # other Paulis the same; A waits for each of M's measurements in |1 - sa>. Measures how B's error depends on A

    def __post_init__(self):
        if self.window_a not in WINDOWS_A or (self.window_a != "IXYZ" and self.variant != "twirled"):
            raise ValueError(f"window_a {self.window_a!r}: one of {WINDOWS_A}, and other than IXYZ only when twirled")

    @property
    def name(self) -> str:
        if self.variant.startswith("bell"):
            return f"fdnc-{self.variant}-{self.basis}"
        tail = f"-t{self.instance}" if self.instance >= 0 else ""
        if self.variant == "twirled" and self.window_a == "IZ":
            tail += "-iz"
        return f"fdnc-{self.variant}-k{self.rounds}-{'01'[self.sa]}{'+-'[self.sb]}{tail}"

    @property
    def twirl_seed(self) -> str:
        """Seed of the twirl Paulis: the circuit's name; a probe takes its twirled "-iz" sibling's."""
        if self.variant == "probe":
            return "fdnc-twirl:" + Setting("twirled", self.rounds, self.sa, self.sb, instance=self.instance,
                                           window_a="IZ").name
        return f"fdnc-twirl:{self.name}"

    @property
    def mediated(self) -> bool:
        return "mediated" in self.variant.split("-") or self.variant in ("twirled", "probe")

    @property
    def barrier_before_mid(self) -> bool:
        """A barrier between CX(M,B) and M's measurement keeps the target's last gate before M is read."""
        return self.variant in ("bellp-mediated", "mediated-barrier", "twirled", "probe")

    @property
    def factorial(self) -> bool:
        """One of run 8's families (FACTORIAL): the target is B whether or not M is measured."""
        return self.variant in FACTORIAL

    @property
    def gates(self) -> bool:
        """Run 8: the round has CX(A,M) and CX(M,B)."""
        return self.variant in ("fx-gate-mid", "fx-gate")

    @property
    def mid_measured(self) -> bool:
        """M is measured every round and the target is B: the mediated witnesses, mid-only, fx-gate-mid, fx-mid."""
        return self.mediated or self.variant in ("mid-only", "fx-gate-mid", "fx-mid")

    def _fx_pattern(self, tag: str) -> tuple[int, ...]:
        """0 in round 1, then the k - 1 bits of one of the 2^(k-1) patterns: copy t takes number t (cyclically) of
        them, in an order shuffled per tag, k and preparation. With copies a multiple of 2^(k-1) the copies run through
        every pattern equally often, so the covariance between copies is that of independent fair bits per round, the
        same as with M measured, not of a sample of them (plan_factorial checks the multiple)."""
        free = self.rounds - 1
        order = list(range(2 ** free))
        random.Random(f"{tag}:k{self.rounds}-{self.sa}{self.sb}").shuffle(order)
        v = order[self.instance % len(order)]
        return (0, *((v >> j) & 1 for j in range(free)))

    @property
    def m_pattern(self) -> tuple[int, ...]:
        """Run 8, fx-gate and fx-idle (M not measured): M's state in each round as it would be if M were measured, |0>
        in round 1 (M starts there), then |0> or |1>, each pattern equally often over the copies (_fx_pattern). Fixed
        per k, preparation and copy number; copy t of the two families gets the same. X at the start of a round puts M there. In fx-gate-mid and fx-mid M's state is the
        outcome of its last measurement, different in every shot."""
        if self.variant not in ("fx-gate", "fx-idle"):
            return ()
        return self._fx_pattern("fdnc-fx")

    @property
    def e_pattern(self) -> tuple[int, ...]:
        """Run 8, fx-mid and fx-idle (no CX): the rounds where B gets an X, distributed as the X that CX(M,B) gives B
        when M is in |1> (B's echo: B waits in an X eigenstate, so the X turns the sign of the phase it gathers and
        nothing else). Never in round 1, then each pattern equally often over the copies. Shuffled apart from m_pattern: B's echo goes with M's state
        exactly where CX(M,B) ties them, in fx-gate-mid and fx-gate, so that tie belongs to the gates part."""
        if self.variant not in ("fx-mid", "fx-idle"):
            return ()
        return self._fx_pattern("fdnc-fx-echo")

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
               seed: int | None = 2026, window_a: str = "IXYZ", probe: int = 0,
               probe_rounds: Iterable[int] = ()) -> list[Setting]:
    """A twirl run: the twirled witness (`twirl` random instances per k and preparation), identical untwirled copies
    of mediated-barrier and of spam (`copies` each) and the phase-robust Bell circuits, shuffled together so that
    drift between circuits hits every family alike.

    window_a="IZ": in M's measurement window A gets only I or Z, so A waits for that measurement in the state it was
    prepared in, as in the untwirled copies; the window is then twirled on A by Z only (docs/kalai/run-7b-iz.md).

    probe > 0 (needs window_a="IZ"): for each k in probe_rounds and each preparation, probes of the twirled instances
    0 .. probe-1: the same circuit with A's window Pauli I -> X, Z -> Y, so A waits for each of M's measurements in
    |1 - sa>. A probe and its instance differ only there: the pair measures how B's error in M's window depends on A's
    state (docs/kalai/run-7c.md). Without probes the plan is the same list, in the same order, as before."""
    if window_a not in WINDOWS_A:
        raise ValueError(f"A's window Paulis are one of {WINDOWS_A}, got {window_a!r}")
    probe_rounds = sorted(set(probe_rounds))
    if probe:
        if window_a != "IZ":
            raise ValueError("probes pair with twirled instances whose window gives A only I or Z: window_a='IZ'")
        if not probe_rounds or not set(probe_rounds) <= set(rounds):
            raise ValueError(f"probe rounds {probe_rounds} must be among the twirled rounds {sorted(set(rounds))}")
        if any(sa for sa, _ in preps):
            raise ValueError("probes need A=|0> preparations (e.g. 0+,0-): with A=|1> a probe and its instance swap")
        if not 2 <= probe <= twirl:
            raise ValueError(f"probes per k and preparation: from 2 to the number of twirled instances ({twirl})")
    elif probe_rounds:
        raise ValueError("probe rounds without probes")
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
    out += [Setting("twirled", k, sa, sb, instance=t, window_a=window_a) for k in rounds for sa, sb in preps
            for t in range(twirl)]
    out += [Setting("mediated-barrier", k, sa, sb, instance=t) for k in rounds for sa, sb in preps
            for t in range(copies)]
    out += [Setting("bellp-mediated", 1, basis=b) for b in BELL_PHASE_BASES]
    if probe:
        out += [Setting("probe", k, sa, sb, instance=t) for k in probe_rounds for sa, sb in preps for t in range(probe)]
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


def plan_factorial(rounds: Iterable[int], copies: int, preps: Iterable[Sequence[int]] = ((0, 0), (0, 1)),
                   seed: int | None = 2026) -> list[Setting]:
    """Run 8 (docs/kalai/run-8.md): `copies` copies of each FACTORIAL family per k and preparation, as many copies of
    spam, and the phase-robust Bell circuits of the mediated pair, shuffled together so that drift between circuits
    hits every family alike. A=|0> only: then CX(A,M) does nothing logical and the families differ only in what
    the round does physically (the CX, M's measurement)."""
    rounds = sorted(set(rounds))
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))
    if len(preps) < 2 or any(p not in SIGNS for p in preps) or any(sa for sa, _ in preps):
        raise ValueError(f"need the two A=|0> preparations 0+,0- (or a subset of at least two), got {preps}")
    if len(rounds) < 2 or min(rounds) < 1:
        raise ValueError("need at least two round counts >= 1, e.g. 1,2")
    if copies < COPIES_MIN:
        raise ValueError(f"need at least {COPIES_MIN} copies per cell: the error comes from their spread")
    if any(copies % 2 ** (k - 1) for k in rounds):
        raise ValueError(f"copies ({copies}) must be a multiple of 2^(k-1) for every k in {rounds}: the copies run "
                         "through every pattern of M's state and B's echo equally often (Setting.m_pattern)")
    out = [Setting("spam", 0, sa, sb, instance=t) for t in range(copies) for sa, sb in preps]
    out += [Setting(v, k, sa, sb, instance=t) for v in FACTORIAL for k in rounds for sa, sb in preps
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

    tgt = b if s.mid_measured or s.factorial else m
    if s.variant.startswith("bell"):
        o.append(("h", a))
    else:
        if s.sa:
            o.append(("x", a))
        if s.sb:
            o.append(("x", tgt))
        o.append(("h", tgt))
    o.append(("barrier", a, m, b))
    rng = random.Random(s.twirl_seed) if s.variant in ("twirled", "probe") else None
    window_a = "XY" if s.variant == "probe" else s.window_a  # same draws as "IZ": I -> X, Z -> Y
    mp, ep = s.m_pattern, s.e_pattern
    for i in range(s.rounds):
        if s.factorial:
            if mp and mp[i] != (mp[i - 1] if i else 0):
                # fx-gate, fx-idle: M into m_pattern's state for this round, a pulse of its own in both (the barrier
                # keeps the transpiler from merging it into the CX): M's X pulses go with "M not measured"
                o += [("x", m), ("barrier", a, m, b)]
            if ep and ep[i]:
                o.append(("x", b))  # fx-mid, fx-idle: B's echo by e_pattern, apart from M's state
            o += [("cx", a, m), ("cx", m, b)] if s.gates else [("wait", GATE_FILL, a, m, b)]
            o.append(("barrier", a, m, b))
            o += [("mid", m, i)] if s.mid_measured else [("wait", MEAS_CYCLES, a, m, b)]
            o.append(("joint", a, b))
        elif s.variant == "mid-only":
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
            pa, pb = rng.choice(window_a), rng.choice("IXYZ")  # M's measurement window: A and B idle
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
        elif kind == "wait":
            for q in args[1:]:
                qc.delay(args[0], q, unit="dt")  # cQASM wait(n): n cycles of 20 ns on Tuna-9
        elif kind != "joint":
            raise ValueError(f"unknown op {op}")
    return qc


def transpile_options(triple: Sequence[int]) -> dict:
    """Pin A, M, B to the requested physical qubits; fail instead of routing through other qubits."""
    return {"optimization_level": 1, "initial_layout": list(range(max(triple) + 1)), "routing_method": "none"}
