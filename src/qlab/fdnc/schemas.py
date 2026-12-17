"""The circuits: variants, settings, the plan of a run, the mediated CNOT rounds and the twirl."""

from __future__ import annotations

import itertools
import random
import re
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
#           ("midz", q, bit) mid-circuit Z measurement, no H (run 9: the qubit stays in the state it is read in)
#           ("joint", a, b) conjectured joint depolarizing part: simulation only, no-op on hardware
#           ("pauli", q, "X" | "Y" | "Z") a twirl Pauli
Op = tuple


WINDOWS_A = ("IXYZ", "IZ")  # A's Paulis in M's measurement window: the full twirl, or only I and Z

# Run 8 (docs/kalai/run-8.md): untwirled copies, A=|0>, with or without the CX, with M measured or waiting instead.
# fx-gate-mid is mediated-barrier. Where M is not measured its state follows a pattern fixed per copy (m_pattern); where
# there is no CX, B gets a fixed echo, X in rounds 2, 4, 6, ... (e_pattern), so B's echo goes with M's state only where
# CX(M,B) ties them.
FACTORIAL = ("fx-gate-mid", "fx-mid", "fx-gate", "fx-idle")
MEAS_CYCLES = 40  # 800 ns: as long as a mid-circuit measurement on Tuna-9 (docs/tuna9-notes.md, step 5 of whisper)
GATE_FILL = 10  # 200 ns: what the families without CX wait in their place (CX(A,M) and CX(M,B); an estimate)

# Run 9 (docs/kalai/run-9.md): run 8's rounds without the CX, even k only (B's fixed echo then leaves B no unrefocused
# window: a phase B gathers in each window, the same in every window, cancels), and the window between barriers varied. rx-idle is fx-idle and rx-hm is fx-mid, op for op; rx-zm reads M in Z, without
# the H, with M's state by the copy's pattern; rx-zq<Q> reads another qubit Q in Z (Q stays in |0>) while A, M and B
# wait, M's state by the pattern.
READOUT_BASE = ("rx-idle", "rx-hm", "rx-zm")
READOUT_Q = "rx-zq"  # + the number of the qubit read
# Run 10 (docs/kalai/run-10.md): run 9's rounds with M in one state in every round, read in Z (rs-z<s>) or waiting
# (rs-w<s>), s = 0 or 1. rs-w<s> is rx-idle and rs-z<s> is rx-zm, op for op, with the pattern s in every round (an X on M
# before round 1 where s = 1): does reading M add the same joint part with M in |0> as in |1>?
MSTATE = ("rs-w0", "rs-w1", "rs-z0", "rs-z1")
# Run 11 (docs/kalai/run-11.md): run 10's circuits, op for op, under other names; the verdict is read on the shots whose
# record of M equals M's state at every reading (rc-z0, rc-z1; rc-w0 and rc-w1 have no record and keep every shot).
MSTATE_CLEAN = ("rc-w0", "rc-w1", "rc-z0", "rc-z1")
# Run 12 (docs/kalai/run-12.md): the same circuits again, under other names; the verdict on the clean shots as in run
# 11, but a circuit of rd-z0 or rd-z1 with few clean shots is dropped (with its copy in the other preparation)
# instead of blocking its family.
MSTATE_DROP = ("rd-w0", "rd-w1", "rd-z0", "rd-z1")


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
        if self.variant.startswith("rx-") and not (self.variant in READOUT_BASE
                                                   or re.fullmatch(rf"{READOUT_Q}\d+", self.variant)):
            raise ValueError(f"{self.variant!r}: run 9's families are {READOUT_BASE} and {READOUT_Q}<qubit>")
        if self.variant.startswith("rs-") and self.variant not in MSTATE:
            raise ValueError(f"{self.variant!r}: run 10's families are {MSTATE}")
        if self.variant.startswith("rc-") and self.variant not in MSTATE_CLEAN:
            raise ValueError(f"{self.variant!r}: run 11's families are {MSTATE_CLEAN}")
        if self.variant.startswith("rd-") and self.variant not in MSTATE_DROP:
            raise ValueError(f"{self.variant!r}: run 12's families are {MSTATE_DROP}")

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
    def readout(self) -> bool:
        """One of runs 9-12's families: run 8's rounds without the CX, the window between barriers varied."""
        return self.variant.startswith(("rx-", "rs-", "rc-", "rd-"))

    @property
    def mstate(self) -> bool:
        """One of run 10's (MSTATE), run 11's (MSTATE_CLEAN) or run 12's (MSTATE_DROP) families: M in one state in
        every round, read in Z or waiting."""
        return self.variant in MSTATE or self.variant in MSTATE_CLEAN or self.variant in MSTATE_DROP

    @property
    def m_read(self) -> bool:
        """Runs 10-12: M is read in Z in every round (rs-z0, rs-z1, rc-z0, rc-z1, rd-z0, rd-z1)."""
        return self.mstate and self.variant[3] == "z"

    @property
    def readout_qubit(self) -> int:
        """Run 9, rx-zq<Q>: the qubit Q read in Z every round while A, M and B wait; -1 otherwise."""
        return int(self.variant[len(READOUT_Q):]) if self.variant.startswith(READOUT_Q) else -1

    @property
    def gates(self) -> bool:
        """Run 8: the round has CX(A,M) and CX(M,B)."""
        return self.variant in ("fx-gate-mid", "fx-gate")

    @property
    def mid_measured(self) -> bool:
        """M is measured every round and the target is B: the mediated witnesses, mid-only, fx-gate-mid, fx-mid."""
        return self.mediated or self.variant in ("mid-only", "fx-gate-mid", "fx-mid", "rx-hm")

    @property
    def mid_record(self) -> bool:
        """A qubit is read every round, one bit per round before A's and B's (M in X, M in Z, or run 9's Q in Z)."""
        return self.mid_measured or self.variant == "rx-zm" or self.m_read or self.readout_qubit >= 0

    @property
    def m_pattern(self) -> tuple[int, ...]:
        """Run 8, fx-gate and fx-idle (M not measured): M's state in each round as it would be if M were measured: |0>
        in round 1 (M starts there), then the k - 1 bits of one of the 2^(k-1) patterns. Copy t takes number t
        (cyclically) of them, in an order shuffled per k and preparation, the same for both families. With copies a
        multiple of 2^(k-1) the copies run through every pattern equally often, so the covariance between copies is that
        of independent fair bits per round, as with M measured, not of a sample of them (plan_factorial checks the
        multiple). In fx-gate-mid and fx-mid M's state is the outcome of its last measurement, different in every
        shot. Runs 10-12 (MSTATE, MSTATE_CLEAN, MSTATE_DROP): the family's state in every round, the same in every
        copy."""
        if self.mstate:
            return (int(self.variant[-1]),) * self.rounds
        if self.variant not in ("fx-gate", "fx-idle") and not (self.readout and not self.mid_measured):
            return ()  # run 9: every family but rx-hm (M read in X) takes the patterns, as fx-idle does
        free = self.rounds - 1
        order = list(range(2 ** free))
        random.Random(f"fdnc-fx:k{self.rounds}-{self.sa}{self.sb}").shuffle(order)
        v = order[self.instance % len(order)]
        return (0, *((v >> j) & 1 for j in range(free)))

    @property
    def e_pattern(self) -> tuple[int, ...]:
        """Run 8, fx-mid and fx-idle (no CX): the rounds where B gets an X, its echo (B waits in an X eigenstate, so the
        X turns the sign of the phase B gathers and nothing else): rounds 2, 4, 6, ..., the same in every copy, a full
        spin echo at even k. Fixed, not drawn: B's echo then goes with M's state exactly where CX(M,B) ties them
        (fx-gate-mid, fx-gate), and nowhere else; that tie, and the echo's distribution (random with the CX, fixed
        without), go with the CX, into the gates part. Per-copy echo patterns would have to be paired with M's in
        fx-idle, and 32 copies cannot pair them evenly."""
        if self.variant not in ("fx-mid", "fx-idle") and not self.readout:
            return ()
        return tuple(i % 2 for i in range(self.rounds))

    @property
    def n_mid(self) -> int:
        return self.rounds if self.mid_record else 0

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


def plan_readout(rounds: Iterable[int], copies: int, qubits: Iterable[int] = (),
                 preps: Iterable[Sequence[int]] = ((0, 0), (0, 1)), seed: int | None = 2026) -> list[Setting]:
    """Run 9 (docs/kalai/run-9.md): `copies` copies per k and preparation of rx-idle, rx-hm, rx-zm and rx-zq<Q> for
    each Q in `qubits`, as many copies of spam, shuffled together so that drift between circuits hits every family
    alike. Even k only: B's fixed echo (X in rounds 2, 4, ...) then leaves B no unrefocused window (a phase B gathers in
    each window, the same in every window, cancels; the waits around the echo and a phase that follows M's state do
    not). A=|0> only."""
    rounds = sorted(set(rounds))
    qubits = list(dict.fromkeys(int(q) for q in qubits))
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))
    if len(preps) < 2 or any(p not in SIGNS for p in preps) or any(sa for sa, _ in preps):
        raise ValueError(f"need the two A=|0> preparations 0+,0- (or a subset of at least two), got {preps}")
    if len(rounds) < 2 or min(rounds) < 2 or any(k % 2 for k in rounds):
        raise ValueError(f"need at least two even round counts >= 2 (B's fixed echo balances B's windows only at even k), "
                         f"got {rounds}")
    if copies < COPIES_MIN:
        raise ValueError(f"need at least {COPIES_MIN} copies per cell: the error comes from their spread")
    if any(copies % 2 ** (k - 1) for k in rounds):
        raise ValueError(f"copies ({copies}) must be a multiple of 2^(k-1) for every k in {rounds}: the copies run "
                         "through every pattern of M's state equally often (Setting.m_pattern)")
    if any(q < 0 for q in qubits):
        raise ValueError(f"qubits to read must be >= 0, got {qubits}")
    families = (*READOUT_BASE, *(f"{READOUT_Q}{q}" for q in qubits))
    out = [Setting("spam", 0, sa, sb, instance=t) for t in range(copies) for sa, sb in preps]
    out += [Setting(v, k, sa, sb, instance=t) for v in families for k in rounds for sa, sb in preps
            for t in range(copies)]
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


def plan_mstate(rounds: Iterable[int], copies: int, preps: Iterable[Sequence[int]] = ((0, 0), (0, 1)),
                seed: int | None = 2026, clean: bool = False, drop: bool = False) -> list[Setting]:
    """Run 10 (docs/kalai/run-10.md): `copies` identical copies per k and preparation of rs-w0, rs-w1, rs-z0 and rs-z1
    (M in |0> or |1> in every round, waiting or read in Z), as many copies of spam, shuffled together so that drift
    between circuits hits every family alike. Even k only (B's fixed echo, as in run 9), A=|0> only. clean: run 11
    (docs/kalai/run-11.md), the same circuits named rc-* (the verdict on the shots with a clean record of M). drop: run
    12 (docs/kalai/run-12.md), the same circuits named rd-* (as run 11, a circuit with few clean shots dropped)."""
    if clean and drop:
        raise ValueError("clean (run 11) and drop (run 12) name the same circuits differently: pick one")
    rounds = sorted(set(rounds))
    preps = tuple(sorted({(int(sa), int(sb)) for sa, sb in preps}))
    if len(preps) < 2 or any(p not in SIGNS for p in preps) or any(sa for sa, _ in preps):
        raise ValueError(f"need the two A=|0> preparations 0+,0- (or a subset of at least two), got {preps}")
    if len(rounds) < 2 or min(rounds) < 2 or any(k % 2 for k in rounds):
        raise ValueError(f"need at least two even round counts >= 2 (B's fixed echo balances B's windows only at even k), "
                         f"got {rounds}")
    if copies < COPIES_MIN:
        raise ValueError(f"need at least {COPIES_MIN} copies per cell: the error comes from their spread")
    out = [Setting("spam", 0, sa, sb, instance=t) for t in range(copies) for sa, sb in preps]
    out += [Setting(v, k, sa, sb, instance=t) for v in (MSTATE_DROP if drop else MSTATE_CLEAN if clean else MSTATE)
            for k in rounds
            for sa, sb in preps
            for t in range(copies)]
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

    tgt = b if s.mid_measured or s.factorial or s.readout else m
    q = s.readout_qubit
    fence = ("barrier", a, m, b) if q < 0 else ("barrier", a, m, b, q)  # run 9: Q's reading inside the fences
    if s.variant.startswith("bell"):
        o.append(("h", a))
    else:
        if s.sa:
            o.append(("x", a))
        if s.sb:
            o.append(("x", tgt))
        o.append(("h", tgt))
    o.append(fence)
    rng = random.Random(s.twirl_seed) if s.variant in ("twirled", "probe") else None
    window_a = "XY" if s.variant == "probe" else s.window_a  # same draws as "IZ": I -> X, Z -> Y
    mp, ep = s.m_pattern, s.e_pattern
    for i in range(s.rounds):
        if s.factorial or s.readout:
            if mp and mp[i] != (mp[i - 1] if i else 0):
                # fx-gate, fx-idle: M into m_pattern's state for this round, a pulse of its own in both (the barrier
                # keeps the transpiler from merging it into the CX): M's X pulses go with "M not measured"
                o += [("x", m), fence]
            if s.gates:
                o += [("cx", a, m), ("cx", m, b)]
            else:  # run 9: Q waits too, so its readings are never back to back (QI rejects those, docs/tuna9-notes.md)
                o.append(("wait", GATE_FILL, a, m, b) if q < 0 else ("wait", GATE_FILL, a, m, b, q))
            if ep and ep[i]:
                o.append(("x", b))  # fx-mid, fx-idle: B's echo, after its wait, about where CZ(M,B) would give it
            o.append(fence)
            if s.mid_measured:
                o.append(("mid", m, i))
            elif s.variant == "rx-zm" or s.m_read:
                o.append(("midz", m, i))  # runs 9-11: M read in Z in the state the pattern gave it
            elif q >= 0:
                o.append(("midz", q, i))  # run 9: Q read in Z (it stays in |0>) while A, M and B wait at the fences
            else:
                o.append(("wait", MEAS_CYCLES, a, m, b))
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
        o.append(fence)
    n = s.n_mid
    if s.basis:
        return o + [(MEASURE[s.basis[0]], a, n), (MEASURE[s.basis[1]], tgt, n + 1)]
    return o + [("mz", a, n), ("mx", tgt, n + 1)]


def width(triple: Sequence[int], settings: Iterable[Setting] = ()) -> int:
    """Qubits of the circuits: 0..max of the triple and of any qubit run 9 reads."""
    return max([*triple, *(s.readout_qubit for s in settings)]) + 1


def circuit(s: Setting, triple: Sequence[int], n_qubits: int | None = None):
    """Qiskit circuit on physical qubits 0..n_qubits - 1 (default: 0..max(triple) and s's read qubit); one classical
    register (QI numbers bits per register)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    n = width(triple, [s]) if n_qubits is None else n_qubits
    if n < width(triple, [s]):
        raise ValueError(f"{s.name}: needs {width(triple, [s])} qubits, got {n}")
    qc = QuantumCircuit(QuantumRegister(n, "q"), ClassicalRegister(s.n_clbits, "c"), name=s.name)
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
        elif kind in ("mz", "midz"):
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


def transpile_options(triple: Sequence[int], n_qubits: int | None = None) -> dict:
    """Pin A, M, B (and any qubit run 9 reads) to the requested physical qubits; fail instead of routing through
    other qubits. n_qubits: the circuits' width (default max(triple) + 1)."""
    n = max(triple) + 1 if n_qubits is None else n_qubits
    return {"optimization_level": 1, "initial_layout": list(range(n)), "routing_method": "none"}
