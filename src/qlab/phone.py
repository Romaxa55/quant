"""Inter-branch message transfer (Violaris, arXiv:2601.08102) with a decoherence control.

Registers, each one qubit: Q (measured by the friend), R (room label), F (friend's outcome), A (the rest of the friend
and lab), M (friend's message memory), P (paper), and E (an environment outside Wigner's control).

1. Q in |+>; the friend measures it: CX(Q,F); the room label: CX(F,R).
2. CX(Q,E). E starts in |+> in the coherent family (the CX records nothing) and in |0> in the environment family
   (E keeps a record of the outcome: the friend's branches decohere). Same pulses; one H differs.
3. The friend thinks and composes a message: V = CX(F,A) CX(F,M), so gamma_f = mu_f = f; writes it: CX(M,P).
4. Wigner: V^dagger, the branch swap X_Q X_R X_F, V again. Barriers between the steps keep the transpiler from
   cancelling them into a few X gates: the device has to run the friend's uncomputation and recomputation.
5. The friend now holding outcome g finds mu_(1-g) on the paper: P = 1 - F.

The transfer is read in the Z basis. Everything after the H on Q permutes basis states, so the Z-basis statistics
come out the same whether or not the branches stayed coherent: the transfer cannot tell a message that crossed
branches from a memory edit inside one branch. What separates them is the coherence c between |111110> and |000001>
over Q,R,F,A,M,P. Q,R,F,A,M are measured in cos(phi) X + sin(phi) Y and P in cos(phi) X - sin(phi) Y: in that frame
the target pair is a GHZ pair, and the parity is 2|c| cos(6 phi + theta) plus terms at frequencies 0, 2, 4 from other
pairs of strings. Frequency 6 belongs to the target pair alone; J = 7 phases on [0, pi) read it without aliasing.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from qiskit import QuantumCircuit

ROLES = ("Q", "R", "F", "A", "M", "P", "E")
MEASURED = ROLES[:6]  # E is never read
DEFAULT_LAYOUT = (1, 6, 4, 7, 2, 5, 0)  # Tuna-9: F on q4, the qubit with four neighbours
COUPLED = (("Q", "F"), ("F", "R"), ("F", "A"), ("F", "M"), ("M", "P"), ("Q", "E"))
FAMILIES = ("coherent", "environment", "measured")
CONTROL = "no-wigner"
FLIPPED = "P"  # the one role where the target string 111110 has a 0: measured at -phi
PHASES = 7  # frequencies -6..6 in steps of 2: 7 phases on [0, pi) keep +6 apart from -6
FREQ = 6
TARGET = {"phone": ((1, 1, 1, 1, 1, 0), (0, 0, 0, 0, 0, 1)), CONTROL: ((1, 1, 1, 1, 1, 1), (0, 0, 0, 0, 0, 0))}
Z95 = 1.6448536269514722  # one-sided 95%
RAYLEIGH_5SIGMA = 5.5  # |c|/error with no coherence is Rayleigh: P(> 5.5) = 2.7e-7, the one-sided 5 sigma tail
RATIO_MAX = 0.2  # the environment family keeps at most this share of the coherent family's |c|


def check_layout(layout: Sequence[int], edges: Sequence[tuple[int, int]] | None) -> dict[str, int]:
    if len(layout) != len(ROLES) or len(set(layout)) != len(ROLES):
        raise ValueError(f"layout needs {len(ROLES)} different qubits for {','.join(ROLES)}, got {list(layout)}")
    q = dict(zip(ROLES, layout, strict=True))
    if edges is not None:
        have = {frozenset(e) for e in edges}
        missing = [f"{a}-{b} (q{q[a]}-q{q[b]})" for a, b in COUPLED if frozenset((q[a], q[b])) not in have]
        if missing:
            raise ValueError(f"layout {list(layout)}: not coupled on this backend: {', '.join(missing)}")
    return q


def phases(j: int = PHASES) -> list[float]:
    """phi_k = pi k / J on [0, pi): the parity's period."""
    return [math.pi * k / j for k in range(j)]


def circuit(family: str, layout: Sequence[int], phi: float | None = None) -> QuantumCircuit:
    """phi None: Z basis; otherwise each measured role in cos(phi) X + sin(phi) Y, the paper P at -phi."""
    if family not in (*FAMILIES, CONTROL):
        raise ValueError(f"unknown family {family!r}")
    q = check_layout(layout, None)
    name = f"phone-{family}-" + ("z" if phi is None else f"p{round(math.degrees(phi))}")
    qc = QuantumCircuit(max(layout) + 1, 7 if family == "measured" else 6, name=name)
    qc.h(q["Q"])
    if family != "environment":
        qc.h(q["E"])
    qc.barrier()
    qc.cx(q["Q"], q["F"])
    qc.barrier()
    qc.cx(q["F"], q["R"])
    qc.barrier()
    qc.cx(q["Q"], q["E"])
    qc.barrier()
    if family == "measured":
        qc.measure(q["Q"], 6)
        qc.barrier()

    def think():
        qc.cx(q["F"], q["A"])
        qc.cx(q["F"], q["M"])
        qc.barrier()

    think()
    qc.cx(q["M"], q["P"])
    qc.barrier()
    if family != CONTROL:
        qc.cx(q["F"], q["M"])
        qc.cx(q["F"], q["A"])
        qc.barrier()
        for r in ("Q", "R", "F"):
            qc.x(q[r])
        qc.barrier()
        think()
    if phi is not None:
        for r in MEASURED:
            qc.rz(phi if r == FLIPPED else -phi, q[r])  # rz(-a) then h measures cos(a) X + sin(a) Y
            qc.h(q[r])
    qc.barrier()
    for i, r in enumerate(MEASURED):
        qc.measure(q[r], i)
    return qc


def readout_circuit(layout: Sequence[int], ones: bool) -> QuantumCircuit:
    q = check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, 6, name=f"phone-readout-{int(ones)}")
    if ones:
        for r in MEASURED:
            qc.x(q[r])
    qc.barrier()
    for i, r in enumerate(MEASURED):
        qc.measure(q[r], i)
    return qc


def plan(layout: Sequence[int], j: int = PHASES) -> list[QuantumCircuit]:
    out = [circuit(CONTROL, layout)]
    for fam in FAMILIES:
        out.append(circuit(fam, layout))
        out += [circuit(fam, layout, phi) for phi in phases(j)]
    return out + [readout_circuit(layout, False), readout_circuit(layout, True)]


def _bits(key: str, n: int) -> tuple[int, ...]:
    """Measured roles Q..P from a counts key of n classical bits (classical bit 0 rightmost)."""
    k = key.replace(" ", "")
    if len(k) > n:
        raise ValueError(f"counts key {key!r} has more than {n} classical bits")
    k = k.zfill(n)
    return tuple(int(k[-1 - i]) for i in range(6))


@dataclass
class Family:
    name: str
    shots: int
    transfer: float  # P(paper = 1 - friend's outcome)
    transfer_se: float
    pop: float  # weight of the two target strings
    pop_se: float
    coherence: complex  # frequency-6 Fourier component of the parity: |c| e^(i theta)
    coherence_se: float  # along its own direction
    parity: list[float] = field(default_factory=list)
    parity_var: list[float] = field(default_factory=list)  # shot-noise variance of each parity

    @property
    def fidelity(self) -> float:
        return self.pop / 2 + abs(self.coherence)

    @property
    def fidelity_se(self) -> float:
        return math.hypot(self.pop_se / 2, self.coherence_se)

    @property
    def coherence_z(self) -> float:
        """|c| in its errors: Rayleigh-distributed when there is no coherence."""
        return abs(self.coherence) / self.coherence_se if self.coherence_se > 0 else math.nan


def _z_stats(counts: dict[str, int], n_bits: int, target) -> tuple[int, float, float]:
    shots = sum(counts.values())
    moved = sum(v for k, v in counts.items() if _bits(k, n_bits)[5] != _bits(k, n_bits)[2])
    hit = sum(v for k, v in counts.items() if _bits(k, n_bits) in target)
    return shots, moved / shots, hit / shots


def _parity(counts: dict[str, int], n_bits: int) -> tuple[float, float]:
    shots = sum(counts.values())
    p = sum(v * (-1) ** sum(_bits(k, n_bits)) for k, v in counts.items()) / shots
    return p, (1 - p * p) / shots


def _projection_var(var: Sequence[float], theta: float) -> float:
    """Variance of Re(c e^(-i theta)) = (1/J) sum_k P_k cos(FREQ phi_k + theta)."""
    return sum(v * math.cos(FREQ * phi + theta) ** 2 for v, phi in zip(var, phases(len(var)), strict=True)) / len(var) ** 2


def family(name: str, z_counts: dict[str, int], parity_counts: Sequence[dict[str, int]]) -> Family:
    n_bits = 7 if name == "measured" else 6
    shots, moved, hit = _z_stats(z_counts, n_bits, TARGET["phone" if name != CONTROL else CONTROL])
    pars = [_parity(c, n_bits) for c in parity_counts]
    ps, vs = [p for p, _ in pars], [v for _, v in pars]
    c, se = 0j, math.nan  # the no-Wigner control has no parity circuits
    if pars:
        c = sum(p * cmath.exp(-1j * FREQ * phi) for p, phi in zip(ps, phases(len(ps)), strict=True)) / len(ps)
        se = math.sqrt(_projection_var(vs, cmath.phase(c)))
    return Family(name, shots, moved, math.sqrt(moved * (1 - moved) / shots), hit, math.sqrt(hit * (1 - hit) / shots),
                  c, se, ps, vs)


def along(f: Family, ref: Family) -> tuple[float, float]:
    """f's coherence projected on ref's phase, and its error: unbiased, unlike |c| near zero."""
    if not ref.coherence or not f.parity:
        return 0.0, math.nan
    th = cmath.phase(ref.coherence)
    return (f.coherence * cmath.exp(-1j * th)).real, math.sqrt(_projection_var(f.parity_var, th))


def readout_flips(c0: dict[str, int], c1: dict[str, int]) -> list[tuple[float, float]]:
    """Per measured role: P(read 1 | prepared 0), P(read 0 | prepared 1)."""
    out = []
    n0, n1 = sum(c0.values()), sum(c1.values())
    for i in range(6):
        e0 = sum(v for k, v in c0.items() if _bits(k, 6)[i] == 1) / n0
        e1 = sum(v for k, v in c1.items() if _bits(k, 6)[i] == 0) / n1
        out.append((e0, e1))
    return out


def analyze_counts(counts: Sequence[dict[str, int]], j: int = PHASES) -> tuple[dict[str, Family], list[str], dict]:
    """counts in the order of plan()."""
    if len(counts) != 1 + len(FAMILIES) * (1 + j) + 2:
        raise ValueError(f"expected {1 + len(FAMILIES) * (1 + j) + 2} circuits, got {len(counts)}")
    fams = {CONTROL: family(CONTROL, counts[0], [])}
    for i, name in enumerate(FAMILIES):
        base = 1 + i * (1 + j)
        fams[name] = family(name, counts[base], counts[base + 1: base + 1 + j])
    flips = readout_flips(counts[-2], counts[-1])
    coh = fams["coherent"]
    lines = ["Message transfer: P(paper = 1 - friend's outcome) in the Z basis (expected 1; without Wigner 0)"]
    for name in (CONTROL, *FAMILIES):
        f = fams[name]
        lines.append(f"  {name:12s} {f.transfer:.4f} +- {1.96 * f.transfer_se:.4f} (95%), "
                     f"target strings {f.pop:.4f}")
    lines.append("Coherence c between |111110> and |000001> on Q,R,F,A,M,P (frequency-6 parity component); "
                 "fidelity with the closest (|111110> + e^(i theta)|000001>)/sqrt2")
    metrics: dict = {"families": {}}
    for name in FAMILIES:
        f = fams[name]
        proj, proj_se = along(f, coh)
        # |c| near zero is biased up by noise, so a control's fidelity would overshoot 1/2: only the coherent family's
        # is printed.
        fid = (f", fidelity {f.fidelity:.4f}, >= {f.fidelity - Z95 * f.fidelity_se:.4f} (95% one-sided)"
               if name == "coherent" else "")
        lines.append(f"  {name:12s} |c| {abs(f.coherence):.4f} +- {f.coherence_se:.4f} ({f.coherence_z:.1f} errors), "
                     f"along the coherent phase {proj:+.4f} +- {proj_se:.4f}{fid}")
        metrics["families"][name] = {
            "transfer": f.transfer, "transfer_se": f.transfer_se, "pop": f.pop, "pop_se": f.pop_se,
            "coherence_abs": abs(f.coherence), "coherence_phase_deg": math.degrees(cmath.phase(f.coherence)),
            "coherence_se": f.coherence_se, "coherence_z": f.coherence_z, "along_coherent": proj,
            "along_coherent_se": proj_se, "fidelity": f.fidelity, "fidelity_se": f.fidelity_se, "parity": f.parity}
    metrics["families"][CONTROL] = {"transfer": fams[CONTROL].transfer, "transfer_se": fams[CONTROL].transfer_se,
                                    "pop": fams[CONTROL].pop}
    metrics["readout"] = {r: {"0to1": a, "1to0": b} for r, (a, b) in zip(MEASURED, flips, strict=True)}
    lines.append("Readout, P(1|0) / P(0|1): " + ", ".join(
        f"{r} {a:.3f}/{b:.3f}" for r, (a, b) in zip(MEASURED, flips, strict=True)))
    lines += verdict(fams)
    return fams, lines, metrics


def verdict(fams: dict[str, Family]) -> list[str]:
    """The reading rules of the plan (docs/everett-phone.md)."""
    coh, env, mea, ctl = fams["coherent"], fams["environment"], fams["measured"], fams[CONTROL]
    out = []

    def lo(f):
        return f.transfer - Z95 * f.transfer_se

    moved = lo(coh) > 0.5 and ctl.transfer + Z95 * ctl.transfer_se < 0.5
    out.append("Transfer: " + ("the paper holds the other branch's message (coherent lower bound above 1/2, "
                               "without Wigner below)" if moved else "not shown"))
    coherent = coh.coherence_z > RAYLEIGH_5SIGMA
    out.append("Coherent family: " + (f"the two branch strings are coherent, |c| = {coh.coherence_z:.1f} errors (> "
                                      f"{RAYLEIGH_5SIGMA}): the friend's branches stayed coherent through Wigner's "
                                      "operations" if coherent else
                                      f"coherence not shown (|c| = {coh.coherence_z:.1f} errors): no reading about "
                                      "branches"))
    f_lo = coh.fidelity - Z95 * coh.fidelity_se
    out.append("  six-qubit entanglement (secondary): " + (
        f"certified, fidelity >= {f_lo:.3f} > 1/2" if f_lo > 0.5 else f"not certified, fidelity >= {f_lo:.3f}"))
    ratio_hi = (abs(env.coherence) + Z95 * env.coherence_se) / abs(coh.coherence) if coh.coherence else math.nan
    env_moved = lo(env) > 0.5
    env_ok = env_moved and ratio_hi <= RATIO_MAX
    diff = coh.transfer - env.transfer
    diff_se = math.hypot(coh.transfer_se, env.transfer_se)
    out.append(f"Environment family: transfer {'shown' if env_moved else 'not shown'}; |c| = {env.coherence_z:.1f} "
               f"errors, <= {ratio_hi:.3f} of the coherent one (95% one-sided); transfer coherent minus environment "
               f"{diff:+.4f}, 95% [{diff - 1.96 * diff_se:+.4f}, {diff + 1.96 * diff_se:+.4f}]")
    if coherent and not env_ok:
        if not env_moved:
            why = "no transfer in it"
        elif env.coherence_z > RAYLEIGH_5SIGMA:
            why = f"coherence left in it (|c| > {RAYLEIGH_5SIGMA} errors): E did not record the outcome"
        else:
            why = (f"its coherence is not shown, but the coherent |c| is too small to bound it below {RATIO_MAX} "
                   "of that")
        out.append(f"  the environment control did not work ({why}): check the circuits and the readout first; "
                   "no reading")
    out.append(f"Measured family (descriptive): transfer {mea.transfer:.4f}, |c| = {mea.coherence_z:.1f} errors "
               f"({abs(mea.coherence) / abs(coh.coherence) if coh.coherence else math.nan:.3f} of the coherent one)")
    if moved and coherent and env_ok:
        out.append("Reading: the message moves to the paper with or without coherent branches; only the coherence "
                   "differs. The transfer alone cannot tell a message from another branch from an edited memory "
                   "in one branch; it says nothing for or against many worlds.")
    return out
