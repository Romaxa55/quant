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

The transfer is read in the Z basis. It comes out the same whether or not the branches stayed coherent (the swap
acts on a classical mixture just as well), so it cannot tell a message that crossed branches from a memory edit
inside one branch. What separates them is the coherence of the final six-qubit state (|111110> + |000001>)/sqrt2
over Q,R,F,A,M,P: its parity in the basis cos(phi) X + sin(phi) Y on every qubit is 2|c| cos(4 phi + theta),
sampled at J phases and read by its Fourier component.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit

ROLES = ("Q", "R", "F", "A", "M", "P", "E")
MEASURED = ROLES[:6]  # E is never read
DEFAULT_LAYOUT = (1, 6, 4, 7, 2, 5, 0)  # Tuna-9: F on q4, the qubit with four neighbours
COUPLED = (("Q", "F"), ("F", "R"), ("F", "A"), ("F", "M"), ("M", "P"), ("Q", "E"))
FAMILIES = ("coherent", "environment", "measured")
CONTROL = "no-wigner"
PHASES = 6
FREQ = 4  # ones minus zeros in 111110: the parity's frequency in phi
TARGET = {"phone": ((1, 1, 1, 1, 1, 0), (0, 0, 0, 0, 0, 1)), CONTROL: ((1, 1, 1, 1, 1, 1), (0, 0, 0, 0, 0, 0))}
Z95 = 1.6448536269514722  # one-sided 95%
RAYLEIGH_5SIGMA = 5.5  # |c|/error with no coherence is Rayleigh: P(> 5.5) = 2.7e-7, the one-sided 5 sigma tail
RATIO_MAX = 0.2  # the environment family keeps at most this share of the coherent family's coherence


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
    """phi_j = 2 pi j / (FREQ J): one period of the parity."""
    return [2 * math.pi * k / (FREQ * j) for k in range(j)]


def circuit(family: str, layout: Sequence[int], phi: float | None = None) -> QuantumCircuit:
    """phi None: Z basis; otherwise every measured qubit in the basis cos(phi) X + sin(phi) Y."""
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
    for i, r in enumerate(MEASURED):
        if phi is not None:
            qc.rz(-phi, q[r])
            qc.h(q[r])
    qc.barrier()
    for i, r in enumerate(MEASURED):
        qc.measure(q[r], i)
    return qc


def readout_circuit(layout: Sequence[int], ones: bool) -> QuantumCircuit:
    q = check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, 6, name=f"phone-readout-{int(ones)}")
    for i, r in enumerate(MEASURED):
        if ones:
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
    """Measured roles Q..P from a counts key (classical bit 0 rightmost)."""
    k = key.replace(" ", "").zfill(n)
    return tuple(int(k[-1 - i]) for i in range(6))


@dataclass
class Family:
    name: str
    shots: int
    transfer: float  # P(paper = 1 - friend's outcome)
    transfer_se: float
    pop: float  # weight of the two target strings
    pop_se: float
    coherence: complex  # Fourier component of the parity: |c| e^(i theta)
    coherence_se: float  # along its own direction
    parity: list[float]

    @property
    def fidelity(self) -> float:
        return self.pop / 2 + abs(self.coherence)

    @property
    def fidelity_se(self) -> float:
        return math.hypot(self.pop_se / 2, self.coherence_se)


def _z_stats(counts: dict[str, int], n_bits: int, target) -> tuple[int, float, float]:
    shots = sum(counts.values())
    moved = sum(v for k, v in counts.items() if _bits(k, n_bits)[5] != _bits(k, n_bits)[2])
    hit = sum(v for k, v in counts.items() if _bits(k, n_bits) in target)
    return shots, moved / shots, hit / shots


def _parity(counts: dict[str, int], n_bits: int) -> tuple[float, float]:
    shots = sum(counts.values())
    p = sum(v * (-1) ** sum(_bits(k, n_bits)) for k, v in counts.items()) / shots
    return p, (1 - p * p) / shots


def family(name: str, z_counts: dict[str, int], parity_counts: Sequence[dict[str, int]]) -> Family:
    n_bits = 7 if name == "measured" else 6
    shots, moved, hit = _z_stats(z_counts, n_bits, TARGET["phone" if name != CONTROL else CONTROL])
    j = len(parity_counts)
    pars = [_parity(c, n_bits) for c in parity_counts]
    c, var = 0j, math.nan  # the no-Wigner control has no parity circuits
    if j:
        c = sum(p * cmath.exp(-1j * FREQ * phi) for (p, _), phi in zip(pars, phases(j), strict=True)) / j
        th = cmath.phase(c)
        var = sum(v * math.cos(FREQ * phi + th) ** 2 for (_, v), phi in zip(pars, phases(j), strict=True)) / j ** 2
    return Family(name, shots, moved, math.sqrt(moved * (1 - moved) / shots), hit, math.sqrt(hit * (1 - hit) / shots),
                  c, math.sqrt(var), [p for p, _ in pars])


def along(f: Family, ref: Family) -> tuple[float, float]:
    """f's coherence projected on ref's phase, and its error: unbiased, unlike |c| near zero."""
    if not ref.coherence or not f.parity:
        return 0.0, math.nan
    th = cmath.phase(ref.coherence)
    val = (f.coherence * cmath.exp(-1j * th)).real
    pars = f.parity
    var = sum((1 - p * p) / f.shots * math.cos(FREQ * phi + th) ** 2
              for p, phi in zip(pars, phases(len(pars)), strict=True)) / len(pars) ** 2
    return val, math.sqrt(var)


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
    lines.append("Coherence of Q,R,F,A,M,P: parity amplitude |c| and fidelity with the closest "
                 "(|111110> + e^(i theta)|000001>)/sqrt2")
    metrics: dict = {"families": {}}
    for name in FAMILIES:
        f = fams[name]
        proj, proj_se = along(f, coh)
        ratio = proj / abs(coh.coherence) if coh.coherence else math.nan
        # |c| near zero is biased up by noise, so a control's fidelity would overshoot 1/2: only the coherent family's
        # is printed; the controls are read by their unbiased projection on the coherent phase.
        fid = (f", fidelity {f.fidelity:.4f}, >= {f.fidelity - Z95 * f.fidelity_se:.4f} (95% one-sided)"
               if name == "coherent" else "")
        lines.append(f"  {name:12s} |c| {abs(f.coherence):.4f} +- {f.coherence_se:.4f}, along the coherent phase "
                     f"{proj:+.4f} +- {proj_se:.4f} ({ratio:+.3f} of coherent){fid}")
        metrics["families"][name] = {
            "transfer": f.transfer, "transfer_se": f.transfer_se, "pop": f.pop, "pop_se": f.pop_se,
            "coherence_abs": abs(f.coherence), "coherence_phase_deg": math.degrees(cmath.phase(f.coherence)),
            "coherence_se": f.coherence_se, "along_coherent": proj, "along_coherent_se": proj_se,
            "fidelity": f.fidelity, "fidelity_se": f.fidelity_se, "parity": f.parity}
    metrics["families"][CONTROL] = {"transfer": fams[CONTROL].transfer, "transfer_se": fams[CONTROL].transfer_se,
                                    "pop": fams[CONTROL].pop}
    metrics["readout"] = {r: {"0to1": a, "1to0": b} for r, (a, b) in zip(MEASURED, flips, strict=True)}
    lines.append("Readout, P(1|0) / P(0|1): " + ", ".join(
        f"{r} {a:.3f}/{b:.3f}" for r, (a, b) in zip(MEASURED, flips, strict=True)))
    lines += verdict(fams)
    return fams, lines, metrics


def verdict(fams: dict[str, Family]) -> list[str]:
    """The reading rules of the README plan."""
    coh, env, ctl = fams["coherent"], fams["environment"], fams[CONTROL]
    out = []
    lo = lambda f: f.transfer - Z95 * f.transfer_se  # noqa: E731
    moved = lo(coh) > 0.5 and ctl.transfer + Z95 * ctl.transfer_se < 0.5
    out.append("Transfer: " + ("the paper holds the other branch's message (coherent lower bound above 1/2, "
                               "without Wigner below)" if moved else "not shown"))
    z = abs(coh.coherence) / coh.coherence_se if coh.coherence_se > 0 else math.nan
    coherent = z > RAYLEIGH_5SIGMA
    out.append("Coherent family: " + (f"the two branch strings are coherent, |c| = {z:.1f} errors (> "
                                      f"{RAYLEIGH_5SIGMA}): the friend's branches stayed coherent through Wigner's "
                                      "operations" if coherent else f"coherence not shown (|c| = {z:.1f} errors)"))
    f_lo = coh.fidelity - Z95 * coh.fidelity_se
    out.append("  six-qubit entanglement (secondary): " + (
        f"certified, fidelity >= {f_lo:.3f} > 1/2" if f_lo > 0.5 else f"not certified, fidelity >= {f_lo:.3f}"))
    proj, se = along(env, coh)
    ratio_hi = (proj + Z95 * se) / abs(coh.coherence) if coh.coherence else math.nan
    env_moved = lo(env) > 0.5
    diff = coh.transfer - env.transfer
    diff_se = math.hypot(coh.transfer_se, env.transfer_se)
    out.append(f"Environment family: transfer {'shown' if env_moved else 'not shown'}; coherence along the coherent "
               f"phase <= {ratio_hi:.3f} of the coherent one (95% one-sided); transfer coherent minus environment "
               f"{diff:+.4f}, 95% [{diff - 1.96 * diff_se:+.4f}, {diff + 1.96 * diff_se:+.4f}]")
    if moved and coherent and env_moved and ratio_hi < RATIO_MAX:
        out.append("Reading: the message moves to the paper with or without coherent branches; only the coherence "
                   "differs. The transfer alone cannot tell a message from another branch from an edited memory "
                   "in one branch; it says nothing for or against many worlds.")
    return out
