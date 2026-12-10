"""Coherence ladder for the Everett phone (qlab phone) on the same qubits: where does the six-qubit coherence go?

The phone run on Tuna-9 (2026-12-10) moved the message but showed no coherence between the two branch strings
(|c| = 0.005 +- 0.003). This experiment builds the phone's state step by step with the protocol's own gates and reads
the GHZ coherence after each step:

  rung 2   H(Q), CX(Q,F)                                Q,F
  rung 3   + CX(F,R)                                    Q,F,R
  rung 3e  + H(E) at the start, CX(Q,E) (E in |+>)      Q,F,R    (the coherent family's environment step)
  rung 4   + CX(F,A)                                    Q,F,R,A
  rung 5   + CX(F,M)                                    Q,F,R,A,M
  rung 6   + CX(M,P)                                    Q,F,R,A,M,P  = the phone's state before Wigner (no-wigner)

and then the whole phone again (qlab phone's 27 circuits, a repeat of its plan). Barriers sit where the phone has them.
Rung n is read like the phone: its n qubits in cos(phi) X + sin(phi) Y, phi = pi k / 7; the parity of those n bits is
2|c| cos(n phi + theta) plus lower frequencies, and the pair |0..0>, |1..1> alone has frequency n, so 7 phases on
[0, pi) read it without aliasing for every n <= 6. All six roles are always measured; a rung's other roles idle in |0>.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit

from qlab import phone as P

RUNGS = ("2", "3", "3e", "4", "5", "6")
QUBITS = {"2": ("Q", "F"), "3": ("Q", "F", "R"), "3e": ("Q", "F", "R"), "4": ("Q", "F", "R", "A"),
          "5": ("Q", "F", "R", "A", "M"), "6": ("Q", "F", "R", "A", "M", "P")}
CZ = {"2": 1, "3": 2, "3e": 3, "4": 4, "5": 5, "6": 6, "phone": 10}
ADDS = {"2": "CX(Q,F)", "3": "CX(F,R), R joins", "3e": "CX(Q,E) with E in |+>", "4": "CX(F,A), A joins",
        "5": "CX(F,M), M joins", "6": "CX(M,P), P joins", "phone": "Wigner's V^dagger, X_Q X_R X_F, V (4 more CZ)"}
STEPS = (*RUNGS, "phone")


def circuit(rung: str, layout: Sequence[int], phi: float | None = None) -> QuantumCircuit:
    """phi None: Z basis; otherwise the rung's qubits in cos(phi) X + sin(phi) Y."""
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}")
    q = P.check_layout(layout, None)
    i = RUNGS.index(rung)
    name = f"ladder-{rung}-" + ("z" if phi is None else f"p{round(math.degrees(phi))}")
    qc = QuantumCircuit(max(layout) + 1, 6, name=name)
    qc.h(q["Q"])
    if i >= 2:
        qc.h(q["E"])
    qc.barrier()
    qc.cx(q["Q"], q["F"])
    qc.barrier()
    if i >= 1:
        qc.cx(q["F"], q["R"])
        qc.barrier()
    if i >= 2:
        qc.cx(q["Q"], q["E"])
        qc.barrier()
    if i >= 3:
        qc.cx(q["F"], q["A"])
        if i >= 4:
            qc.cx(q["F"], q["M"])
        qc.barrier()
    if i >= 5:
        qc.cx(q["M"], q["P"])
        qc.barrier()
    if phi is not None:
        for r in QUBITS[rung]:
            qc.rz(-phi, q[r])  # rz(-a) then h measures cos(a) X + sin(a) Y
            qc.h(q[r])
    qc.barrier()
    for k, r in enumerate(P.MEASURED):
        qc.measure(q[r], k)
    return qc


def plan(layout: Sequence[int], j: int = P.PHASES) -> list[QuantumCircuit]:
    out = []
    for rung in RUNGS:
        out.append(circuit(rung, layout))
        out += [circuit(rung, layout, phi) for phi in P.phases(j)]
    return out + P.plan(layout, j)


@dataclass
class Rung:
    name: str
    n: int
    pop: float  # weight of |0..0> and |1..1> on the rung's qubits
    pop_se: float
    coherence: complex  # frequency-n Fourier component of the rung's parity
    coherence_se: float  # along its own direction
    parity: list[float]

    @property
    def coherence_z(self) -> float:
        return abs(self.coherence) / self.coherence_se if self.coherence_se > 0 else math.nan

    @property
    def fidelity(self) -> float:
        return self.pop / 2 + abs(self.coherence)

    @property
    def fidelity_se(self) -> float:
        return math.hypot(self.pop_se / 2, self.coherence_se)


def _roles(key: str) -> dict[str, int]:
    return dict(zip(P.MEASURED, P._bits(key, 6), strict=True))


def rung_stats(name: str, z_counts: dict[str, int], parity_counts: Sequence[dict[str, int]]) -> Rung:
    roles = QUBITS[name]
    n = len(roles)
    shots = sum(z_counts.values())
    hit = sum(v for k, v in z_counts.items() if len({_roles(k)[r] for r in roles}) == 1) / shots
    ps, vs = [], []
    for c in parity_counts:
        m = sum(c.values())
        p = sum(v * (-1) ** sum(_roles(k)[r] for r in roles) for k, v in c.items()) / m
        ps.append(p)
        vs.append((1 - p * p) / m)
    phis = P.phases(len(ps))
    coh = sum(p * cmath.exp(-1j * n * phi) for p, phi in zip(ps, phis, strict=True)) / len(ps)
    th = cmath.phase(coh)
    se = math.sqrt(sum(v * math.cos(n * phi + th) ** 2 for v, phi in zip(vs, phis, strict=True))) / len(ps)
    return Rung(name, n, hit, math.sqrt(hit * (1 - hit) / shots), coh, se, ps)


def analyze_counts(counts: Sequence[dict[str, int]], j: int = P.PHASES) -> tuple[dict, list[str], dict]:
    """counts in the order of plan()."""
    per = 1 + j
    if len(counts) != len(RUNGS) * per + 1 + len(P.FAMILIES) * per + 2:
        raise ValueError(f"expected {len(RUNGS) * per + 1 + len(P.FAMILIES) * per + 2} circuits, got {len(counts)}")
    rungs = {r: rung_stats(r, counts[i * per], counts[i * per + 1: (i + 1) * per]) for i, r in enumerate(RUNGS)}
    fams, phone_lines, phone_metrics = P.analyze_counts(counts[len(RUNGS) * per:], j)
    coh = fams["coherent"]
    lines = ["Coherence ladder: GHZ coherence |c| between |0..0> and |1..1> after each step of the protocol "
             "(frequency-n parity component); fidelity with the closest GHZ state = pop/2 + |c|"]
    metrics: dict = {"rungs": {}}
    for r in RUNGS:
        g = rungs[r]
        lines.append(f"  rung {r:3s} {g.n} qubits, {CZ[r]} CZ: |c| {abs(g.coherence):.4f} +- {g.coherence_se:.4f} "
                     f"({g.coherence_z:.1f} errors), pop {g.pop:.4f}, fidelity {g.fidelity:.4f} "
                     f">= {g.fidelity - P.Z95 * g.fidelity_se:.4f} (95% one-sided)   [{ADDS[r]}]")
        metrics["rungs"][r] = {"n": g.n, "cz": CZ[r], "coherence_abs": abs(g.coherence), "coherence_se": g.coherence_se,
                               "coherence_z": g.coherence_z, "coherence_phase_deg": math.degrees(cmath.phase(g.coherence)),
                               "pop": g.pop, "pop_se": g.pop_se, "fidelity": g.fidelity, "fidelity_se": g.fidelity_se,
                               "parity": g.parity}
    lines.append(f"  phone     6 qubits, {CZ['phone']} CZ: |c| {abs(coh.coherence):.4f} +- {coh.coherence_se:.4f} "
                 f"({coh.coherence_z:.1f} errors), the coherent family below   [{ADDS['phone']}]")
    lines += verdict(rungs, coh)
    lines.append("== the phone again (a repeat of qlab phone's plan, read by its rules) ==")
    lines += phone_lines
    metrics["phone"] = phone_metrics
    return {"rungs": rungs, "phone": fams}, lines, metrics


def verdict(rungs: dict[str, Rung], coh: P.Family) -> list[str]:
    """The reading rules of the README plan."""
    z = {r: rungs[r].coherence_z for r in RUNGS} | {"phone": coh.coherence_z}
    shown = {s: z[s] > P.RAYLEIGH_5SIGMA for s in STEPS}
    out = ["Shown (|c| > " + f"{P.RAYLEIGH_5SIGMA} errors): " + ", ".join(
        f"{s} {'yes' if shown[s] else 'no'}" for s in STEPS)]
    if not shown["2"]:
        out.append("Ladder: even the first pair Q,F shows no coherence: check the readout and Q, F first; "
                   "no reading about where the coherence goes")
        return out
    lost = next((s for s in STEPS if not shown[s]), None)
    if lost is None:
        out.append("Ladder: coherence shown at every step, the full phone included: no break")
        return out
    after = STEPS[STEPS.index(lost) + 1:]
    if any(shown[s] for s in after):
        back = ", ".join(s for s in after if shown[s])
        out.append(f"Ladder: not monotone: coherence lost at {lost} but shown again at {back}: no single break")
        return out
    prev = STEPS[STEPS.index(lost) - 1]
    out.append(f"Ladder: coherence holds through {prev} and is lost at {lost} ({ADDS[lost]}); "
               f"|c| {abs(rungs[prev].coherence):.4f} -> "
               f"{abs(rungs[lost].coherence) if lost in rungs else abs(coh.coherence):.4f}")
    return out
