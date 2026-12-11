"""Coherence ladder for the Everett phone (qlab phone): where does the six-qubit coherence go? (docs/everett-ladder.md)

The phone on Tuna-9 (2026-12-10) moved the message but showed no coherence between the two branch strings
(|c| = 0.005 +- 0.003). This experiment builds the phone's state step by step on the same qubits, with the protocol's
own gates and barriers, and reads the GHZ coherence after each step. Steps:

  2, 3, 4, 5, 6   Q,F; + R; + A; + M; + P: the GHZ chain with E never touched (E stays in |0>)
  3e, 6e          3 and 6 with the coherent family's environment step: E in |+> and CX(Q,E). 6e is the phone's state
                  before Wigner (its no-Wigner control with phases)
  3w, 3ew         3 and 3e, then 1.6 us of idle on all seven roles before the readout
  phone-n         the coherent phone with E never touched
  phone           the coherent phone (qlab phone's coherent family)
  phone-l         the coherent phone with E put in |+> just before CX(Q,E) instead of in the first layer

E is always measured in Z (classical bit 6) at the end. In the coherent family CX(Q,E) records nothing only if E is
exactly in |+>. Every Tuna-9 qubit turns in idle (whisper steps 3, 5, 6); if E turns by beta while it waits for CX(Q,E),
CX records the branch partly: over all shots the coherence is multiplied by |cos beta|, while each half split by E's Z
outcome keeps it, the halves' phases 2 beta apart. A coupling of E to the GHZ qubits after CX(Q,E) would leave the same
signature; phone-l tells the two apart. Step n is read like the phone: its n roles in cos(phi) X + sin(phi) Y (the
paper P at -phi when Wigner has flipped it), phi = pi k / 7; the parity of those n bits is 2|c| cos(n phi + theta) plus
frequencies n - 2, n - 4, ..., and 7 phases on [0, pi) keep frequency n apart from those for every n <= 6.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from qlab import phone as P

SHOTS = 8192
WAIT = 80  # cycles of 20 ns: 1.6 us of idle in 3w and 3ew
ROLES = (*P.MEASURED, "E")  # classical bit i = ROLES[i]; E is bit 6
E_BIT = 6
SIX = P.MEASURED


@dataclass(frozen=True)
class Step:
    name: str
    roles: tuple[str, ...]  # the GHZ roles read in the rotated basis
    env: bool  # E in |+> and CX(Q,E), as in the coherent family
    wait: int  # idle cycles before the readout
    wigner: bool  # Wigner's V^dagger, X_Q X_R X_F, V: the paper ends at 1 - F and is read at -phi
    adds: str
    late: bool = False  # E put in |+> just before CX(Q,E) instead of in the first layer


STEPS = {s.name: s for s in (
    Step("2", ("Q", "F"), False, 0, False, "H(Q), CX(Q,F)"),
    Step("3", ("Q", "F", "R"), False, 0, False, "CX(F,R): R joins"),
    Step("3e", ("Q", "F", "R"), True, 0, False, "E in |+> and CX(Q,E) on 3"),
    Step("3w", ("Q", "F", "R"), False, WAIT, False, "1.6 us idle on 3"),
    Step("3ew", ("Q", "F", "R"), True, WAIT, False, "1.6 us idle on 3e"),
    Step("4", ("Q", "F", "R", "A"), False, 0, False, "CX(F,A): A joins"),
    Step("5", ("Q", "F", "R", "A", "M"), False, 0, False, "CX(F,M): M joins"),
    Step("6", SIX, False, 0, False, "CX(M,P): P joins"),
    Step("6e", SIX, True, 0, False, "E in |+> and CX(Q,E) on 6: the phone before Wigner"),
    Step("phone-n", SIX, False, 0, True, "Wigner on 6 (4 more CZ): the phone with E untouched"),
    Step("phone", SIX, True, 0, True, "Wigner on 6e: the coherent phone"),
    Step("phone-l", SIX, True, 0, True, "the coherent phone with E put in |+> just before CX(Q,E)", late=True),
)}
CHAIN = ("2", "3", "4", "5", "6")
E_PAIRS = (("3", "3e"), ("6", "6e"), ("phone-n", "phone"), ("phone-n", "phone-l"))
TIME_PAIRS = (("3", "3w"), ("3e", "3ew"))
HIDE = 0.5  # E hides the coherence if all shots keep less than this share of what each E half keeps (95% both ways)
KEEP = 0.8  # E does not hide it if all shots keep at least this share (95% lower bound)
TIME_KILL = 0.5  # the idle kills the coherence if after it |c| stays below this share of before (95% both ways)
Z_TWO = 1.96  # two-sided 95%: the idle's ratio interval


def rules() -> dict:
    return {"shown_errors": P.RAYLEIGH_5SIGMA, "hide": HIDE, "keep": KEEP, "time_kill": TIME_KILL, "z95": P.Z95, "z_two": Z_TWO, "wait_cycles": WAIT,
            "phases": P.PHASES, "steps": list(STEPS), "chain": list(CHAIN), "e_pairs": [list(p) for p in E_PAIRS],
            "time_pairs": [list(p) for p in TIME_PAIRS]}


def _target(step: Step) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The two GHZ strings on the step's roles (role order as in step.roles)."""
    if step.wigner:
        return tuple(0 if r == P.FLIPPED else 1 for r in step.roles), tuple(1 if r == P.FLIPPED else 0 for r in step.roles)
    return (1,) * len(step.roles), (0,) * len(step.roles)


def circuit(name: str, layout: Sequence[int], phi: float | None = None) -> QuantumCircuit:
    """phi None: Z basis; otherwise the step's roles in cos(phi) X + sin(phi) Y (P at -phi after Wigner)."""
    if name not in STEPS:
        raise ValueError(f"unknown step {name!r}")
    s = STEPS[name]
    q = P.check_layout(layout, None)
    has = set(s.roles)
    qc = QuantumCircuit(max(layout) + 1, len(ROLES), name=f"ladder-{name}-" + ("z" if phi is None
                                                                                else f"p{round(math.degrees(phi))}"))
    qc.h(q["Q"])
    if s.env and not s.late:
        qc.h(q["E"])
    qc.barrier()
    qc.cx(q["Q"], q["F"])
    qc.barrier()
    if "R" in has:
        qc.cx(q["F"], q["R"])
        qc.barrier()
    if s.env:
        if s.late:
            qc.h(q["E"])
        qc.cx(q["Q"], q["E"])
        qc.barrier()

    def think():
        if "A" in has:
            qc.cx(q["F"], q["A"])
        if "M" in has:
            qc.cx(q["F"], q["M"])
        if has & {"A", "M"}:
            qc.barrier()

    think()
    if "P" in has:
        qc.cx(q["M"], q["P"])
        qc.barrier()
    if s.wigner:
        qc.cx(q["F"], q["M"])
        qc.cx(q["F"], q["A"])
        qc.barrier()
        for r in ("Q", "R", "F"):
            qc.x(q[r])
        qc.barrier()
        think()
    if s.wait:
        qc.delay(s.wait, [q[r] for r in P.ROLES], unit="dt")
        qc.barrier()
    if phi is not None:
        for r in s.roles:
            qc.rz(phi if (s.wigner and r == P.FLIPPED) else -phi, q[r])  # rz(-a) then h measures cos(a) X + sin(a) Y
            qc.h(q[r])
    qc.barrier()
    for i, r in enumerate(ROLES):
        qc.measure(q[r], i)
    return qc


def readout_circuit(layout: Sequence[int], ones: bool) -> QuantumCircuit:
    q = P.check_layout(layout, None)
    qc = QuantumCircuit(max(layout) + 1, len(ROLES), name=f"ladder-readout-{int(ones)}")
    if ones:
        for r in ROLES:
            qc.x(q[r])
    qc.barrier()
    for i, r in enumerate(ROLES):
        qc.measure(q[r], i)
    return qc


def plan(layout: Sequence[int] = P.DEFAULT_LAYOUT, j: int = P.PHASES) -> list[QuantumCircuit]:
    out = []
    for name in STEPS:
        out.append(circuit(name, layout))
        out += [circuit(name, layout, phi) for phi in P.phases(j)]
    return out + [readout_circuit(layout, False), readout_circuit(layout, True)]


def bits(key: str) -> tuple[int, ...]:
    """Roles Q,R,F,A,M,P,E from a counts key (classical bit 0 rightmost)."""
    k = key.replace(" ", "")
    if len(k) > len(ROLES):
        raise ValueError(f"counts key {key!r} has more than {len(ROLES)} classical bits")
    k = k.zfill(len(ROLES))
    return tuple(int(k[-1 - i]) for i in range(len(ROLES)))


@dataclass
class Coherence:
    shots: int
    c: complex  # frequency-n Fourier component of the parity: |c| e^(i theta)
    se: float  # along its own direction
    se_t: float  # across it: the error of theta is se_t / |c|

    @property
    def z(self) -> float:
        """|c| in its errors: Rayleigh-distributed when there is no coherence."""
        return abs(self.c) / self.se if self.se > 0 else math.nan

    @property
    def shown(self) -> bool:
        return self.z > P.RAYLEIGH_5SIGMA


def coherence(step: Step, parity_counts: Sequence[dict[str, int]], e: int | None = None) -> Coherence:
    """|c| from the step's parity circuits; e = 0 or 1 keeps only the shots where E read e."""
    idx = [ROLES.index(r) for r in step.roles]
    n = len(step.roles)
    ps, vs, total = [], [], 0
    for counts in parity_counts:
        m = s = 0
        for k, v in counts.items():
            b = bits(k)
            if e is not None and b[E_BIT] != e:
                continue
            m += v
            s += v * (-1) ** sum(b[i] for i in idx)
        if m == 0:
            return Coherence(0, 0j, math.nan, math.nan)
        p = s / m
        ps.append(p)
        vs.append((1 - p * p) / m)
        total += m
    phis = P.phases(len(ps))
    c = sum(p * cmath.exp(-1j * n * phi) for p, phi in zip(ps, phis, strict=True)) / len(ps)
    th = cmath.phase(c)
    se = math.sqrt(sum(v * math.cos(n * phi + th) ** 2 for v, phi in zip(vs, phis, strict=True))) / len(ps)
    se_t = math.sqrt(sum(v * math.sin(n * phi + th) ** 2 for v, phi in zip(vs, phis, strict=True))) / len(ps)
    return Coherence(total, c, se, se_t)


@dataclass
class Result:
    step: Step
    pop: float  # weight of the two GHZ strings on the step's roles (Z basis)
    pop_se: float
    all: Coherence
    e0: Coherence  # shots with E = 0
    e1: Coherence  # shots with E = 1
    e_one: float  # share of shots with E = 1 in the parity circuits
    parity: list[float]

    @property
    def fidelity(self) -> float:
        return self.pop / 2 + abs(self.all.c)

    @property
    def fidelity_se(self) -> float:
        return math.hypot(self.pop_se / 2, self.all.se)

    @property
    def split(self) -> tuple[float, float]:
        """|c| kept by the two E halves together (shot-weighted) and its error."""
        n0, n1 = self.e0.shots, self.e1.shots
        if not n0 or not n1:
            return math.nan, math.nan
        return ((n0 * abs(self.e0.c) + n1 * abs(self.e1.c)) / (n0 + n1),
                math.hypot(n0 * self.e0.se, n1 * self.e1.se) / (n0 + n1))

    @property
    def dtheta(self) -> tuple[float, float]:
        """theta(E = 1) - theta(E = 0) in degrees (-180..180) and its error."""
        if not self.e0.c or not self.e1.c:
            return math.nan, math.nan
        d = math.degrees(cmath.phase(self.e1.c / self.e0.c))
        return d, math.degrees(math.hypot(self.e0.se_t / abs(self.e0.c), self.e1.se_t / abs(self.e1.c)))


def step_result(step: Step, z_counts: dict[str, int], parity_counts: Sequence[dict[str, int]]) -> Result:
    idx = [ROLES.index(r) for r in step.roles]
    shots = sum(z_counts.values())
    target = _target(step)
    hit = sum(v for k, v in z_counts.items() if tuple(bits(k)[i] for i in idx) in target) / shots
    n = sum(sum(c.values()) for c in parity_counts)
    ones = sum(v for c in parity_counts for k, v in c.items() if bits(k)[E_BIT]) / n
    allc = coherence(step, parity_counts)
    parity = []
    for c in parity_counts:
        m = sum(c.values())
        parity.append(sum(v * (-1) ** sum(bits(k)[i] for i in idx) for k, v in c.items()) / m)
    return Result(step, hit, math.sqrt(hit * (1 - hit) / shots), allc, coherence(step, parity_counts, 0),
                  coherence(step, parity_counts, 1), ones, parity)


def readout_flips(c0: dict[str, int], c1: dict[str, int]) -> list[tuple[float, float]]:
    n0, n1 = sum(c0.values()), sum(c1.values())
    return [(sum(v for k, v in c0.items() if bits(k)[i] == 1) / n0, sum(v for k, v in c1.items() if bits(k)[i] == 0) / n1)
            for i in range(len(ROLES))]


def e_verdict(env: Result) -> str:
    """Does E hide the coherence of `env` (a step with E in |+>), read by E's Z outcome?"""
    keep, keep_se = env.split
    a, a_se = abs(env.all.c), env.all.se
    if not (env.e0.shown and env.e1.shown):
        if env.all.shown:
            return "HALVES TOO WEAK TO READ: all shots show coherence, but at least one E half does not"
        return "NO COHERENCE GIVEN E: not shown in at least one E half, so reading E brings nothing back"
    lo, hi = (a - P.Z95 * a_se) / keep, (a + P.Z95 * a_se) / (keep - P.Z95 * keep_se)
    if a + P.Z95 * a_se < HIDE * (keep - P.Z95 * keep_se):
        return (f"E HIDES THE COHERENCE: all shots keep {a / keep:.2f} of what each E half keeps (below {HIDE}); "
                f"the halves' phases differ by {env.dtheta[0]:+.1f} deg")
    if a - P.Z95 * a_se >= KEEP * keep:
        return f"E DOES NOT HIDE IT: all shots keep {a / keep:.2f} of what each E half keeps (at least {KEEP})"
    return (f"PARTLY: all shots keep {a / keep:.2f} of what each E half keeps, one-sided 95% bounds [{lo:.2f}, "
            f"{hi:.2f}]: neither below {HIDE} nor at least {KEEP}")


def time_verdict(base: Result, idle: Result) -> str:
    a, b = abs(base.all.c), abs(idle.all.c)
    if not base.all.shown:
        return "CANNOT: no coherence shown before the idle"
    if not idle.all.shown:
        if b + P.Z95 * idle.all.se < TIME_KILL * (a - P.Z95 * base.all.se):
            return "TIME KILLS: 1.6 us of idle removes the coherence"
        return "CANNOT: not shown after the idle, but too weak before it to tell a loss from noise"
    r = b / a
    se = r * math.hypot(idle.all.se / b, base.all.se / a)
    lo, hi = r - Z_TWO * se, r + Z_TWO * se
    return (f"{'TIME HURTS' if hi < 1 else 'NO LOSS SHOWN'}: 1.6 us of idle keeps {r:.2f} of |c|, 95% "
            f"[{lo:.2f}, {hi:.2f}]")


def chain_verdict(res: dict[str, Result]) -> str:
    shown = {s: res[s].all.shown for s in CHAIN}
    if not shown["2"]:
        return "Chain: even Q,F show no coherence: check the readout and Q, F first; no reading about the steps"
    lost = next((s for s in CHAIN if not shown[s]), None)
    if lost is None:
        return "Chain: coherence shown at every step 2..6 with E untouched"
    after = CHAIN[CHAIN.index(lost) + 1:]
    if any(shown[s] for s in after):
        return (f"Chain: not monotone: lost at {lost} but shown again at "
                + ", ".join(s for s in after if shown[s]) + ": no single break")
    prev = CHAIN[CHAIN.index(lost) - 1]
    return (f"Chain: coherence holds through {prev} and is lost at {lost} ({STEPS[lost].adds}): |c| "
            f"{abs(res[prev].all.c):.4f} -> {abs(res[lost].all.c):.4f}")


def reading(res: dict[str, Result], e: dict[str, str]) -> str:
    """Where the coherent phone's coherence goes, from the rules above."""
    ph, pn = res["phone"], res["phone-n"]
    if not res["2"].all.shown:
        return "Reading: none: even Q,F show no coherence (see the chain)"
    if ph.all.shown:
        return ("Reading: the coherent phone shows coherence this time (on 2026-12-10 it did not); E: "
                + e["phone"].split(":")[0])
    with_n = "with E untouched the phone keeps it" if pn.all.shown else "with E untouched it is not shown"
    if e["phone"].startswith("E HIDES"):
        return ("Reading: the phone's coherence is not destroyed but hidden in E: split by E's Z outcome, each half "
                f"keeps it; {with_n}")
    if e["phone"].startswith("PARTLY"):
        return ("Reading: split by E's Z outcome each half shows coherence, but all shots keep too much of it to call "
                f"it hidden (PARTLY); {with_n}")
    if pn.all.shown:
        return "Reading: with E untouched the phone keeps coherence; with E in |+> it is lost and reading E does not bring it back"
    if not res["6"].all.shown:
        return "Reading: the coherence is lost before Wigner, while the six-qubit state is built with E untouched (see the chain)"
    return "Reading: the six-qubit state keeps coherence with E untouched, and Wigner's gates (with E untouched) lose it"


def mechanism(e: dict[str, str]) -> str:
    """If E hides the phone's coherence: E's own phase before CX(Q,E), or a coupling of E after it?"""
    if not e["phone"].startswith(("E HIDES", "PARTLY")):
        return "Mechanism: CANNOT: E does not hide the phone's coherence"
    late = e["phone-l"]
    if late.startswith("E DOES NOT HIDE IT"):
        return ("Mechanism: E'S OWN PHASE BEFORE CX(Q,E): put in |+> just before CX(Q,E) (phone-l), E no longer hides "
                "the coherence")
    if late.startswith("E HIDES"):
        return ("Mechanism: A COUPLING OF E AFTER CX(Q,E): E hides the coherence even when put in |+> just before "
                "CX(Q,E) (phone-l)")
    if late.startswith("PARTLY"):
        return ("Mechanism: MIXED OR UNDECIDED: phone-l is PARTLY: a coupling of E after CX(Q,E) takes part, E's own "
                "phase may add to it, or phone-l is too weak to tell")
    return "Mechanism: UNRESOLVED: phone-l " + late.split(":")[0]


def parity_acf(step: Step, shots: Sequence[np.ndarray], lag: int = 1) -> tuple[float, float]:
    """Lag-`lag` autocorrelation of the step's per-shot parity in its phase circuits, mean over them, and its error."""
    idx = [ROLES.index(r) for r in step.roles]
    vals, n = [], 0
    for s in shots:
        x = 1.0 - 2.0 * (s[:, idx].sum(axis=1) % 2)
        y = x - x.mean()
        v = float((y * y).mean())
        if v > 0:
            vals.append(float((y[lag:] * y[:-lag]).mean()) / v)
            n += y.size
    return (float(np.mean(vals)), 1 / math.sqrt(n)) if vals else (math.nan, math.nan)


def analyze_counts(counts: Sequence[dict[str, int]], j: int = P.PHASES,
                   shots: Sequence[np.ndarray] | None = None) -> tuple[dict[str, Result], list[str], dict]:
    """counts (and optionally per-shot bits, shots x 7) in the order of plan()."""
    per = 1 + j
    if len(counts) != len(STEPS) * per + 2:
        raise ValueError(f"expected {len(STEPS) * per + 2} circuits, got {len(counts)}")
    res = {name: step_result(STEPS[name], counts[i * per], counts[i * per + 1: (i + 1) * per])
           for i, name in enumerate(STEPS)}
    flips = readout_flips(counts[-2], counts[-1])
    lines = ["Coherence ladder: GHZ coherence |c| on each step's roles (frequency-n parity component), all shots and "
             "split by E's Z outcome; fidelity with the closest GHZ state = pop/2 + |c|"]
    metrics: dict = {"steps": {}, "rules": rules()}
    for i, name in enumerate(STEPS):
        r = res[name]
        s = r.step
        line = (f"  {name:7s} {len(s.roles)} roles: |c| {abs(r.all.c):.4f} +- {r.all.se:.4f} ({r.all.z:.1f} errors), "
                f"theta {math.degrees(cmath.phase(r.all.c)):+.1f} deg, pop {r.pop:.4f}, fidelity {r.fidelity:.4f} "
                f">= {r.fidelity - P.Z95 * r.fidelity_se:.4f} (95%)")
        if s.env:
            keep, keep_se = r.split
            d, d_se = r.dtheta
            line += (f"; E=0 |c| {abs(r.e0.c):.4f} ({r.e0.z:.1f}), E=1 {abs(r.e1.c):.4f} ({r.e1.z:.1f}), halves "
                     f"{keep:.4f} +- {keep_se:.4f}, theta(E=1) - theta(E=0) {d:+.1f} +- {d_se:.1f} deg, "
                     f"P(E=1) {r.e_one:.3f}")
        lines.append(line + f"   [{s.adds}]")
        m = {"roles": list(s.roles), "coherence_abs": abs(r.all.c), "coherence_se": r.all.se, "coherence_z": r.all.z,
             "coherence_phase_deg": math.degrees(cmath.phase(r.all.c)), "pop": r.pop, "pop_se": r.pop_se,
             "fidelity": r.fidelity, "fidelity_se": r.fidelity_se, "parity": r.parity, "e_one": r.e_one}
        if s.env:
            m |= {"e0_abs": abs(r.e0.c), "e0_se": r.e0.se, "e1_abs": abs(r.e1.c), "e1_se": r.e1.se,
                  "halves": r.split[0], "halves_se": r.split[1], "dtheta_deg": r.dtheta[0], "dtheta_se": r.dtheta[1]}
        if shots is not None:
            a, a_se = parity_acf(s, shots[i * per + 1: (i + 1) * per])
            m["parity_acf1"], m["parity_acf1_se"] = a, a_se
        metrics["steps"][name] = m
    lines.append("Readout, P(1|0) / P(0|1): " + ", ".join(
        f"{r} {a:.3f}/{b:.3f}" for r, (a, b) in zip(ROLES, flips, strict=True)))
    metrics["readout"] = {r: {"0to1": a, "1to0": b} for r, (a, b) in zip(ROLES, flips, strict=True)}
    lines.append("Shown (|c| > " + f"{P.RAYLEIGH_5SIGMA} errors): "
                 + ", ".join(f"{s} {'yes' if res[s].all.shown else 'no'}" for s in STEPS))
    lines.append(chain_verdict(res))
    lines.append("  (descriptive) along the chain, |c| change in errors of the difference: " + ", ".join(
        f"{a}->{b} {(abs(res[b].all.c) - abs(res[a].all.c)) / math.hypot(res[a].all.se, res[b].all.se):+.1f}"
        for a, b in zip(CHAIN, CHAIN[1:])))
    e = {}
    for base, env in E_PAIRS:
        e[env] = e_verdict(res[env])
        lines.append(f"E, {base} -> {env}: |c| {abs(res[base].all.c):.4f} -> {abs(res[env].all.c):.4f}: {e[env]}")
    lines.append("  (descriptive) theta(E=1) - theta(E=0): " + ", ".join(
        f"{s} {res[s].dtheta[0]:+.1f} +- {res[s].dtheta[1]:.1f}" for s in ("3e", "3ew", "6e", "phone", "phone-l"))
        + " deg (after Wigner the branches swap, so the same cause flips the sign)")
    t = {}
    for base, idle in TIME_PAIRS:
        t[idle] = time_verdict(res[base], res[idle])
        lines.append(f"Time, {base} -> {idle}: {t[idle]}")
    d0, d1 = res["3e"].dtheta, res["3ew"].dtheta
    if not (math.isnan(d0[0]) or math.isnan(d1[0])):
        dd = (d1[0] - d0[0] + 180) % 360 - 180
        lines.append(f"  (descriptive) theta(E=1) - theta(E=0) moves by {dd:+.1f} +- {math.hypot(d0[1], d1[1]):.1f} deg "
                     f"over 1.6 us of idle (3e -> 3ew)")
    lines.append(reading(res, e))
    lines.append(mechanism(e))
    if shots is not None:
        lines.append("Per-shot parity, lag-1 autocorrelation in the phase circuits (descriptive; a phase that wanders "
                     "slower than a shot would show here): " + ", ".join(
                         f"{s} {metrics['steps'][s]['parity_acf1']:+.4f}" for s in STEPS)
                     + f" (each +- {metrics['steps']['2']['parity_acf1_se']:.4f})")
    metrics["verdicts"] = {"chain": chain_verdict(res), "e": e, "time": t, "reading": reading(res, e),
                           "mechanism": mechanism(e)}
    return res, lines, metrics
