"""Test of Kalai's fully depolarizing noise conjecture (FDNC) on a cloud QPU.

Kalai (arXiv:2609.33508) conjectures that the noise on entangled physical qubits always contains a joint
fully depolarizing part D_AB(rho) = I/4 (x) Tr_AB(rho) whose weight is comparable to a two-qubit gate
error t. The sharp case is a pair that never interacted directly: the standard picture of independent
faults gives such a pair a joint part of order t^2, the conjecture gives order t.

Mediated CNOT (A-M and M-B coupled, A-B not):

    CX(A,M); CX(M,B); measure M in X   =   CNOT(A->B) up to Z_A^m

Witness. A starts in a Z eigenstate and the target in an X eigenstate; both are fixed points of the
CNOT, so after k rounds Z_A and X_target must keep their signs. No single fault anywhere in a mediated
round flips both outcomes (single_fault_signature), so independent faults leave the two outcomes
uncorrelated, while a joint depolarizing part of weight lam per round gives

    <z x> (1 - lam)^k = <z> <x>.

Preparation and readout errors on A and the target cancel in that ratio; the k = 0 baseline and the
slope over k remove what is left. The Z_A^m frame never touches Z_A or X_B, so the witness needs no
feed-forward and works on backends without it (Quantum Inspire Tuna).

Variants:
    mediated  CNOT A->B through M: the case the conjecture is about
    direct    CNOT on the coupled pair A->M: scale of an ordinary two-qubit gate
    spam      no gates: preparation/readout baseline of A, M and B
"""

from __future__ import annotations

import base64
import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

VARIANTS = ("mediated", "direct")
SIGNS = tuple(itertools.product((0, 1), repeat=2))
Z95 = 1.959964  # two-sided 95%
Z95_ONE = 1.644854  # one-sided 95%

# Op kinds: ("x", q) ("h", q) ("cx", c, t) ("mid", q, bit) mid-circuit X measurement
#           ("mz", q, bit) ("mx", q, bit) final Z / X measurement ("reset", q) ("barrier", *qs)
#           ("joint", a, b) conjectured joint depolarizing part: simulation only, no-op on hardware
Op = tuple


@dataclass(frozen=True)
class Setting:
    variant: str  # "mediated" | "direct" | "spam"
    rounds: int
    sa: int  # A prepared in |sa>: Z_A eigenvalue (-1)^sa
    sb: int  # target prepared in |+> or |->: X eigenvalue (-1)^sb

    @property
    def name(self) -> str:
        return f"fdnc-{self.variant}-k{self.rounds}-{'01'[self.sa]}{'+-'[self.sb]}"

    @property
    def n_mid(self) -> int:
        return self.rounds if self.variant == "mediated" else 0

    @property
    def n_clbits(self) -> int:
        return 3 if self.variant == "spam" else self.n_mid + 2


def plan(rounds: Iterable[int] = (1, 2, 4), variants: Iterable[str] = VARIANTS) -> list[Setting]:
    rounds, variants = sorted(set(rounds)), list(dict.fromkeys(variants))
    if not rounds or min(rounds) < 1:
        raise ValueError("rounds must be >= 1 (k = 0 is the spam baseline, always included)")
    bad = [v for v in variants if v not in VARIANTS]
    if bad or not variants:
        raise ValueError(f"variants must be among {VARIANTS}, got {bad or variants}")
    out = [Setting("spam", 0, sa, sb) for sa, sb in SIGNS]
    for v in variants:
        for k in rounds:
            out += [Setting(v, k, sa, sb) for sa, sb in SIGNS]
    return out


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

    tgt = m if s.variant == "direct" else b
    if s.sa:
        o.append(("x", a))
    if s.sb:
        o.append(("x", tgt))
    o += [("h", tgt), ("barrier", a, m, b)]
    for i in range(s.rounds):
        if s.variant == "mediated":
            o += [("cx", a, m), ("cx", m, b), ("mid", m, i), ("joint", a, b)]
            if i < s.rounds - 1:
                o.append(("reset", m))
        else:
            o += [("cx", a, m), ("joint", a, m)]
        # Barriers keep the transpiler from deleting gates that are logically idle on these inputs
        # (e.g. a CZ right before Z measurements): we want their physical noise, not their logic.
        o.append(("barrier", a, m, b))
    return o + [("mz", a, s.n_mid), ("mx", tgt, s.n_mid + 1)]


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
        elif kind == "mz":
            qc.measure(args[0], args[1])
        elif kind == "reset":
            qc.reset(args[0])
        elif kind == "barrier":
            qc.barrier(*args)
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
    prep: float = 0.0  # X flip after initialisation and reset
    idle: float = 0.0  # DEPOLARIZE1 on the other qubits while M is measured mid-circuit
    joint: float = 0.0  # weight of the conjectured joint depolarizing part after every round


def to_stim(ops: Sequence[Op], noise: Noise, active: Sequence[int]):
    import stim

    def add(name, targets, p=None):
        if p is None:
            c.append(name, list(targets))
        elif p > 0:
            c.append(name, list(targets), p)

    c = stim.Circuit()
    add("X_ERROR", active, noise.prep)
    for op in ops:
        kind, args = op[0], op[1:]
        if kind in ("x", "h"):
            add(kind.upper(), args)
            add("DEPOLARIZE1", args, noise.p1)
        elif kind == "cx":
            add("CX", args)
            add("DEPOLARIZE2", args, noise.p2)
        elif kind == "mid":
            c.append("MX", [args[0]], noise.readout)
            add("DEPOLARIZE1", [q for q in active if q != args[0]], noise.idle)
        elif kind == "mx":
            c.append("MX", [args[0]], noise.readout)
        elif kind == "mz":
            c.append("M", [args[0]], noise.readout)
        elif kind == "reset":
            add("R", args)
            add("X_ERROR", args, noise.prep)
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


# ---------------------------------------------------------------- per-shot data

def bits_from_strings(strings: Sequence[str], n_clbits: int) -> np.ndarray:
    """Qiskit memory strings (classical bit 0 rightmost) -> bool array, column i = classical bit i."""
    if not strings:
        raise ValueError("no per-shot data")
    raw = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
    if raw.size != len(strings) * n_clbits:
        raise ValueError(f"expected {n_clbits}-bit strings, got e.g. {strings[0]!r}")
    return (raw.reshape(len(strings), n_clbits)[:, ::-1] - ord("0")).astype(bool)


def pack(bits: np.ndarray) -> dict:
    return {"shots": int(bits.shape[0]), "clbits": int(bits.shape[1]),
            "bits_b64": base64.b64encode(np.packbits(bits.reshape(-1))).decode("ascii")}


def unpack(d: dict) -> np.ndarray:
    flat = np.unpackbits(np.frombuffer(base64.b64decode(d["bits_b64"]), dtype=np.uint8),
                         count=d["shots"] * d["clbits"])
    return flat.reshape(d["shots"], d["clbits"]).astype(bool)


# ---------------------------------------------------------------- analysis

@dataclass
class Group:
    """Sign-corrected outcomes z (Z_A) and x (X_target) pooled over the four preparations; ideal 1."""

    n: int
    z: float
    x: float
    zx: float
    cov: float  # covariance of z and x inside time windows (slow drift does not enter)
    cov_se: float
    flip_a: float
    flip_t: float
    flip_both: float
    flip_a_max: float  # worst preparation
    flip_t_max: float

    def mean_se(self, v: float) -> float:
        return math.sqrt(max(1.0 - v * v, 1e-12) / self.n)

    @property
    def lam(self) -> float:
        return self.cov / self.zx

    @property
    def lam_se(self) -> float:
        return self.cov_se / abs(self.zx)


def _group(parts: Sequence[tuple[np.ndarray, np.ndarray]], window: int) -> Group:
    zs, xs, cov_num, var_num, weight = [], [], 0.0, 0.0, 0
    fa, ft = [], []
    for z, x in parts:
        zs.append(z)
        xs.append(x)
        fa.append(float(np.mean(z < 0)))
        ft.append(float(np.mean(x < 0)))
        for zw, xw in zip(np.array_split(z, max(1, len(z) // window)), np.array_split(x, max(1, len(x) // window))):
            n = len(zw)
            if n < 2:
                continue
            d = (zw - zw.mean()) * (xw - xw.mean())
            c = float(d.mean()) * n / (n - 1)
            cov_num += n * c
            var_num += n * n * max(float(np.mean(d * d)) - c * c, 0.0) / n
            weight += n
    z, x = np.concatenate(zs), np.concatenate(xs)
    return Group(
        n=len(z), z=float(z.mean()), x=float(x.mean()), zx=float((z * x).mean()),
        cov=cov_num / weight, cov_se=math.sqrt(var_num) / weight,
        flip_a=float(np.mean(z < 0)), flip_t=float(np.mean(x < 0)), flip_both=float(np.mean((z < 0) & (x < 0))),
        flip_a_max=max(fa), flip_t_max=max(ft),
    )


def _zx(s: Setting, bits: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
    if s.variant == "spam":
        a_col, t_col = 0, (1 if target == "M" else 2)
    else:
        a_col, t_col = s.n_mid, s.n_mid + 1
    z = (1 - 2 * bits[:, a_col].astype(np.int8)) * (1 - 2 * s.sa)
    x = (1 - 2 * bits[:, t_col].astype(np.int8)) * (1 - 2 * s.sb)
    return z.astype(np.float64), x.astype(np.float64)


def _wls(ks: Sequence[float], ys: Sequence[float], ses: Sequence[float]) -> tuple[float, float]:
    """Weighted least-squares slope of y over k and its standard error."""
    k, y = np.asarray(ks, float), np.asarray(ys, float)
    w = 1.0 / np.square(np.maximum(np.asarray(ses, float), 1e-9))
    kb, yb = (w * k).sum() / w.sum(), (w * y).sum() / w.sum()
    sxx = float((w * (k - kb) ** 2).sum())
    return float((w * (k - kb) * (y - yb)).sum() / sxx), math.sqrt(1.0 / sxx)


@dataclass
class Variant:
    name: str
    target: str
    groups: dict[int, Group]  # rounds -> stats; 0 = spam baseline of the same two qubits
    lam: float = 0.0  # joint depolarizing weight per round (covariance witness)
    lam_se: float = 0.0
    f: dict = field(default_factory=dict)  # per-round Pauli fidelities of Z_A, X_t, Z_A X_t
    p_detect: float = 0.0  # per-round probability that an error flips Z_A or X_t (<= total gate error)
    q_both: float = 0.0  # per-round probability that it flips both
    w_strict: float | None = None  # model-light 95% bound on the joint weight from k = 1


def _variant(name: str, target: str, groups: dict[int, Group]) -> Variant:
    v = Variant(name, target, groups)
    ks = sorted(groups)
    ys, ses = [], []
    for k in ks:
        g = groups[k]
        lam = min(g.lam, 0.999)
        ys.append(-math.log1p(-lam))
        ses.append(g.lam_se / (1 - lam))
    mu, mu_se = _wls(ks, ys, ses)
    v.lam, v.lam_se = -math.expm1(-mu), math.exp(-mu) * mu_se

    for key in ("z", "x", "zx"):
        means = [max(getattr(groups[k], key), 1e-6) for k in ks]
        slope, _ = _wls(ks, [math.log(m) for m in means],
                        [groups[k].mean_se(m) / m for k, m in zip(ks, means)])
        v.f[key] = math.exp(slope)
    fa, ft, fat = v.f["z"], v.f["x"], v.f["zx"]
    v.p_detect = 1 - (1 + fa + ft + fat) / 4
    v.q_both = (1 - fa - ft + fat) / 4

    if 1 in groups:
        g1, g0 = groups[1], groups[0]
        q_hi = g1.flip_both + Z95_ONE * math.sqrt(max(g1.flip_both * (1 - g1.flip_both), 1e-12) / g1.n)
        v.w_strict = 4 * q_hi / ((1 - g0.flip_a_max) * (1 - g0.flip_t_max))
    return v


@dataclass
class Result:
    lines: list[str]
    metrics: dict


def analyze(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
            window: int = 4096) -> Result:
    if len(settings) != len(bits):
        raise ValueError(f"{len(settings)} settings but {len(bits)} results")
    a, m, b = triple
    by: dict[tuple[str, int], list[tuple[Setting, np.ndarray]]] = {}
    for s, arr in zip(settings, bits):
        if arr.ndim != 2 or arr.shape[1] != s.n_clbits:
            raise ValueError(f"{s.name}: expected {s.n_clbits} classical bits, got shape {arr.shape}")
        by.setdefault((s.variant, s.rounds), []).append((s, arr))

    variants: dict[str, Variant] = {}
    for name, target in (("direct", "M"), ("mediated", "B")):
        rounds = sorted(k for (vn, k) in by if vn == name)
        if not rounds:
            continue
        groups = {k: _group([_zx(s, arr, target) for s, arr in by[(name, k)]], window) for k in rounds}
        groups[0] = _group([_zx(s, arr, target) for s, arr in by[("spam", 0)]], window)
        variants[name] = _variant(name, target, groups)

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "lam = joint fully depolarizing weight per round from the z/x covariance witness (95% CI)."]
    warn = []
    base = variants.get("mediated") or variants.get("direct")
    if base is not None:
        spam = base.groups[0]
        lines.append(f"Baseline, no gates: Z_A flipped in {spam.flip_a:.2%} of shots, "
                     f"X_{base.target} in {spam.flip_t:.2%}.")
        if spam.z < 0.5 or spam.x < 0.5:
            warn.append("WARNING: baseline outcomes barely match the prepared states: check bit order and "
                        "single-qubit rotation signs on this backend before trusting anything below.")

    metrics: dict = {"triple": [a, m, b], "window": window}
    for name, v in variants.items():
        ks = ", ".join(f"k={k}: {v.groups[k].lam:+.4f}" for k in sorted(v.groups))
        what = "CNOT A->M directly" if name == "direct" else "CNOT A->B through M"
        lines.append(f"{name:8s} {what}:  lam = {v.lam:+.4f} +- {Z95 * v.lam_se:.4f}   "
                     f"error per round >= {v.p_detect:.3f}   [{ks}]")
        metrics[name] = {
            "lam": v.lam, "lam_se": v.lam_se, "p_detect": v.p_detect, "q_both": v.q_both,
            "w_markov": 4 * v.q_both, "w_strict": v.w_strict, "fidelities": v.f,
            "groups": {str(k): g.__dict__ for k, g in sorted(v.groups.items())},
        }

    med, dire = variants.get("mediated"), variants.get("direct")
    if med is not None:
        lines.append(f"Mediated pair, both outcomes flipped per round: {med.q_both:.4f}  ->  joint weight "
                     f"w <= {4 * med.q_both:.4f} (Markovian noise)"
                     + (f", w <= {med.w_strict:.4f} (95%, no noise model)" if med.w_strict is not None else ""))
    if med is not None and dire is not None and dire.p_detect > 0:
        t = dire.p_detect
        c, c_hi = med.lam / t, (med.lam + Z95 * med.lam_se) / t
        metrics["c"], metrics["c_upper95"], metrics["t_direct"] = c, c_hi, t
        lines.append(f"Kalai: lam(mediated) comparable to the gate error t >= {t:.3f}, i.e. c = lam/t of order 1. "
                     f"Independent faults: lam ~ 0 (order t^2).")
        sig = med.lam / med.lam_se if med.lam_se > 0 else 0.0
        metrics["lam_sigma"] = sig
        if sig >= 5:
            lines.append(f"Measured c = {c:.3f} ({sig:.1f} sigma): correlated excess on a pair that never interacted. "
                         "Before any claim: rerun, other triples, control circuits, another backend.")
        elif sig >= 3:
            lines.append(f"Measured c = {c:.3f} ({sig:.1f} sigma): a hint, not a result; replicate before reading it.")
        else:
            lines.append(f"Measured c = {c:+.3f} ({sig:+.1f} sigma); 95% upper bound c < {c_hi:.3f}: "
                         "no joint depolarizing part beyond independent noise on this pair.")
    return Result(warn + lines, metrics)


def analyze_strings(settings: Sequence[Setting], strings: Sequence[Sequence[str]], triple: Sequence[int],
                    window: int = 4096) -> Result:
    return analyze(settings, [bits_from_strings(st, s.n_clbits) for s, st in zip(settings, strings)],
                   triple, window)
