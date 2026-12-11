"""Step 3: what must not get through (a whisper to the past, through entanglement) and the hearing map."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qiskit import QuantumCircuit

from qlab.whisper.core import FAR, NEAR, RECEIVERS, Vector
from qlab.whisper.helpers import _bitk, _circ_median, _exp, _wrap

# ---------------------------------------------------------------- step 3: what must not get through, and the map

ALL = tuple(range(9))  # Tuna-9
BELL_HELPER, BELL_FAR_END = 1, 0  # q3 -- q1 -- q0: q3 and q0 are not coupled
PAST_SENDERS = {"none": None, "q3": NEAR}
BASES3 = {"x": 0.0, "y": 90.0, "z": None}
CONTROL_SIGMA = 5.0
PAST_NORM = 5.36  # two components: sqrt((dx/sx)^2 + (dy/sy)^2) above this is as rare as one component above 5 sigma
PAST_MIN = 0.1  # and the vector must move by more than this: a real future signal like the whisper turn moves it ~1.8
CONTROLS_BATCH = 4  # batches of 4 circuits: every compared pair (x/y, bit 0/1, ABBA) stays inside one batch
SPECIFIC_DEG = 15.0  # a pair is specific if its turn is off the receiver's median by more than this and CONTROL_SIGMA
DRIFT_DEG = 7.5  # receivers whose reference drifts more than this over the map are not judged


def _basis(angle: float) -> str:
    return "x" if angle == 0 else "y"


def hearing_circuit(sender: int | None, angle: float, tag: str = "") -> QuantumCircuit:
    """Every other qubit in |+>, the sender measured mid-circuit (bit 9), every other qubit read at `angle` (bit q)."""
    name = f"whisper-map-{'none' if sender is None else f'q{sender}'}-{_basis(angle)}" + (f"-{tag}" if tag else "")
    qc = QuantumCircuit(len(ALL), len(ALL) + 1, name=name)
    rx = [q for q in ALL if q != sender]
    for q in rx:
        qc.h(q)
    qc.barrier()
    if sender is not None:
        qc.measure(sender, len(ALL))
    qc.barrier()
    for q in rx:
        qc.rz(-math.radians(angle), q)
        qc.h(q)
    qc.barrier()  # every readout rotation before any final measurement (QI runs single-qubit gates late)
    for q in rx:
        qc.measure(q, q)
    return qc


def past_circuit(sender: int | None, angle: float, copy: int = 1) -> QuantumCircuit:
    """The receivers are read first; only then is the sender measured (bit 0) or nothing happens."""
    qc = QuantumCircuit(len(ALL), 1 + len(RECEIVERS),
                        name=f"whisper-past-{'none' if sender is None else f'q{sender}'}-{_basis(angle)}-{copy}")
    for r in RECEIVERS:
        qc.h(r)
    qc.barrier()
    for i, r in enumerate(RECEIVERS):
        qc.rz(-math.radians(angle), r)
        qc.h(r)
        qc.measure(r, 1 + i)
    qc.barrier()
    if sender is not None:
        qc.measure(sender, 0)
    return qc


def entangled_circuit(bit: int, basis: str) -> QuantumCircuit:
    """q3 and q0 in a Bell pair through q1 (which returns to |0>); the sender measures q3 (bit 1) or q5 (bit 0) into bit 0;
    q0 read in X, Y or Z into bit 1; q1 read into bit 2 (should be 0)."""
    qc = QuantumCircuit(len(ALL), 3, name=f"whisper-bell-{bit}-{basis}")
    qc.h(NEAR)
    qc.barrier()
    qc.cx(NEAR, BELL_HELPER)
    qc.barrier()
    qc.cx(BELL_HELPER, BELL_FAR_END)
    qc.barrier()
    qc.cx(NEAR, BELL_HELPER)
    qc.barrier()
    qc.measure(NEAR if bit else FAR, 0)
    qc.barrier()
    if BASES3[basis] is not None:
        qc.rz(-math.radians(BASES3[basis]), BELL_FAR_END)
        qc.h(BELL_FAR_END)
    qc.measure(BELL_FAR_END, 1)
    qc.measure(BELL_HELPER, 2)
    return qc


MAP_ROWS = ("start", *ALL, "end")  # the map in time order: reference, each sender, reference again


def controls_plan() -> list[QuantumCircuit]:
    """Past first (its four circuits side by side, the pair to compare adjacent), then the map between two references,
    then the Bell pair (bit 0 and bit 1 adjacent in each basis): drift between compared circuits stays small."""
    past = [past_circuit(s, a, c) for a in (0.0, 90.0)
            for s, c in ((None, 1), (NEAR, 1), (NEAR, 2), (None, 2))]  # ABBA: a linear drift cancels
    hear = [hearing_circuit(None if row in ("start", "end") else row, a, row if row in ("start", "end") else "")
            for row in MAP_ROWS for a in (0.0, 90.0)]
    bell = [entangled_circuit(b, basis) for basis in BASES3 for b in (0, 1)]
    return past + hear + bell


def analyze_controls(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    """counts in the order of controls_plan()."""
    n_past, n_map, n_bell = 8, 2 * len(MAP_ROWS), 2 * len(BASES3)
    if len(counts) != n_past + n_map + n_bell:
        raise ValueError(f"expected {n_past + n_map + n_bell} circuits, got {len(counts)}")
    past, hear, bell = counts[:n_past], counts[n_past:n_past + n_map], counts[n_past + n_map:]
    lines: list[str] = []
    metrics: dict = {}

    lines.append("To the past: receivers read BEFORE the sender acts (q3 measured afterwards, or nothing; ABBA order)")
    metrics["past"] = {}
    width = 1 + len(RECEIVERS)
    for i, r in enumerate(RECEIVERS):
        comp = []
        for b in (0, 4):  # x then y: none, q3, q3, none
            (n1, s1), (q1_, t1), (q2_, t2), (n2, s2) = (_exp(c, 1 + i, width) for c in past[b:b + 4])
            comp.append(((q1_ + q2_) / 2 - (n1 + n2) / 2,
                         max(math.sqrt(s1 ** 2 + t1 ** 2 + t2 ** 2 + s2 ** 2) / 2, 1e-6)))
        (dx, sx), (dy, sy) = comp
        z, d = math.hypot(dx / sx, dy / sy), math.hypot(dx, dy)
        if r == RECEIVERS[0]:
            verdict = ("signal from the future NOT seen" if z <= PAST_NORM or d <= PAST_MIN
                       else "DIFFERENCE: check the server's ordering first")
        else:
            verdict = "descriptive (the rule judges q1; q6 drifts between circuits)"
        lines.append(f"  q{r}: q3 measured later minus nothing later: dX {dx:+.4f} +- {sx:.4f}, dY {dy:+.4f} +- {sy:.4f}, "
                     f"norm {z:.1f}, |d| {d:.4f} (rule: norm > {PAST_NORM} and |d| > {PAST_MIN}): {verdict}")
        metrics["past"][f"q{r}"] = {"dx": dx, "dy": dy, "dx_se": sx, "dy_se": sy, "norm": z, "d": d}

    w = len(ALL) + 1
    vec: dict[tuple[object, int], Vector] = {}
    for i, row in enumerate(MAP_ROWS):
        cx, cy = hear[2 * i], hear[2 * i + 1]
        for q in ALL:
            if q != row:
                (x, xs), (y, ys) = _exp(cx, q, w), _exp(cy, q, w)
                vec[(row, q)] = Vector(x, y, xs, ys)
    metrics["qubits"] = {}
    for q in ALL:
        a0, a1 = vec[("start", q)], vec[("end", q)]
        metrics["qubits"][f"q{q}"] = {"phase_deg": a0.angle, "length": a0.length,
                                      "drift_deg": _wrap(a1.angle - a0.angle), "drift_se": math.hypot(a0.angle_se,
                                                                                                    a1.angle_se)}

    def turn(s: int, q: int) -> tuple[float, float]:
        """Turn of q while s is measured, against the reference interpolated in time between start and end."""
        f = MAP_ROWS.index(s) / (len(MAP_ROWS) - 1)
        a0, a1 = vec[("start", q)], vec[("end", q)]
        ref = a0.angle + f * _wrap(a1.angle - a0.angle)
        return _wrap(vec[(s, q)].angle - ref), math.hypot(vec[(s, q)].angle_se, (1 - f) * a0.angle_se, f * a1.angle_se)

    lines.append("Hearing map: turn of each qubit (column) while another (row) is measured mid-circuit, against no "
                 "measurement (reference interpolated between the start and the end of the map); all others in |+>")
    lines.append("           " + "".join(f"{f'q{q}':>8s}" for q in ALL))
    metrics["map"] = {}
    for s in ALL:
        row = []
        for q in ALL:
            if q == s:
                row.append(f"{'--':>8s}")
                continue
            t, se = turn(s, q)
            metrics["map"][f"q{s}->q{q}"] = {"turn_deg": t, "turn_se": se, "length": vec[(s, q)].length}
            row.append(f"{t:+8.1f}")
        lines.append(f"  meas q{s}  " + "".join(row))
    lines.append("  reference drift over the map: " + ", ".join(
        f"q{q} {metrics['qubits'][f'q{q}']['drift_deg']:+.1f}" for q in ALL))
    specific, drifting = [], []
    for q in ALL:
        turns = [(turn(s, q), s) for s in ALL if s != q]
        med, spread = _circ_median([t for (t, _), _ in turns])
        metrics["qubits"][f"q{q}"]["median_turn_deg"] = med
        metrics["qubits"][f"q{q}"]["spread_deg"] = spread
        if abs(metrics["qubits"][f"q{q}"]["drift_deg"]) > DRIFT_DEG:
            drifting.append(f"q{q}")
            continue
        for (t, se), s in turns:
            dev = _wrap(t - med)
            if abs(dev) > SPECIFIC_DEG and abs(dev) > CONTROL_SIGMA * se:
                specific.append(f"q{s}->q{q} {dev:+.1f} deg")
    lines.append("  common turn per qubit (median over who is measured): " + ", ".join(
        f"q{q} {metrics['qubits'][f'q{q}']['median_turn_deg']:+.1f}" for q in ALL))
    lines.append(f"  specific (off the median by > {SPECIFIC_DEG:g} deg and > {CONTROL_SIGMA:g} errors): "
                 + (", ".join(specific) or "none")
                 + (f"; not judged, reference drifted > {DRIFT_DEG:g} deg: {', '.join(drifting)}" if drifting else ""))
    metrics["specific"], metrics["drifting"] = specific, drifting

    lines.append("Through entanglement: q0 in a Bell pair with q3 (not coupled to it); q3 (bit 1) or q5 (bit 0) measured")
    metrics["bell"] = {}
    for i, basis in enumerate(BASES3):
        c0, c1 = bell[2 * i], bell[2 * i + 1]
        (e0, s0), (e1, s1) = _exp(c0, 1, 3), _exp(c1, 1, 3)
        se = math.hypot(s0, s1)
        z = abs(e1 - e0) / se
        lines.append(f"  q0 <{basis.upper()}>: bit 0 {e0:+.4f}, bit 1 {e1:+.4f}, difference {e1 - e0:+.4f} +- {se:.4f} "
                     f"({z:.1f} errors): " + ("no signal" if z <= CONTROL_SIGMA else "DIFFERENCE"))
        metrics["bell"][basis] = {"bit0": e0, "bit1": e1, "diff": e1 - e0, "se": se, "sigma": z}
    cz = bell[2 * list(BASES3).index("z") + 1]
    n = sum(cz.values())
    agree = sum(v for k, v in cz.items() if _bitk(k, 0, 3) == _bitk(k, 1, 3)) / n
    helper = sum(v for k, v in cz.items() if _bitk(k, 2, 3) == 0) / n
    lines.append(f"  compared with q3's record (bit 1, Z): q0 equals q3's outcome in {agree:.4f} of shots; "
                 f"helper q1 back in |0> in {helper:.4f}")
    metrics["bell"]["agree_with_q3"] = agree
    metrics["bell"]["helper_zero"] = helper
    return lines, metrics
