"""Whisper: a message to qubits nobody touches, carried by Tuna-9's measurement crosstalk.

On Tuna-9, measuring q3 mid-circuit turns its neighbour q1 about Z by about +133 deg with almost no loss of coherence,
and q6 by about -35 deg (probes QI 978590-978593, 2026-12-06). Here that side effect is the channel. The receivers q1
and q6 start in |+>; then the sender measures either q3 (bit 1: the receivers' common neighbour) or q5 (bit 0: next to
neither receiver); then the receivers are read. No gate acts on a receiver between its preparation and its readout
rotation, and both bits take the same time: they differ only in which qubit is measured.

calibration: for each sender (none, near = q3, far = q5) the receivers in X and in Y, giving each receiver's Bloch
vector r e^(i a) after that sender.
decoder: for each receiver the basis beta = arg(r_near e^(i a_near) - r_far e^(i a_far)), the direction that separates
the two bits best; outcome 0 there (eigenvalue +1) reads as bit 1. Expected error per shot 1/2 - |difference| / 4.
message: one circuit per bit, the receivers read in their decoder bases; every shot is one transmission of that bit.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from qiskit import QuantumCircuit

RECEIVERS = (1, 6)
NEAR, FAR = 3, 5
SENDERS = {"none": None, "near": NEAR, "far": FAR}
WIDTH = max(*RECEIVERS, NEAR, FAR) + 1
CAL_BASES = {"x": 0.0, "y": 90.0}
CHANNEL_SIGMA = 5.0  # rule 3: balanced error per shot below 1/2 by more than this many standard errors


def check_layout(edges: Sequence[tuple[int, int]] | None) -> None:
    if edges is None:
        return
    have = {frozenset(e) for e in edges}
    for r in RECEIVERS:
        if frozenset((r, NEAR)) not in have:
            raise ValueError(f"the near sender q{NEAR} must be coupled to receiver q{r}")
        if frozenset((r, FAR)) in have:
            raise ValueError(f"the far sender q{FAR} must not be coupled to receiver q{r}")


def circuit(sender: int | None, angles: dict[int, float], name: str) -> QuantumCircuit:
    """Receivers in |+>, the sender measured (classical bit 0), each receiver read in cos(a) X + sin(a) Y (bits 1, 2)."""
    qc = QuantumCircuit(WIDTH, 1 + len(RECEIVERS), name=name)
    for r in RECEIVERS:
        qc.h(r)
    qc.barrier()  # the receivers' H must run before the sender's measurement (QI runs single-qubit gates late)
    if sender is not None:
        qc.measure(sender, 0)
    qc.barrier()
    for i, r in enumerate(RECEIVERS):
        qc.rz(-math.radians(angles[r]), r)  # rz(-a) then h measures cos(a) X + sin(a) Y
        qc.h(r)
        qc.measure(r, 1 + i)
    return qc


def calibration_plan() -> list[QuantumCircuit]:
    return [circuit(q, {r: a for r in RECEIVERS}, f"whisper-cal-{s}-{b}")
            for s, q in SENDERS.items() for b, a in CAL_BASES.items()]


def to_bits(message: str) -> list[int]:
    return [int(b) for ch in message.encode("ascii") for b in format(ch, "08b")]


def from_bits(bits: Sequence[int]) -> str:
    out = []
    for i in range(0, len(bits) - len(bits) % 8, 8):
        v = int("".join(map(str, bits[i:i + 8])), 2)
        out.append(chr(v) if 32 <= v < 127 else "?")
    return "".join(out)


def message_plan(bits: Sequence[int], decoder: dict[int, float]) -> list[QuantumCircuit]:
    return [circuit(NEAR if b else FAR, decoder, f"whisper-msg-{i:03d}") for i, b in enumerate(bits)]


def _bit(key: str, j: int) -> int:
    k = key.replace(" ", "")
    if len(k) > 1 + len(RECEIVERS):
        raise ValueError(f"counts key {key!r} has more than {1 + len(RECEIVERS)} classical bits")
    return int(k.zfill(1 + len(RECEIVERS))[-1 - j])


def p0(counts: dict[str, int], receiver: int) -> tuple[float, int]:
    """P(receiver reads 0) and the shots."""
    j = 1 + RECEIVERS.index(receiver)
    n = sum(counts.values())
    return sum(v for k, v in counts.items() if _bit(k, j) == 0) / n, n


@dataclass
class Vector:
    x: float
    y: float
    x_se: float
    y_se: float

    @property
    def z(self) -> complex:
        return complex(self.x, self.y)

    @property
    def angle(self) -> float:
        return math.degrees(math.atan2(self.y, self.x))

    @property
    def angle_se(self) -> float:
        r2 = self.x ** 2 + self.y ** 2
        return math.degrees(math.sqrt((self.y * self.x_se) ** 2 + (self.x * self.y_se) ** 2) / r2) if r2 else math.nan

    @property
    def length(self) -> float:
        return abs(self.z)


def _expectation(counts: dict[str, int], receiver: int) -> tuple[float, float]:
    p, n = p0(counts, receiver)
    e = 2 * p - 1
    return e, math.sqrt(max(1 - e * e, 0.0) / n)


def calibration(counts: Sequence[dict[str, int]]) -> dict[str, dict[int, Vector]]:
    """counts in the order of calibration_plan()."""
    if len(counts) != len(SENDERS) * len(CAL_BASES):
        raise ValueError(f"expected {len(SENDERS) * len(CAL_BASES)} calibration circuits, got {len(counts)}")
    out: dict[str, dict[int, Vector]] = {}
    for i, s in enumerate(SENDERS):
        cx, cy = counts[2 * i], counts[2 * i + 1]
        out[s] = {}
        for r in RECEIVERS:
            (x, xs), (y, ys) = _expectation(cx, r), _expectation(cy, r)
            out[s][r] = Vector(x, y, xs, ys)
    return out


def decoder(cal: dict[str, dict[int, Vector]], against: str = "far") -> dict[int, tuple[float, float]]:
    """Per receiver: decoder angle (deg) and the expected error per shot, bit 1 = near, bit 0 = `against`."""
    out = {}
    for r in RECEIVERS:
        d = cal["near"][r].z - cal[against][r].z
        out[r] = (math.degrees(cmath.phase(d)), 0.5 - abs(d) / 4)
    return out


def analyze_calibration(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    cal = calibration(counts)
    dec = decoder(cal)
    lines = ["Receivers' Bloch vectors after each sender (phase about Z, length; X and Y circuits)"]
    metrics: dict = {"vectors": {}, "decoder": {}}
    for s in SENDERS:
        for r in RECEIVERS:
            v = cal[s][r]
            lines.append(f"  sender {s:4s} receiver q{r}: phase {v.angle:+7.1f} +- {v.angle_se:.1f} deg, "
                         f"length {v.length:.3f}")
            metrics["vectors"][f"{s}-q{r}"] = {"x": v.x, "y": v.y, "phase_deg": v.angle, "length": v.length}
    lines.append("Turn caused by measuring the near sender instead of the far one (same duration):")
    for r in RECEIVERS:
        turn = (cal["near"][r].angle - cal["far"][r].angle + 180) % 360 - 180
        lines.append(f"  q{r}: {turn:+.1f} deg; decoder basis {dec[r][0]:+.1f} deg, expected error per shot "
                     f"{dec[r][1]:.3f}")
        metrics["decoder"][f"q{r}"] = {"angle_deg": dec[r][0], "expected_error": dec[r][1], "turn_deg": turn}
    loud = decoder(cal, "none")
    lines.append("Turn caused by measuring the near sender instead of nothing (step 4's carrier; that circuit is shorter):")
    metrics["decoder_loud"] = {}
    for r in RECEIVERS:
        turn = (cal["near"][r].angle - cal["none"][r].angle + 180) % 360 - 180
        lines.append(f"  q{r}: {turn:+.1f} deg; decoder basis {loud[r][0]:+.1f} deg, expected error per shot "
                     f"{loud[r][1]:.3f}")
        metrics["decoder_loud"][f"q{r}"] = {"angle_deg": loud[r][0], "expected_error": loud[r][1], "turn_deg": turn}
    return lines, metrics


def analyze_message(counts: Sequence[dict[str, int]], sent: Sequence[int],
                    shots: Sequence[Sequence[str]] | None = None) -> tuple[list[str], dict]:
    """Decode each receiver blind (majority of its shots per circuit), then compare with what was sent."""
    if len(counts) != len(sent):
        raise ValueError(f"{len(counts)} circuits for {len(sent)} bits")
    if set(sent) != {0, 1}:
        raise ValueError("the message needs both bit values to measure the channel")
    lines, metrics = [], {"receivers": {}}
    for r in RECEIVERS:
        ps = [p0(c, r) for c in counts]
        got = [int(p > 0.5) for p, _ in ps]
        errors = sum(g != b for g, b in zip(got, sent, strict=True))
        # Error per shot balanced over the two bit values: pooling all shots would weigh them by their share in the
        # message, and a receiver that hears nothing (P0 the same for both bits, but not 1/2) would look like a channel.
        wrong = {b: sum(round((1 - p) * n) if b else round(p * n) for (p, n), x in zip(ps, sent, strict=True) if x == b)
                 for b in (0, 1)}
        shots_b = {b: sum(n for (_, n), x in zip(ps, sent, strict=True) if x == b) for b in (0, 1)}
        e = {b: wrong[b] / shots_b[b] for b in (0, 1)}
        ber = (e[0] + e[1]) / 2
        se = 0.5 * math.sqrt(sum(e[b] * (1 - e[b]) / shots_b[b] for b in (0, 1)))
        z = (0.5 - ber) / se if se > 0 else math.nan
        lines.append(f"Receiver q{r}: decoded {from_bits(got)!r}; {errors} of {len(sent)} bits wrong after the "
                     f"majority of each circuit's shots")
        lines.append(f"  error per shot, balanced over the two bit values: {ber:.4f} +- {se:.4f} "
                     f"(bit 0: {e[0]:.4f}, bit 1: {e[1]:.4f}); channel "
                     + (f"shown ({z:.1f} standard errors below 1/2)" if z > CHANNEL_SIGMA
                        else f"not shown ({z:.1f} standard errors below 1/2, needs > {CHANNEL_SIGMA})"))
        m = {"decoded": from_bits(got), "bit_errors": errors, "error_per_shot": ber, "error_per_shot_se": se,
             "error_bit0": e[0], "error_bit1": e[1], "channel_sigma": z, "shots": shots_b[0] + shots_b[1]}
        if shots is not None:
            j = 1 + RECEIVERS.index(r)
            single = [1 - _bit(s[0], j) for s in shots]
            five = [int(sum(1 - _bit(x, j) for x in s[:5]) >= 3) for s in shots]
            lines.append(f"  from one shot per bit: {from_bits(single)!r} "
                         f"({sum(a != b for a, b in zip(single, sent, strict=True))} wrong); "
                         f"majority of the first five shots: {from_bits(five)!r} "
                         f"({sum(a != b for a, b in zip(five, sent, strict=True))} wrong)")
            m |= {"single_shot": from_bits(single), "first_five": from_bits(five)}
        metrics["receivers"][f"q{r}"] = m
    lines.append(f"Sent: {from_bits(sent)!r}")
    return lines, metrics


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


def _wrap(deg: float) -> float:
    return (deg + 180) % 360 - 180


def _circ_median(angles: Sequence[float]) -> tuple[float, float]:
    """Median and spread of angles (deg) around their circular mean: a cluster across +-180 deg stays one cluster."""
    c = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(a)) for a in angles)))
    rel = sorted(_wrap(a - c) for a in angles)
    m = len(rel) // 2
    med = rel[m] if len(rel) % 2 else (rel[m - 1] + rel[m]) / 2
    return _wrap(c + med), rel[-1] - rel[0]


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


def _bitk(key: str, j: int, width: int) -> int:
    k = key.replace(" ", "")
    if len(k) > width:
        raise ValueError(f"counts key {key!r} has more than {width} classical bits")
    return int(k.zfill(width)[-1 - j])


def _exp(counts: dict[str, int], j: int, width: int) -> tuple[float, float]:
    n = sum(counts.values())
    e = 2 * sum(v for k, v in counts.items() if _bitk(k, j, width) == 0) / n - 1
    return e, math.sqrt(max(1 - e * e, 0.0) / n)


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


# ---------------------------------------------------------------- step 3b: does q3 turn q6 differently from q5?

PAIR_SETS = {
    "across": {1: -140.3, 6: 49.3},  # across the receivers' vectors after a mid-circuit measurement: only the turn
    "hello": {1: 24.4, 6: -97.5},  # HELLO's decoder angles: a straight repeat of HELLO, turn and length together
}
PAIR_LENGTH = {1: 0.94, 6: 0.86}  # the receivers' vector lengths after a mid-circuit measurement (both cals)
PAIR_BATCHES = 40  # batches of 4; every second batch reads at HELLO's angles; ABBA and BAAB alternate within each set
PAIR_PREDICT = {"across": 0.0184, "hello": -0.0153}  # q6, from HELLO (-0.0153 at -97.5 deg; across: / sin 56.3 deg)
PAIR_SIGMA = 5.0
PAIR_ALIGN_DEG = 8.0  # across: a length difference leaks in as (dr/2) sin(offset); at 8 deg HELLO's whole effect as a
#                       length (dr = -0.055) leaks 0.0038, about 2 errors: further off than this, the verdict is unclear
PAIR_HELLO_P0 = 0.77  # q6's mean P(0) in HELLO, for comparison with the 'hello' batches


def _offset(p0: float, r: int) -> float:
    """across: P(0) = (1 + r sin(offset)) / 2, the vector's offset from the reading's normal (+ = counter-clockwise)."""
    return math.degrees(math.asin(max(-1.0, min(1.0, (2 * p0 - 1) / PAIR_LENGTH[r]))))


def pair_set(b: int) -> str:
    return "hello" if b % 2 == 1 else "across"


def pair_plan() -> list[QuantumCircuit]:
    """Only the sender differs: q3 (near: q6's and q1's neighbour) or q5 (far: next to neither), ABBA in every batch."""
    out = []
    for b in range(PAIR_BATCHES):
        order = (NEAR, FAR, FAR, NEAR) if b % 4 < 2 else (FAR, NEAR, NEAR, FAR)
        kind = pair_set(b)
        for k, sender in enumerate(order):
            out.append(circuit(sender, PAIR_SETS[kind], f"whisper-pair-{b:02d}-{k}-q{sender}-{kind}"))
    return out


def analyze_pair(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    """counts in the order of pair_plan(). Per batch: P(0) after q3 minus after q5; the error from the batch spread."""
    plan = pair_plan()
    if len(counts) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(counts)}")
    senders = [int(qc.name.split("-q")[1].split("-")[0]) for qc in plan]
    width = 1 + len(RECEIVERS)
    lines = [f"Does measuring q3 (q6's neighbour) turn q6 differently from measuring q5 (next to neither)? "
             f"{PAIR_BATCHES} batches of 4, q3 and q5 alternating ABBA/BAAB (the server may run a batch in any order); "
             f"'across' reads the receivers across their vectors (only a turn shows; P(0) rises when q3 leaves q6 "
             f"further counter-clockwise than q5 does), 'hello' repeats HELLO's angles"]
    metrics: dict = {}
    for kind in PAIR_SETS:
        batches = [b for b in range(PAIR_BATCHES) if pair_set(b) == kind]
        for i, r in enumerate(RECEIVERS):
            diffs, shot_var, p_all, offs = [], 0.0, [], []
            for b in batches:
                group: dict[int, list[float]] = {NEAR: [], FAR: []}
                var = 0.0
                for k in range(4):
                    c = counts[4 * b + k]
                    n = sum(c.values())
                    p0 = sum(v for key, v in c.items() if _bitk(key, 1 + i, width) == 0) / n
                    group[senders[4 * b + k]].append(p0)
                    p_all.append(p0)
                    var += p0 * (1 - p0) / n / 4
                diffs.append(sum(group[NEAR]) / 2 - sum(group[FAR]) / 2)
                shot_var += var
                offs.append(_offset(sum(group[NEAR] + group[FAR]) / 4, r))
            d = sum(diffs) / len(diffs)
            spread = math.sqrt(sum((x - d) ** 2 for x in diffs) / (len(diffs) - 1) / len(diffs))
            shot = math.sqrt(shot_var) / len(diffs)
            se = max(spread, shot)
            t = d / se
            pbar = sum(p_all) / len(p_all)
            m = {"diff": d, "se": se, "spread_se": spread, "shot_se": shot, "sigma": t, "mean_p0": pbar,
                 "batches": diffs}
            if kind == "across":
                off = _offset(pbar, r)
                deg = math.degrees(math.asin(max(-1.0, min(1.0, 2 * d / PAIR_LENGTH[r]))))
                note = (f", about {deg:+.1f} deg; vector {off:+.1f} deg off the reading's normal "
                        f"(batches up to {max(abs(o) for o in offs):.1f})")
                m.update(vector_off_deg=off, batch_off_deg=offs)
            else:
                note = f"; mean P(0) {pbar:.3f}" + (f" (HELLO {PAIR_HELLO_P0})" if r == 6 else "")
            if r != 6:
                verdict = ("descriptive (the calibrations: q3 and q5 turn q1 alike to about 0.6 deg; d about "
                           + ("-0.004)" if kind == "across" else "+0.004)"))
            elif kind == "across":
                pred = PAIR_PREDICT["across"]
                if abs(m["vector_off_deg"]) > PAIR_ALIGN_DEG:
                    verdict = (f"unclear: q6's vector is more than {PAIR_ALIGN_DEG:g} deg off the reading's normal, a "
                               "length difference can leak in")
                elif t >= PAIR_SIGMA:
                    verdict = ("CONFIRMED: q3 leaves q6 further counter-clockwise than q5 does (turns it less "
                               "clockwise)")
                elif t <= -PAIR_SIGMA:
                    verdict = "OPPOSITE: q5 leaves q6 further counter-clockwise than q3 does (a pair effect all the same)"
                elif (pred - d) / se >= PAIR_SIGMA:
                    verdict = (f"the turn predicted from HELLO (+{pred}) is excluded; HELLO's difference was drift or "
                               "a length difference, which this reading cannot see")
                else:
                    verdict = "unclear: neither shown nor excluded"
            else:
                pred = PAIR_PREDICT["hello"]
                if t <= -PAIR_SIGMA:
                    verdict = "REPLICATED: HELLO's difference between q3 and q5 is real"
                elif t >= PAIR_SIGMA:
                    verdict = "OPPOSITE to HELLO: a difference, but of the other sign"
                elif (d - pred) / se >= PAIR_SIGMA:
                    verdict = f"NOT replicated: HELLO's {pred} is excluded (drift in HELLO, or the chip has changed)"
                else:
                    verdict = "unclear: neither replicated nor excluded"
            lines.append(f"  {kind} q{r}: P(0) after q3 minus after q5 {d:+.4f} +- {se:.4f} ({t:+.1f} errors over "
                         f"{len(diffs)} batches; batch spread +- {spread:.4f}, shot noise alone +- {shot:.4f}){note}: "
                         f"{verdict}")
            metrics[f"{kind}-q{r}"] = m
    return lines, metrics


# ---------------------------------------------------------------- step 4: a beacon with the time, heard before and after

BEACON_BITS = 32  # Unix time in seconds, most significant bit first
BEACON_T = 1796954400  # 2026-12-11 02:00:00 UTC: fixed in the plan (docs/whisper/step-4-beacon.md) before any beacon run
BEACON_DECODER = {1: 152.4, 6: -121.8}  # near vs none, from the repeat calibration (QI 996020-996027)
BEACON_MARGIN_S = 30 * 60  # 'before' must start at least this long before T: batches go one after another
BEACON_KINDS = ("before", "send", "after")
LOUD = NEAR  # carrier: bit 1 = q3 measured mid-circuit, bit 0 = nothing in between; listening circuits are all bit 0
# circuit k carries (or is compared with) bit BEACON_ORDER[k] of the time: a fixed shuffle (random.Random(20261211)),
# so that a slow drift of the chip cannot line up with the pattern of the bits as it did with HELLO
BEACON_ORDER = (29, 25, 27, 0, 14, 17, 16, 8, 22, 1, 19, 5, 7, 2, 11, 10, 18, 15, 21, 26, 6, 24, 31, 13, 20, 12, 23, 28,
                9, 3, 4, 30)


def time_bits(t: int) -> list[int]:
    if not 0 <= t < 2 ** BEACON_BITS:
        raise ValueError(f"time {t} does not fit in {BEACON_BITS} bits")
    return [(t >> (BEACON_BITS - 1 - i)) & 1 for i in range(BEACON_BITS)]


def bits_time(bits: Sequence[int]) -> int:
    return int("".join(map(str, bits)), 2)


def utc(t: int) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def beacon_plan(kind: str, t: int, decoder: dict[int, float]) -> list[QuantumCircuit]:
    """before / after: the receivers listen (nothing measured in between); send: circuit k sends bit BEACON_ORDER[k]."""
    if kind not in BEACON_KINDS:
        raise ValueError(f"beacon kind must be one of {BEACON_KINDS}")
    bits = time_bits(t)
    return [circuit(LOUD if kind == "send" and bits[BEACON_ORDER[k]] else None, decoder, f"whisper-beacon-{kind}-{k:02d}")
            for k in range(BEACON_BITS)]


def _detrend(p: Sequence[float]) -> tuple[list[float], float]:
    """Residuals after a straight line through p (in circuit order) and the line's change over the run."""
    n = len(p)
    mx, mp = (n - 1) / 2, sum(p) / n
    slope = sum((k - mx) * (y - mp) for k, y in enumerate(p)) / sum((k - mx) ** 2 for k in range(n))
    return [y - mp - slope * (k - mx) for k, y in enumerate(p)], slope * (n - 1)


def _two_groups(values: Sequence[float]) -> float:
    """Blind threshold: the split of the sorted values with the least spread inside the two groups."""
    v = sorted(values)
    best = (math.inf, 0.0)
    for i in range(1, len(v)):
        lo, hi = v[:i], v[i:]
        ml, mh = sum(lo) / len(lo), sum(hi) / len(hi)
        cost = sum((x - ml) ** 2 for x in lo) + sum((x - mh) ** 2 for x in hi)
        if cost < best[0]:
            best = (cost, (v[i - 1] + v[i]) / 2)
    return best[1]


def _mean_var(x: Sequence[float]) -> tuple[float, float]:
    m = sum(x) / len(x)
    return m, sum((a - m) ** 2 for a in x) / (len(x) - 1)


def analyze_beacon(counts: Sequence[dict[str, int]], t: int, kind: str) -> tuple[list[str], dict]:
    """Per receiver: P(0) of circuits whose bit of the time is 1 minus those whose bit is 0, after removing a straight-line
    drift, with the error from the spread between circuits (Welch; never below shot noise); and a blind decoding."""
    if kind not in BEACON_KINDS:
        raise ValueError(f"beacon kind must be one of {BEACON_KINDS}")
    if len(counts) != BEACON_BITS:
        raise ValueError(f"expected {BEACON_BITS} circuits, got {len(counts)}")
    bits = time_bits(t)
    f = [bits[BEACON_ORDER[k]] for k in range(BEACON_BITS)]
    head = {"before": f"Listening BEFORE the beacon is sent; the beacon will carry {utc(t)}",
            "send": f"The beacon: {utc(t)} sent now (bit 1 = q3 measured mid-circuit, bit 0 = nothing)",
            "after": f"Listening AFTER the beacon {utc(t)} was sent: an echo, or anything else"}[kind]
    lines, metrics = [head], {"time": t, "kind": kind, "receivers": {}}
    for r in RECEIVERS:
        ps = [p0(c, r) for c in counts]
        res, trend = _detrend([p for p, _ in ps])
        g = {b: [x for x, bb in zip(res, f, strict=True) if bb == b] for b in (0, 1)}
        (m1, v1), (m0, v0) = _mean_var(g[1]), _mean_var(g[0])
        d = m1 - m0
        shot = {b: [p * (1 - p) / n for (p, n), bb in zip(ps, f, strict=True) if bb == b] for b in (0, 1)}
        se_shot = math.sqrt(sum(shot[1]) / len(g[1]) ** 2 + sum(shot[0]) / len(g[0]) ** 2)
        se = max(math.sqrt(v1 / len(g[1]) + v0 / len(g[0])), se_shot)
        z = d / se
        thr = _two_groups(res)
        got = [0] * BEACON_BITS
        for k, x in enumerate(res):
            got[BEACON_ORDER[k]] = int(x > thr)  # more outcomes 0 = turned like bit 1
        heard = bits_time(got)
        agree = sum(a == b for a, b in zip(got, bits, strict=True))
        if kind == "send" and r != RECEIVERS[0]:
            verdict = "descriptive (the rule judges q1)"
        elif kind == "send":
            verdict = ("the beacon got through now" if z > CONTROL_SIGMA
                       else "the beacon did NOT get through now: step 4 says nothing")
        else:
            what = "message from the future" if kind == "before" else "echo"
            verdict = (f"{what} NOT seen" if abs(z) <= CONTROL_SIGMA
                       else "DIFFERENCE: check the order of the jobs on the server and the chip's drift first")
        lines.append(f"  q{r}: P(0) bit 1 minus bit 0 {d:+.4f} +- {se:.4f} ({z:+.1f} errors; drift removed {trend:+.4f} "
                     f"over the run, shot noise alone +- {se_shot:.4f}): {verdict}")
        lines.append(f"      decoded blind: {utc(heard)} ({''.join(map(str, got))}, as text {from_bits(got)!r}); "
                     f"{agree} of {BEACON_BITS} bits as in {utc(t)}")
        metrics["receivers"][f"q{r}"] = {"diff": d, "se": se, "se_shot": se_shot, "sigma": z, "trend": trend,
                                         "decoded_time": heard, "decoded_bits": got, "agree": agree}
    return lines, metrics


# Step 5: measurement or pause. Does the turn a measurement of q3 gives the receivers come from the measurement itself
# or only from the time it takes? A Tuna-9 measurement takes 800 ns and a wait cycle 20 ns (Quantum Inspire, «Tuna
# backends: operational specifics»), so wait(40) idles the receivers exactly as long.
PAUSE_SENDER = NEAR
PAUSE_CYCLES = {"wait": 40, "w80": 80, "long": 1000}  # 0.8, 1.6 and 20 us
PAUSE_GAP = 30  # 600 ns between two measurements of q3: back-to-back ones overlap and fail (QI issue #559)
PAUSE_MEAS = {"meas": 1, "k2": 2, "k3": 3}  # measurements of q3 in a row
PAUSE_VARIANTS = ("none", *PAUSE_MEAS, *PAUSE_CYCLES)
PAUSE_PAIRS = (("none", "wait"), ("wait", "meas"), ("none", "w80"), ("none", "long"))
PAUSE_REPEATS = 8
# second run, descriptive: do the turns of measurements in a row add up (kept apart: if the server refuses
# measurements in a row, the main verdict must not go with them)
PAUSE_K_PAIRS = (("none", "wait"), ("none", "meas"), ("meas", "k2"), ("meas", "k3"))
PAUSE_K_REPEATS = 4
PAUSE_SHOTS = 8192
PAUSE_CLBITS = 3 + len(RECEIVERS)  # bits 0-2: q3's measurements in a row; then the receivers
PAUSE_RULES = {
    "tol_deg": 10.0,  # "the same turn" / "no turn" ...
    "tol_share": 0.15,  # ... but at most this share of the measurement's turn
    "meas_min_deg": 30.0,  # a measurement turn smaller than this leaves nothing to explain
    "linear_deg": 20.0,  # TIME: the 1.6 us pause turns twice the 800 ns one, within this
    "se_max_deg": 3.0,  # above this the tolerance means nothing
    "long_ratio": 0.9,  # the long pause takes time if a receiver's vector shrinks below this share ...
    "long_sigma": 5.0,  # ... or turns by more than tol_deg and this many errors
}


def pause_circuit(variant: str, angle: float, name: str) -> QuantumCircuit:
    """Receivers in |+>; between two barriers nothing, k measurements of q3 or a wait on every qubit; then the
    receivers read in cos(a) X + sin(a) Y (classical bits 3, 4)."""
    if variant not in PAUSE_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    qc = QuantumCircuit(WIDTH, PAUSE_CLBITS, name=name)
    for r in RECEIVERS:
        qc.h(r)
    qc.barrier()
    for k in range(PAUSE_MEAS.get(variant, 0)):
        if k:
            qc.barrier()
            qc.delay(PAUSE_GAP, PAUSE_SENDER, unit="dt")
        qc.measure(PAUSE_SENDER, k)
    if variant in PAUSE_CYCLES:
        qc.delay(PAUSE_CYCLES[variant], list(range(WIDTH)), unit="dt")
    qc.barrier()
    for i, r in enumerate(RECEIVERS):
        qc.rz(-math.radians(angle), r)
        qc.h(r)
        qc.measure(r, 3 + i)
    return qc


def _pause_design(k: bool) -> tuple[tuple[tuple[str, str], ...], int, str]:
    return (PAUSE_K_PAIRS, PAUSE_K_REPEATS, "pausek") if k else (PAUSE_PAIRS, PAUSE_REPEATS, "pause")


def pause_batches(k: bool = False) -> list[tuple[str, str]]:
    """(reference, variant) of every batch in run order: each pair once per repeat, the repeats in turn."""
    pairs, repeats, _ = _pause_design(k)
    return [pair for _ in range(repeats) for pair in pairs]


def pause_plan(k: bool = False) -> list[QuantumCircuit]:
    """Batches of 4: the two variants of a pair in X and Y; the order of the two flips every repeat."""
    pairs, _, tag = _pause_design(k)
    out = []
    for b, (ref, var) in enumerate(pause_batches(k)):
        first, second = (ref, var) if (b // len(pairs)) % 2 == 0 else (var, ref)
        for v in (first, second):
            for basis, a in CAL_BASES.items():
                out.append(pause_circuit(v, a, f"whisper-{tag}-{b:02d}-{v}-{basis}"))
    return out


def pause_meta(k: bool = False) -> dict:
    pairs, repeats, _ = _pause_design(k)
    meta = {"cycles": PAUSE_CYCLES, "gap": PAUSE_GAP, "pairs": [list(p) for p in pairs], "repeats": repeats}
    return meta if k else {**meta, "rules": PAUSE_RULES}


def pause_batch_warning(n_jobs: int, k: bool = False) -> str | None:
    want = len(pause_batches(k))
    if n_jobs == want:
        return None
    return (f"warning: {n_jobs} batches instead of {want}: a compared pair may be split between batches; "
            "the results are unclear until the grouping is checked")


def _pause_vector(counts: dict[str, int], r: int) -> Vector:
    j = 3 + RECEIVERS.index(r)
    (x, xs), (y, ys) = (_exp(counts[basis], j, PAUSE_CLBITS) for basis in CAL_BASES)
    return Vector(x, y, xs, ys)


def _pause_mean(turns: Sequence[float], shot_se: Sequence[float]) -> tuple[float, float]:
    """Circular mean of the turns and its error: spread between repeats, not below shot noise."""
    c = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(t)) for t in turns)))
    rel = [_wrap(t - c) for t in turns]
    n = len(rel)
    spread = math.sqrt(sum(x * x for x in rel) / (n - 1) / n) if n > 1 else math.nan
    shot = math.sqrt(sum(s * s for s in shot_se)) / n
    return c, max(spread, shot)


def _pause_pairs(counts: Sequence[dict[str, int]], k: bool) -> tuple[dict, dict, dict]:
    """Per pair and receiver: (turn, error), length ratio (mean length after the variant over mean length after
    the reference) and the turns of the single repeats."""
    plan = pause_plan(k)
    if len(counts) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(counts)}")
    pairs, _, tag = _pause_design(k)
    by_name = {qc.name: c for qc, c in zip(plan, counts, strict=True)}
    turns = {p: {r: [] for r in RECEIVERS} for p in pairs}
    shot = {p: {r: [] for r in RECEIVERS} for p in pairs}
    lengths = {p: {r: ([], []) for r in RECEIVERS} for p in pairs}
    for b, pair in enumerate(pause_batches(k)):
        vec = {v: {basis: by_name[f"whisper-{tag}-{b:02d}-{v}-{basis}"] for basis in CAL_BASES} for v in pair}
        for r in RECEIVERS:
            ref, var = (_pause_vector(vec[v], r) for v in pair)
            turns[pair][r].append(_wrap(var.angle - ref.angle))
            shot[pair][r].append(math.hypot(var.angle_se, ref.angle_se))
            lengths[pair][r][0].append(ref.length)
            lengths[pair][r][1].append(var.length)
    est = {p: {r: _pause_mean(turns[p][r], shot[p][r]) for r in RECEIVERS} for p in pairs}
    rat = {}
    for p in pairs:
        rat[p] = {}
        for r in RECEIVERS:
            ref_len, var_len = (sum(x) / len(x) for x in lengths[p][r])
            rat[p][r] = var_len / ref_len if ref_len else math.nan
    return est, rat, turns


def _pause_table(est: dict, rat: dict, turns: dict, metrics: dict) -> list[str]:
    lines = []
    for p in est:
        for r in RECEIVERS:
            t, se = est[p][r]
            lines.append(f"  q{r} {p[0]:>4} -> {p[1]:<4}: {t:+7.1f} +- {se:.1f} deg, length x {rat[p][r]:.3f}")
            metrics["turns"][f"{p[0]}->{p[1]}/q{r}"] = {"turn": t, "se": se, "ratio": rat[p][r],
                                                        "repeats": turns[p][r]}
    return lines


def pause_verdict(w: float, w_se: float, dm: float, dm_se: float, w80: float, w80_se: float, works: bool) -> str:
    """w: the 800 ns pause's turn, dm: the measurement's turn over that pause, w80: the 1.6 us pause's turn."""
    R = PAUSE_RULES
    m = _wrap(w + dm)
    if not works:
        return "CANNOT: the long pause shows no sign of taking time"
    if max(w_se, dm_se, w80_se) > R["se_max_deg"]:
        return f"UNCLEAR: errors above {R['se_max_deg']:g} deg"
    if abs(m) < R["meas_min_deg"]:
        return "CANNOT: the measurement barely turns this receiver"
    tol = min(R["tol_deg"], R["tol_share"] * abs(m))
    if abs(dm) <= tol:
        if abs(_wrap(w80 - 2 * w)) <= R["linear_deg"]:
            return "TIME: a pause of the same length turns the receiver as the measurement does"
        return "UNCLEAR: the 800 ns pause turns it as the measurement does, but the 1.6 us pause not twice as much"
    if abs(w) <= tol:
        if abs(w80) <= 2 * tol:
            return "MEASUREMENT: the pause does not turn the receiver; the turn comes from the measurement itself"
        return "UNCLEAR: the 800 ns pause does not turn it, but the 1.6 us pause does"
    return f"MIXED: the pause gives {w:+.1f} of the measurement's {m:+.1f} deg ({w / m:.0%})"


def analyze_pause(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    """counts in the order of pause_plan()."""
    R = PAUSE_RULES
    est, rat, turns = _pause_pairs(counts, k=False)
    metrics: dict = {"turns": {}, "receivers": {}}
    lines = [f"Measurement or pause: the receivers' turn from nothing to a {PAUSE_CYCLES['wait'] * 20} ns wait, and from "
             f"that wait to a measurement of q{PAUSE_SENDER} of the same length; {PAUSE_REPEATS} repeats, every "
             "compared pair inside one batch (turn of the pair's second variant over its first, error over repeats, "
             "length ratio)", *_pause_table(est, rat, turns, metrics)]
    long = ("none", "long")
    works = [r for r in RECEIVERS if rat[long][r] < R["long_ratio"]
             or (abs(est[long][r][0]) > R["tol_deg"] and abs(est[long][r][0]) > R["long_sigma"] * est[long][r][1])]
    lines.append(f"Control, the long pause ({PAUSE_CYCLES['long'] * 20 / 1000:g} us) takes time: "
                 + (f"yes (q{', q'.join(map(str, works))}: shorter vector or a turn)" if works else
                    "NO sign of it at either receiver: the server may drop `wait`; the verdicts below are void"))
    metrics["long_pause_works"] = bool(works)
    per = PAUSE_CYCLES["long"] / PAUSE_CYCLES["wait"]
    lines.append(f"Idle turn per 800 ns (descriptive): the long pause's turn / {per:g} (only up to multiples of "
                 f"{360 / per:g} deg), the 800 ns pause, half the 1.6 us pause")
    for r in RECEIVERS:
        lines.append(f"  q{r}: {est[long][r][0] / per:+.1f}, {est[('none', 'wait')][r][0]:+.1f}, "
                     f"{est[('none', 'w80')][r][0] / 2:+.1f} deg")
    lines.append(f"Rule, per receiver, tolerance min({R['tol_deg']:g} deg, {R['tol_share']:.0%} of the measurement's "
                 f"turn): TIME if the measurement turns it as the pause does (within the tolerance) and the "
                 f"1.6 us pause turns it twice as much (within {R['linear_deg']:g} deg); MEASUREMENT if the pause turns "
                 "it at most by the tolerance and the 1.6 us pause by at most twice that, while the measurement turns "
                 f"it by {R['meas_min_deg']:g} deg or more; UNCLEAR if either of those holds only for one pause; "
                 "MIXED otherwise")
    verdicts = {}
    for r in RECEIVERS:
        w, w_se = est[("none", "wait")][r]
        dm, dm_se = est[("wait", "meas")][r]
        w80, w80_se = est[("none", "w80")][r]
        m, m_se = _wrap(w + dm), math.hypot(w_se, dm_se)
        verdict = pause_verdict(w, w_se, dm, dm_se, w80, w80_se, bool(works))
        verdicts[r] = verdict.split(":")[0]
        lines.append(f"  q{r}: measurement {m:+.1f} +- {m_se:.1f} deg, pause {w:+.1f} +- {w_se:.1f}, 1.6 us pause "
                     f"{w80:+.1f} +- {w80_se:.1f}; measurement minus pause {dm:+.1f} +- {dm_se:.1f}: {verdict}")
        metrics["receivers"][f"q{r}"] = {"measurement": m, "measurement_se": m_se, "pause": w, "pause_se": w_se,
                                         "pause_80": w80, "pause_80_se": w80_se, "meas_minus_pause": dm,
                                         "meas_minus_pause_se": dm_se, "verdict": verdicts[r]}
    main, other = RECEIVERS[0], RECEIVERS[1]
    lines.append(f"Answer (q{main}): {verdicts[main]}; q{other}: {verdicts[other]}"
                 + ("" if verdicts[main] == verdicts[other] else " (they differ: both stand, no common answer)"))
    metrics["answer"] = verdicts[main]
    return lines, metrics


def analyze_pause_k(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    """counts in the order of pause_plan(k=True). Descriptive: no verdict."""
    est, rat, turns = _pause_pairs(counts, k=True)
    metrics: dict = {"turns": {}, "receivers": {}}
    lines = [f"Measurements of q{PAUSE_SENDER} in a row (descriptive, {PAUSE_K_REPEATS} repeats, every compared pair "
             "inside one batch)", *_pause_table(est, rat, turns, metrics)]
    for r in RECEIVERS:
        w = est[("none", "wait")][r][0]
        m, m_se = est[("none", "meas")][r]
        gap = w * PAUSE_GAP / PAUSE_CYCLES["wait"]
        lines.append(f"  q{r}: one measurement {m:+.1f} +- {m_se:.1f} deg, the 800 ns pause {w:+.1f}")
        metrics["receivers"][f"q{r}"] = {"measurement": m, "pause": w}
        for v, k in (("k2", 2), ("k3", 3)):
            seen = _wrap(m + est[("meas", v)][r][0])
            add = _wrap(k * m + (k - 1) * gap)
            lines.append(f"      {k} measurements in a row: {seen:+.1f} deg, if the turns add up {add:+.1f}; length "
                         f"x {rat[('meas', v)][r]:.3f} against one measurement")
            metrics["receivers"][f"q{r}"][v] = {"turn": seen, "additive": add, "ratio": rat[("meas", v)][r]}
    return lines, metrics


# Step 6: the idle frequency. Step 5's pauses were all multiples of 800 ns, so the receivers' idle rate is known
# only up to multiples of 1.25 MHz; pauses in steps of 100 ns tell those apart (up to +-5 MHz).
IDLE_CYCLES = (5, 10, 15, 20, 25, 30, 35, 40)  # 100 ... 800 ns
IDLE_REPEATS = 4
IDLE_SHOTS = 8192
IDLE_ALIAS_KHZ = 1250.0  # 1 / 800 ns
IDLE_RULES = {
    "step_max_deg": 120.0,  # neighbouring pauses (100 ns apart) may differ by at most this: the unwrap is safe
    "resid_max_deg": 10.0,  # the turns lie on a line within this (RMS): catches coarse rounding of the pauses
    "se_max_khz": 50.0,  # the fitted frequency's error
    "step5_max_deg": 30.0,  # the 800 ns turn lies this close to step 5's: the alias numbers mean the same frequencies
    "alias_tol_khz": 150.0,  # the fit names an alias of the 800 ns turn if it lies this close to it
}
IDLE_LONGEST = max(IDLE_CYCLES)  # 40 cycles, 800 ns: the alias grid comes from this pause
IDLE_STEP5_800 = {1: 136.7, 6: -43.9}  # step 5, none -> wait(40), QI 996800-996867
IDLE_STEP5_PHI0 = {1: -6.6, 6: -1.8}  # step 5: -(w80 - 2w), the line's intercept if the pauses add a constant
STEP5_K = {1: (136.6, -23.5, -53.4), 6: (-35.2, -73.5, -154.7)}  # step 5's second run: one measurement, meas->k2, meas->k3


def idle_circuit(cycles: int, angle: float, name: str) -> QuantumCircuit:
    """Receivers in |+>; between two barriers nothing (cycles 0) or a wait on every qubit; then the receivers read
    in cos(a) X + sin(a) Y (classical bits 0, 1)."""
    qc = QuantumCircuit(WIDTH, len(RECEIVERS), name=name)
    for r in RECEIVERS:
        qc.h(r)
    qc.barrier()
    if cycles:
        qc.delay(cycles, list(range(WIDTH)), unit="dt")
    qc.barrier()
    for i, r in enumerate(RECEIVERS):
        qc.rz(-math.radians(angle), r)
        qc.h(r)
        qc.measure(r, i)
    return qc


def idle_batches() -> list[int]:
    """The pause (cycles) compared with 'none' in every batch, in run order: each pause once per repeat."""
    return [n for _ in range(IDLE_REPEATS) for n in IDLE_CYCLES]


def _idle_variant(n: int) -> str:
    return f"w{n:02d}" if n else "none"


def idle_plan() -> list[QuantumCircuit]:
    """Batches of 4: 'none' and one pause, each in X and Y; the order of the two flips every repeat."""
    out = []
    for b, n in enumerate(idle_batches()):
        pair = (0, n) if (b // len(IDLE_CYCLES)) % 2 == 0 else (n, 0)
        for c in pair:
            for basis, a in CAL_BASES.items():
                out.append(idle_circuit(c, a, f"whisper-idle-{b:02d}-{_idle_variant(c)}-{basis}"))
    return out


def idle_meta() -> dict:
    return {"cycles": list(IDLE_CYCLES), "repeats": IDLE_REPEATS, "rules": IDLE_RULES, "alias_khz": IDLE_ALIAS_KHZ,
            "step5_800_deg": {f"q{r}": a for r, a in IDLE_STEP5_800.items()}}


def idle_batch_warning(n_jobs: int) -> str | None:
    want = len(idle_batches())
    if n_jobs == want:
        return None
    return (f"warning: {n_jobs} batches instead of {want}: a compared pair may be split between batches; "
            "the results are unclear until the grouping is checked")


def _idle_vector(counts: dict[str, dict[str, int]], r: int) -> Vector:
    i = RECEIVERS.index(r)
    (x, xs), (y, ys) = (_exp(counts[basis], i, len(RECEIVERS)) for basis in CAL_BASES)
    return Vector(x, y, xs, ys)


def _line(t: Sequence[float], p: Sequence[float], se: Sequence[float]) -> tuple[float, float, float, float]:
    """Least squares p = a + b t: intercept, slope, slope error, RMS of the residuals. The slope's error is the larger
    of the residual scatter's and the one the points' own errors (se) carry."""
    n = len(t)
    tm, pm = sum(t) / n, sum(p) / n
    sxx = sum((x - tm) ** 2 for x in t)
    b = sum((x - tm) * (y - pm) for x, y in zip(t, p, strict=True)) / sxx
    a = pm - b * tm
    res = [y - a - b * x for x, y in zip(t, p, strict=True)]
    rss = sum(e * e for e in res)
    carried = math.sqrt(sum(((x - tm) * e) ** 2 for x, e in zip(t, se, strict=True))) / sxx
    errors = [e for e in (math.sqrt(rss / (n - 2) / sxx), carried) if math.isfinite(e)]
    return a, b, max(errors) if errors else math.nan, math.sqrt(rss / n)


def idle_verdict(steps: Sequence[float], resid: float, f: float, f_se: float, turn800: float,
                 step5: float) -> tuple[str, int | None]:
    """steps: turns between neighbouring pauses (deg); f, f_se: fitted frequency (kHz); turn800: this run's 800 ns
    turn (deg, in -180..180); step5: step 5's 800 ns turn of the same receiver (deg)."""
    R = IDLE_RULES
    if not all(math.isfinite(x) for x in (*steps, resid, f, f_se, turn800)):
        return "UNCLEAR: the fit is not finite", None
    if max(abs(s) for s in steps) > R["step_max_deg"]:
        return f"UNCLEAR: a step of 100 ns turns it by more than {R['step_max_deg']:g} deg, the unwrap is unsafe", None
    if resid > R["resid_max_deg"]:
        return f"UNCLEAR: the turns do not grow linearly with the pause (RMS {resid:.1f} deg)", None
    if f_se > R["se_max_khz"]:
        return f"UNCLEAR: the frequency's error {f_se:.0f} kHz is above {R['se_max_khz']:g}", None
    f800 = turn800 / 360 / (IDLE_LONGEST * 20e-3) * 1e3  # kHz, the smallest of the 800 ns turn's aliases
    k = round((f - f800) / IDLE_ALIAS_KHZ)
    fk = f800 + k * IDLE_ALIAS_KHZ
    moved = _wrap(turn800 - step5)
    if abs(moved) > R["step5_max_deg"]:
        return (f"UNCLEAR: the 800 ns turn moved by {moved:+.0f} deg since step 5 (pauses dropped or the frequency "
                f"drifted), so the alias numbers do not carry over; descriptive: fit {f:+.0f} kHz, alias {k:+d}"), None
    if abs(f - fk) > R["alias_tol_khz"]:
        return f"UNCLEAR: {f:+.0f} kHz is {abs(f - fk):.0f} kHz from the nearest alias {fk:+.0f}", None
    return f"ALIAS {k:+d}: fit {f:+.0f} +- {f_se:.0f} kHz (alias {fk:+.0f})", k


def analyze_idle(counts: Sequence[dict[str, int]]) -> tuple[list[str], dict]:
    """counts in the order of idle_plan()."""
    plan = idle_plan()
    if len(counts) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(counts)}")
    by_name = {qc.name: c for qc, c in zip(plan, counts, strict=True)}
    turns = {n: {r: [] for r in RECEIVERS} for n in IDLE_CYCLES}
    shot = {n: {r: [] for r in RECEIVERS} for n in IDLE_CYCLES}
    lengths = {n: {r: ([], []) for r in RECEIVERS} for n in IDLE_CYCLES}
    for b, n in enumerate(idle_batches()):
        vec = {c: {basis: by_name[f"whisper-idle-{b:02d}-{_idle_variant(c)}-{basis}"] for basis in CAL_BASES}
               for c in (0, n)}
        for r in RECEIVERS:
            ref, var = _idle_vector(vec[0], r), _idle_vector(vec[n], r)
            turns[n][r].append(_wrap(var.angle - ref.angle))
            shot[n][r].append(math.hypot(var.angle_se, ref.angle_se))
            lengths[n][r][0].append(ref.length)
            lengths[n][r][1].append(var.length)
    metrics: dict = {"turns": {}, "receivers": {}}
    lines = [f"Idle frequency: the receivers' turn from nothing to a wait of 100 ... 800 ns on every qubit; "
             f"{IDLE_REPEATS} repeats, every pause compared with 'none' inside one batch (turn, error over repeats, "
             "length ratio)"]
    est = {n: {r: _pause_mean(turns[n][r], shot[n][r]) for r in RECEIVERS} for n in IDLE_CYCLES}
    for n in IDLE_CYCLES:
        for r in RECEIVERS:
            t, se = est[n][r]
            ref_len, var_len = (sum(x) / len(x) for x in lengths[n][r])
            ratio = var_len / ref_len if ref_len else math.nan
            lines.append(f"  q{r} none -> {n * 20:>3} ns: {t:+7.1f} +- {se:.1f} deg, length x {ratio:.3f}")
            metrics["turns"][f"{n * 20}ns/q{r}"] = {"turn": t, "se": se, "ratio": ratio, "repeats": turns[n][r]}
    R = IDLE_RULES
    lines.append(f"Rule, per receiver: unwrap the turns in steps of 100 ns (UNCLEAR if a step exceeds "
                 f"{R['step_max_deg']:g} deg), fit a line (UNCLEAR if its RMS residual exceeds {R['resid_max_deg']:g} "
                 f"deg or the frequency's error {R['se_max_khz']:g} kHz; UNCLEAR if the 800 ns turn lies more than "
                 f"{R['step5_max_deg']:g} deg from step 5's); ALIAS k if the fitted frequency lies within "
                 f"{R['alias_tol_khz']:g} kHz of (800 ns turn + 360 k) / 800 ns")
    verdicts = {}
    for r in RECEIVERS:
        raw = [est[n][r][0] for n in IDLE_CYCLES]
        steps, unwrapped, prev = [], [], 0.0
        for t in raw:
            step = _wrap(t - prev)
            steps.append(step)
            prev = prev + step
            unwrapped.append(prev)
        ts = [n * 20e-3 for n in IDLE_CYCLES]  # us
        a, slope, slope_se, resid = _line(ts, unwrapped, [est[n][r][1] for n in IDLE_CYCLES])
        f, f_se = slope / 360 * 1e3, slope_se / 360 * 1e3  # kHz
        turn800 = est[IDLE_LONGEST][r][0]
        verdict, k = idle_verdict(steps, resid, f, f_se, turn800, IDLE_STEP5_800[r])
        verdicts[r] = verdict.split(":")[0]  # "ALIAS -1" or "UNCLEAR"
        lines.append(f"  q{r}: unwrapped {' '.join(f'{p:+.0f}' for p in unwrapped)} deg; line: {a:+.1f} deg at 0, "
                     f"{f:+.0f} +- {f_se:.0f} kHz, RMS {resid:.1f} deg; 800 ns turn {turn800:+.1f} (step 5 "
                     f"{IDLE_STEP5_800[r]:+.1f}): {verdict}")
        m, k2, k3 = STEP5_K[r]
        gap_direct = est[30][r][0]
        gap_line = _wrap(slope * 0.6)
        lines.append(f"      descriptive: intercept {a:+.1f} deg (step 5 suggests {IDLE_STEP5_PHI0[r]:+.1f}); 600 ns "
                     f"turn {gap_direct:+.1f} measured, {gap_line:+.1f} by the line's slope; step 5's second run "
                     f"(time only): meas->k2 {_wrap(m + gap_direct):+.1f} / {_wrap(m + gap_line):+.1f} (seen {k2:+.1f}), "
                     f"meas->k3 {_wrap(2 * (m + gap_direct)):+.1f} / {_wrap(2 * (m + gap_line)):+.1f} (seen {k3:+.1f})")
        metrics["receivers"][f"q{r}"] = {"unwrapped": unwrapped, "intercept": a, "khz": f, "khz_se": f_se,
                                         "rms": resid, "turn_800": turn800, "alias": k,
                                         "verdict": verdicts[r].split()[0]}
    main, other = RECEIVERS
    lines.append(f"Answer (q{main}): {verdicts[main]}; q{other}: {verdicts[other]}")
    metrics["answer"] = verdicts[main]
    return lines, metrics
