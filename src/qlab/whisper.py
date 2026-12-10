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


def decoder(cal: dict[str, dict[int, Vector]]) -> dict[int, tuple[float, float]]:
    """Per receiver: decoder angle (deg) and the expected error per shot."""
    out = {}
    for r in RECEIVERS:
        d = cal["near"][r].z - cal["far"][r].z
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
