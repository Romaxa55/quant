"""Step 4: a beacon with the time, heard before and after."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timezone

from qiskit import QuantumCircuit

from qlab.whisper.controls import CONTROL_SIGMA
from qlab.whisper.core import NEAR, RECEIVERS, circuit, from_bits, p0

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
