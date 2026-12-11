"""Step 3b: does measuring q3 turn q6 differently from measuring q5."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qiskit import QuantumCircuit

from qlab.whisper.core import FAR, NEAR, RECEIVERS, circuit
from qlab.whisper.helpers import _bitk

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
