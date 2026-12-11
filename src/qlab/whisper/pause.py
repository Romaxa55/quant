"""Step 5: measurement or pause. Is the turn the time a measurement takes."""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

from qiskit import QuantumCircuit

from qlab.whisper.core import CAL_BASES, NEAR, RECEIVERS, WIDTH, Vector
from qlab.whisper.helpers import _exp, _wrap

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
