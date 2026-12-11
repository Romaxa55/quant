"""Step 6: the receivers' idle frequency from pauses of 100 ... 800 ns."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qiskit import QuantumCircuit

from qlab.whisper.core import CAL_BASES, RECEIVERS, WIDTH, Vector
from qlab.whisper.helpers import _exp, _wrap
from qlab.whisper.pause import _pause_mean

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
