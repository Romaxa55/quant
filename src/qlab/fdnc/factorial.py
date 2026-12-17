"""Run 8 (docs/kalai/run-8.md): what the joint part of the untwirled copies needs. Four families of copies, A=|0>:
with or without CX(A,M) and CX(M,B), with M measured or A, M, B waiting as long instead (Setting.m_pattern keeps M's
state distributed alike; Setting.e_pattern, a fixed echo of B without the CX, leaves B's echo tied to M's state only
where CX(M,B) ties them). lam of
each family; lam of the full round split into four parts (idle, what M's measurement adds, what the CX add, what they
add only together); and, where M is measured, lam given a linear model of M's own record."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict

import numpy as np

from qlab.fdnc.checks import _phase_bell_check
from qlab.fdnc.data import _prep_key
from qlab.fdnc.fmt import _down, _sigma, _up
from qlab.fdnc.schemas import COPIES_MIN, FACTORIAL, Setting
from qlab.fdnc.stats import P_FLAG, _stats, satterthwaite, t_quantile
from qlab.fdnc.twirl import (
    DRIFT_RELEVANT,
    Mixture,
    _family,
    _fit_fixed,
    _homogeneity,
    _lag,
    _lag_slope,
    _mixture_curve,
    _reading,
    _slope_dof,
    _t_sig,
)
from qlab.fdnc.witness import Result, _zx

LABELS = {"fx-gate-mid": "CX + M measured", "fx-mid": "M measured, no CX", "fx-gate": "CX, M waits",
          "fx-idle": "no CX, M waits"}
# lam(CX + M measured) = idle + measurement + gates + together: each part a combination of the families' lam
PARTS = (
    ("idle", "idle: A, M and B wait (no CX, no measurement)", {"fx-idle": 1}),
    ("measurement", "M's measurement adds (no CX): lam(M measured, no CX) - lam(idle)", {"fx-mid": 1, "fx-idle": -1}),
    ("gates", "the CX add (M waits): lam(CX, M waits) - lam(idle)", {"fx-gate": 1, "fx-idle": -1}),
    ("together", "only together: lam(CX + M measured) - lam(M measured) - lam(CX, M waits) + lam(idle)",
     {"fx-gate-mid": 1, "fx-mid": -1, "fx-gate": -1, "fx-idle": 1}),
)
PART_SIGMA = 3.0  # a part names a source in the verdict from this many sigma (four parts are read)
RECORD_READ_SIGMA = 3.0  # the record's share of lam is read only when that lam itself is this clear
CARRIED_SHARE = 0.5  # M's record "carries" lam if removing what it predicts takes away more than this share
IDENTICAL = "fx-gate-mid"  # identical copies, the full round: drift between circuits is checked on it
SAME_CIRCUIT = (IDENTICAL, "fx-mid")  # copies with no pattern of M's state: their spread is drift (printed)
LAG_SIGMA = 3.0  # outcomes correlated across consecutive shots beyond this: bursts or fast drift, the family blocked
TURN_STEP = 0.05  # degrees: B's turn per round is fitted on a grid of this step


def _bounds(value: float, se: float, dof: float) -> tuple[str, str, str]:
    """Printed 95% bounds (outward-rounded) and the outcome decided on them."""
    half = t_quantile(0.025, dof) * se
    lo, hi = _down(value - half, 5), _up(value + half, 5)
    outcome = "positive" if float(lo) > 0 else "negative" if float(hi) < 0 else "not resolved"
    return lo, hi, outcome


def _net_windows(echo: np.ndarray) -> np.ndarray:
    """Per shot, B's net count of unrefocused windows given its echoes (1 = B gets an X in that round). The phase B
    gathers in round i's window turns sign with every echo after it, so a phase per window adds up to (this count) x
    (that phase)."""
    after = np.cumsum(echo[:, ::-1], axis=1)[:, ::-1] - echo  # echoes in rounds after i
    return (1 - 2 * (after % 2)).sum(axis=1)


def _echo_count(mm: np.ndarray) -> np.ndarray:
    """_net_windows in fx-gate-mid: CX(M,B) gives B an X (an echo) in round j when M is in |1>, i.e. when M's outcome
    in round j - 1 was 1 (never in round 1)."""
    echo = np.zeros_like(mm, dtype=np.int64)
    echo[:, 1:] = mm[:, :-1]
    return _net_windows(echo)


def _turn_fit(cells: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """B's turn per round in degrees, from <x_B | n> = a_k cos(n phi) at each k (n: B's net count of unrefocused
    windows, a_k free): least squares over a grid on [0, 90] degrees. cells: per k, (n values, mean x_B, shots)."""
    grid = np.radians(np.arange(0.0, 90.0 + TURN_STEP / 2, TURN_STEP))
    sse = np.zeros_like(grid)
    for n, mx, w in cells:
        c = np.cos(np.outer(grid, n))
        den = (c * c * w).sum(axis=1)
        a = np.divide((c * mx * w).sum(axis=1), den, out=np.zeros_like(den), where=den > 0)
        sse += (w * (mx - a[:, None] * c) ** 2).sum(axis=1)
    return float(np.degrees(grid[np.argmin(sse)]))


def _b_turn(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str) -> tuple[float, float, int]:
    """(B's turn per round in degrees, its error, copies) in a family with CX, from x_B against B's net count of
    unrefocused windows at k >= 2 (at k = 1 every shot has one window): per shot from M's record in fx-gate-mid, per
    copy from m_pattern in fx-gate (CX(M,B) echoes B in the rounds M is in |1>). Error: jackknife over copy numbers,
    copy t of every preparation and k left out together."""
    acc: dict[int, dict[int, dict[int, list[float]]]] = {}  # copy -> k -> n -> [sum of x_B, shots]
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant or s.rounds < 2:
            continue
        _, x = _zx(s, arr, "B")
        if s.mid_measured:
            n = _echo_count(arr[:, :s.n_mid].astype(np.int64))
        else:
            n = _net_windows(np.tile(np.array(s.m_pattern, dtype=np.int64), (len(arr), 1)))
        cell = acc.setdefault(s.instance, {}).setdefault(s.rounds, {})
        for v in np.unique(n):
            sel = n == v
            e = cell.setdefault(int(v), [0.0, 0])
            e[0] += float(x[sel].sum())
            e[1] += int(sel.sum())

    def cells(drop: int | None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        tot: dict[int, dict[int, list[float]]] = {}
        for t, by_k in acc.items():
            if t == drop:
                continue
            for k, by_n in by_k.items():
                for v, (sx, c) in by_n.items():
                    e = tot.setdefault(k, {}).setdefault(v, [0.0, 0])
                    e[0] += sx
                    e[1] += c
        out = []
        for _, by_n in sorted(tot.items()):
            ns = sorted(by_n)
            w = np.array([by_n[v][1] for v in ns], dtype=np.float64)
            out.append((np.array(ns, dtype=np.float64), np.array([by_n[v][0] for v in ns]) / w, w))
        return out

    ts = sorted(acc)
    if len(ts) < 2:
        return math.nan, math.nan, len(ts)
    jk = np.array([_turn_fit(cells(t)) for t in ts])
    se = math.sqrt((len(ts) - 1) / len(ts) * float(((jk - jk.mean()) ** 2).sum()))
    return _turn_fit(cells(None)), se, len(ts)


def _turn_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], parts: dict[str, dict], lines: list[str],
                metrics: dict) -> None:
    """Secondary (docs/kalai/run-8.md), description: B's turn per round with CX and M measured against CX and M
    waiting. A common cause through B's echo (which CX(M,B) ties to M's state) grows about as the square of that turn;
    if the turns differ, it does not cancel in 'together' and leaves about c (1 - r^2) there, r the ratio of the turns
    (waiting over measured), c that common cause in the full round, estimated as minus what the model of M's record
    takes away from it (record line above). c holds everything that model predicts, not only the echo path, and M's
    readout errors bias c and the measured turn: the estimate is a scale, not an exact correction. The plan's rule: if
    the verdict names 'together' and 'together' less the estimate is under PART_SIGMA (t tail, 'together's dof),
    'together' is not separated from this path."""
    (pm, pm_se, nm), (pw, pw_se, nw) = _b_turn(settings, bits, IDENTICAL), _b_turn(settings, bits, "fx-gate")
    out: dict = {"measured": pm, "measured_se": pm_se, "waiting": pw, "waiting_se": pw_se}
    lines.append(f"  B's turn per round: {LABELS[IDENTICAL]} {pm:.2f} +- {pm_se:.2f} deg ({nm} copies), "
                 f"{LABELS['fx-gate']} {pw:.2f} +- {pw_se:.2f} deg ({nw} copies) (1 sigma)")
    rec = metrics.get("record", {}).get(IDENTICAL)
    together = parts.get("together", {})
    if not (rec and "value" in together and pm > 0 and all(map(math.isfinite, (pm, pm_se, pw, pw_se)))):
        out["reading"] = ("not computed (a turn, the record line or 'together' is missing): the rule is not applied, "
                          "'together' is not checked on this path")
        lines.append(f"      echo path into 'together': {out['reading']}")
        metrics["b_turn"] = out
        return
    r2 = (pw / pm) ** 2
    r2_se = 2 * r2 * math.hypot(pm_se / pm, pw_se / pw) if pw > 0 else 2 * pw_se * pw / pm ** 2
    c, c_se = -rec["diff"], rec["diff_se"]
    leak = c * (1 - r2)
    leak_se = math.hypot((1 - r2) * c_se, c * r2_se)
    rest, rest_se = together["value"] - leak, math.hypot(together["se"], leak_se)
    rest_sig = _t_sig(rest, rest_se, together["dof"])
    if not (metrics.get("verdict", "").startswith("SOURCE") and together["sigma"] >= PART_SIGMA):
        reading = "the rule is not applied: the verdict does not name 'together' as a source"
    elif rest_sig >= PART_SIGMA:
        reading = f"'together' stays at least {PART_SIGMA:g} sigma without the echo path"
    else:
        reading = "'together' is not separated from the echo common cause at different B turns"
    out.update(r2=r2, r2_se=r2_se, c=c, c_se=c_se, leak=leak, leak_se=leak_se, together_less_leak=rest,
               together_less_leak_se=rest_se, together_less_leak_sigma=rest_sig, reading=reading)
    lines.append(f"      (ratio)^2 {r2:.3f} +- {r2_se:.3f}; common cause through M's record in the full round c = "
                 f"{c:+.5f} +- {c_se:.5f}; echo path into 'together' about c (1 - ratio^2) = {leak:+.5f} +- "
                 f"{leak_se:.5f} (1 sigma, statistical only); 'together' less it {rest:+.5f} +- {rest_se:.5f}, "
                 f"{_sigma(rest_sig, '+')} sigma ({together['dof']:.0f} dof) -> {reading}")
    metrics["b_turn"] = out


def _record_design(mm: np.ndarray, echo: bool = True) -> np.ndarray:
    """A linear model of M's record: a constant, every outcome, every product of consecutive outcomes, and with echo
    one column per value of B's net echo count (_echo_count; in fx-gate-mid the main known path from M's record to
    x_B, through B's phase; in fx-mid B's echo is fixed, not the record). Columns may be collinear:
    _given_record counts the rank."""
    k = mm.shape[1]
    cols = [np.ones(len(mm))] + [mm[:, i] for i in range(k)] + [mm[:, i] * mm[:, i + 1] for i in range(k - 1)]
    if echo:
        e = _echo_count(mm.astype(np.int64))
        cols += [(e == v).astype(np.float64) for v in np.unique(e)[1:]]
    return np.column_stack(cols).astype(np.float64)


def _given_record(z: np.ndarray, x: np.ndarray, mm: np.ndarray, echo: bool = True) -> tuple[float, float]:
    """(raw, given M's record) covariance of z and x in one circuit, both / (<z><x>). Given the record: z and x each
    regressed on _record_design (least squares), covariance of the residuals with n - rank in the denominator. This
    removes a common cause through what the model of the record predicts (A and B flipping apart, each depending on
    M); a joint event that is merely likelier with some record stays."""
    zx = z.mean() * x.mean()
    raw = float(np.cov(z, x)[0, 1]) / zx
    d = _record_design(mm.astype(np.float64), echo)
    rz = z - d @ np.linalg.lstsq(d, z, rcond=None)[0]
    rx = x - d @ np.linalg.lstsq(d, x, rcond=None)[0]
    return raw, float(rz @ rx) / (len(z) - np.linalg.matrix_rank(d)) / zx


def _longest_run(mm: np.ndarray) -> np.ndarray:
    """Per shot, the longest run of consecutive 1s in M's record."""
    best = cur = np.zeros(len(mm), dtype=np.int64)
    for i in range(mm.shape[1]):
        cur = np.where(mm[:, i] == 1, cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def _longest_run_iid(k: int, p: float, run: int) -> float:
    """P(the longest run of 1s in k independent outcomes, each 1 with probability p, is >= run): exact, by states
    'length of the current run' (absorbing once it reaches run)."""
    dist = np.zeros(run + 1)
    dist[0] = 1.0
    for _ in range(k):
        new = np.zeros(run + 1)
        new[0] = (1 - p) * dist[:run].sum()
        new[1:run + 1] = p * dist[:run]
        new[run] += dist[run]
        dist = new
    return float(dist[run])


def stuck_run(k: int) -> int:
    """A record is 'stuck' when it has a run of 1s at least this long: 6 of 8, 3 of 4, 2 of 2."""
    return max(2, math.ceil(0.75 * k))


def _stuck_split(z: np.ndarray, x: np.ndarray, mm: np.ndarray) -> tuple[float, float, float, float]:
    """(share of stuck shots, its value for independent outcomes with this record's P(1), cov/<zx> in the
    stuck shots, in the rest). A joint event that leaks M (and leaves it reading 1) would put its covariance in the
    stuck shots."""
    k = mm.shape[1]
    stuck = _longest_run(mm) >= stuck_run(k)
    out = [float(stuck.mean()), _longest_run_iid(k, float(mm.mean()), stuck_run(k))]
    for sel in (stuck, ~stuck):
        if sel.sum() < 30:
            out.append(math.nan)
            continue
        out.append(float(np.cov(z[sel], x[sel])[0, 1]) / (z[sel].mean() * x[sel].mean()))
    return tuple(out)


def _memory_one(mm: np.ndarray) -> dict[str, tuple[float, float]]:
    """P(1|1) - P(1|0) and P(1|11) - P(1|01) in one array of records, with binomial 1-sigma errors."""
    out = {}
    pairs = []
    if mm.shape[1] >= 2:
        prev, nxt = mm[:, :-1].ravel(), mm[:, 1:].ravel()
        pairs.append(("first", nxt, prev == 1, prev == 0))
    if mm.shape[1] >= 3:
        p2, p1, nx = mm[:, :-2].ravel(), mm[:, 1:-1].ravel(), mm[:, 2:].ravel()
        pairs.append(("second", nx, (p2 == 1) & (p1 == 1), (p2 == 0) & (p1 == 1)))
    for key, nxt, one, zero in pairs:
        a1, a0 = nxt[one].mean(), nxt[zero].mean()
        out[key] = (float(a1 - a0), math.sqrt(a1 * (1 - a1) / one.sum() + a0 * (1 - a0) / zero.sum()))
    return out


def _record_memory(mms: Sequence[np.ndarray]) -> dict[str, tuple[float, float]]:
    """_memory_one of each circuit, then the mean over circuits with its error from their spread (pooling circuits
    would turn differences of P(1) between them into memory); one circuit: its binomial error. Both are 0 under any
    Pauli noise: M enters every measurement in a computational state."""
    per = [_memory_one(np.asarray(mm).astype(np.int8)) for mm in mms]
    if len(per) == 1:
        return per[0]
    out = {}
    for key in per[0] if per else ():
        vals = np.array([p[key][0] for p in per])
        out[key] = (float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(len(vals))))
    return out


def _record_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, ks: Sequence[int],
                  weight_se: dict[int, float], lines: list[str], metrics: dict, label: str | None = None,
                  echo: bool | None = None, who: str = "M", memory: bool = True, stuck: bool = True) -> None:
    """Secondary (docs/kalai/run-8.md): lam with and without what the linear model of the record predicts, the
    record's memory and the shots where the read qubit looks stuck. weight_se: the family's shot-noise errors (fixed
    weights). label, echo: run 8's (LABELS; B's echo count where the CX ties it to M) unless given; who: the qubit read
    (run 9: M or another qubit); memory, stuck: print those lines (they need a record that is random in every round)."""
    label = LABELS[variant] if label is None else label
    echo = variant == IDENTICAL if echo is None else echo
    by_cell: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
    mms: dict[int, list[np.ndarray]] = {k: [] for k in ks}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant:
            continue
        z, x = _zx(s, arr, "B")
        by_cell.setdefault((s.rounds, s.sa, s.sb), {})[s.instance] = _given_record(z, x, arr[:, :s.n_mid], echo)
        mms[s.rounds].append(arr[:, :s.n_mid])
    series = {name: ({}, {}) for name in ("raw", "given", "diff", "test")}  # name -> (y_k, se_k)
    sizes = {}
    for k in ks:
        cells = [c for key, c in by_cell.items() if key[0] == k]
        ts = sorted(set.intersection(*(set(c) for c in cells)))
        # copy t of every preparation together, as the jackknife of the mixture leaves copy numbers out
        pooled = np.array([np.mean([c[t] for c in cells], axis=0) for t in ts])  # copies x (raw, given)
        cols = {"raw": pooled[:, 0], "given": pooled[:, 1], "diff": pooled[:, 1] - pooled[:, 0],
                "test": pooled[:, 1] - (1 - CARRIED_SHARE) * pooled[:, 0]}
        for name, col in cols.items():
            series[name][0][k] = float(col.mean())
            series[name][1][k] = float(col.std(ddof=1) / math.sqrt(len(col)))
        sizes[k] = len(ts)
    fits = {name: _fit_fixed(ks, y, se, weight_se) for name, (y, se) in series.items()}
    dofs = {name: _slope_dof(ks, se, weight_se, sizes) for name, (_, se) in series.items()}
    raw, given, dfit, test = fits["raw"], fits["given"], fits["diff"], fits["test"]
    lo, hi, outcome = _bounds(dfit.slope, dfit.slope_se, dofs["diff"])
    tlo, thi, _ = _bounds(test.slope, test.slope_se, dofs["test"])
    raw_sig = _t_sig(raw.slope, raw.slope_se, dofs["raw"])
    share = f"{1 - CARRIED_SHARE:.0%}"
    if not (math.isfinite(raw_sig) and raw_sig >= RECORD_READ_SIGMA):
        reading = (f"not read: the per-circuit lam without the record is {_sigma(raw_sig, '+')} sigma "
                   f"(needs >= {RECORD_READ_SIGMA:g})")
    elif float(thi) < 0:
        reading = f"given the record less than {share} of lam is left: the model of the record predicts most of it"
    elif float(tlo) > 0:
        reading = f"given the record more than {share} of lam is left: the model of the record predicts less than half"
    else:
        reading = "not resolved"
    lines.append(f"  {label}: per-circuit lam {raw.slope:+.5f} +- {raw.slope_se:.5f}, given the model of {who}'s record "
                 f"{given.slope:+.5f} +- {given.slope_se:.5f} (1 sigma); given minus raw {dfit.slope:+.5f}, 95% "
                 f"[{lo}, {hi}] ({dofs['diff']:.0f} dof); given - {1 - CARRIED_SHARE:g} raw {test.slope:+.5f}, 95% "
                 f"[{tlo}, {thi}] -> {reading}")
    kmax = max(ks)
    mem = _record_memory(mms[kmax]) if mms[kmax] and memory else {}
    if mem:
        lines.append(f"      {who}'s record at k={kmax}: P(1|1)-P(1|0) and P(1|11)-P(1|01) = "
                     + "  ".join(f"{name} {v:+.4f} +- {e:.4f}" for name, (v, e) in mem.items())
                     + " (1 sigma, spread of circuits; 0 under any Pauli noise)")
    split = np.array([_stuck_split(*_zx(s, arr, "B"), arr[:, :s.n_mid]) for s, arr in zip(settings, bits, strict=True)
                      if stuck and s.variant == variant and s.rounds == kmax])
    good = np.isfinite(split).all(axis=1) if len(split) else np.zeros(0, bool)
    stuck = {}
    if good.sum() >= 2:
        sp = split[good]
        d = sp[:, 2] - sp[:, 3]
        stuck = {"run": stuck_run(kmax), "share": float(sp[:, 0].mean()), "share_iid": float(sp[:, 1].mean()),
                 "cov_stuck": float(sp[:, 2].mean()), "cov_rest": float(sp[:, 3].mean()), "diff": float(d.mean()),
                 "diff_se": float(d.std(ddof=1) / math.sqrt(len(d)))}
        lines.append(f"      k={kmax}, shots with a run of >= {stuck['run']} ones in {who}'s record: {stuck['share']:.4f} "
                     f"(independent outcomes {stuck['share_iid']:.4f}); cov/<zx> there {stuck['cov_stuck']:+.4f}, "
                     f"in the rest {stuck['cov_rest']:+.4f}, difference {stuck['diff']:+.4f} +- {stuck['diff_se']:.4f}"
                     " (1 sigma, spread of circuits)")
    metrics.setdefault("record", {})[variant] = {
        "lam_raw": raw.slope, "lam_raw_se": raw.slope_se, "lam_given": given.slope, "lam_given_se": given.slope_se,
        "diff": dfit.slope, "diff_se": dfit.slope_se, "diff_dof": dofs["diff"], "lower95": float(lo),
        "upper95": float(hi), "outcome": outcome, "test": test.slope, "test_se": test.slope_se,
        "test_lower95": float(tlo), "test_upper95": float(thi), "reading": reading, "y_raw": series["raw"][0],
        "y_given": series["given"][0], "memory_kmax": mem, "stuck": stuck}


def _spam_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], window: int, lines: list[str],
                flags: list[str]) -> None:
    """The no-gate diagnostic of a run of copies (runs 8, 9)."""
    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")


def _family_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], v: str, label: str, ks: Sequence[int],
                  preps: Sequence[tuple[int, int]], window: int, spam_by: dict, same_circuit: bool, drift_flag: bool,
                  lines: list[str], metrics: dict, flags: list[str], blocked: dict[str, list[str]],
                  notes: dict[str, list[str]], lag_bits: Sequence[np.ndarray] | None = None,
                  lag_slope: bool = False) -> Mixture | None:
    """One family of a run of copies (runs 8, 9): the mixture of its copies, its checks and its lines. same_circuit:
    its copies are one circuit (their spread is drift); drift_flag: drift between them blocks every reading.
    lag_bits: the shots the next-shot covariance is taken from where bits keep only some of them (run 11: every shot,
    consecutive in time). lag_slope (run 11): the family is blocked on the next-shot covariance's slope over k (more
    than LAG_SIGMA sigma and more than DRIFT_RELEVANT of lam's error), not on its level."""
    by, raw = _family(settings, bits, v, window)
    raw_lag = raw if lag_bits is None else _family(settings, lag_bits, v, window)[1]
    try:
        cur = _mixture_curve({**by, **spam_by}, preps, [0, *ks], label, COPIES_MIN)
    except ValueError as exc:
        blocked[v].append(f"no usable fit: {exc}")
        lines.append(f"{label} ({v}): no usable fit: {exc}")
        return None
    per, dropped, homog_p = _homogeneity(by, preps, ks, label, COPIES_MIN)
    lag, lag_se = _lag(raw_lag, window)
    ls, ls_se = _lag_slope(raw_lag, window) if lag_slope else (math.nan, math.nan)
    pos = [k for k in ks if k >= 1]
    d = _fit_fixed(pos, cur.between, cur.between_se, cur.shot_se)
    dsig = _t_sig(d.slope, d.slope_se, _slope_dof(pos, cur.between_se, cur.shot_se, cur.instances))
    lines.append(f"{label} ({v}): lam = {cur.lam:+.5f} +- {t_quantile(0.025, cur.dof) * cur.lam_se:.5f} (95%, "
                 f"{cur.dof:.0f} dof)   fit chi2/dof = {cur.fit.chi2:.1f}/{cur.fit.dof}   ["
                 + "  ".join(f"k={k}: {cur.y[k]:+.4f}" for k in sorted(cur.y)) + "]")
    lines.append(f"    copies per preparation: {min(n for k, n in cur.instances.items() if k)} at k >= 1; <z x>: "
                 + "  ".join(f"k={k}: {cur.zx[k]:.3f}" for k in sorted(cur.zx)))
    lines.append("    per preparation " + "  ".join(f"{key}: {val:+.5f}" for key, (val, _) in per.items())
                 + f"   homogeneity p = {homog_p:.2g}   next-shot covariance {lag:+.5f} +- {lag_se:.5f}"
                 + (f", its slope over k {ls:+.6f} +- {ls_se:.6f} ({_sigma(ls / ls_se, '+')} sigma)" if lag_slope
                    and ls_se > 0 else ", its slope over k not computed" if lag_slope else "")
                 + f"   {'drift' if same_circuit else 'spread of the copies (they differ by pattern)'} between "
                 f"circuits {d.slope:+.5f} +- {d.slope_se:.5f} per round ({_sigma(dsig, '+')} sigma)")
    if dropped:
        lines.append(f"    (homogeneity test leaves out the decayed {'; '.join(dropped)})")
    if cur.fit.dof > 0 and cur.fit.p < P_FLAG:
        notes[v].append(f"lam does not grow linearly with k (fit p = {cur.fit.p:.2g})")
    if not math.isnan(homog_p) and homog_p < P_FLAG:
        notes[v].append(f"lam differs between preparations (p = {homog_p:.2g})")
    if lag_slope:
        if not (math.isfinite(ls) and math.isfinite(ls_se) and ls_se > 0):
            blocked[v].append("the next-shot covariance's slope over k could not be computed")
        elif abs(ls) > LAG_SIGMA * ls_se and abs(ls) > DRIFT_RELEVANT * cur.lam_se:
            blocked[v].append(f"the next-shot covariance changes with k ({_sigma(ls / ls_se, '+')} sigma, {ls:+.6f} "
                              f"per round, more than {DRIFT_RELEVANT} of lam's error): bursts or drift faster than the "
                              "window that grow with k")
    elif lag_se > 0 and abs(lag) > LAG_SIGMA * lag_se:
        blocked[v].append(f"outcomes correlate across consecutive shots ({_sigma(lag / lag_se, '+')} sigma): "
                          "bursts or drift faster than the window")
    if drift_flag:  # identical copies: their means differ only by drift (and shot noise)
        if not math.isfinite(dsig):
            flags.append(f"drift between circuits could not be computed ({label}, identical copies)")
        elif abs(dsig) > 3 and abs(d.slope) > DRIFT_RELEVANT * cur.lam_se:
            flags.append(f"identical copies ({label}) drift together between circuits "
                         f"({_sigma(dsig, '+')} sigma, {d.slope:+.5f} per round, more than {DRIFT_RELEVANT} of "
                         "their lam's error): the order is shuffled, so such drift enters every family")
    if not (math.isfinite(cur.lam) and math.isfinite(cur.lam_se) and cur.lam_se > 0):
        blocked[v].append("lam or its error is not a number, or the error is 0")
    metrics[v] = {"lam": cur.lam, "lam_se": cur.lam_se, "lam_dof": cur.dof, "fit": asdict(cur.fit),
                  "fit_p": cur.fit.p, "y": cur.y, "y_se": cur.se, "zx": cur.zx, "between": cur.between,
                  "between_se": cur.between_se, "instances": cur.instances, "per_preparation": per,
                  "homogeneity_p": homog_p, "lag_cov": lag, "lag_cov_se": lag_se,
                  **({"lag_slope": ls, "lag_slope_se": ls_se} if lag_slope else {}),
                  "drift": {"slope": d.slope, "slope_se": d.slope_se, "sigma": dsig},
                  "blocked": blocked[v], "notes": notes[v]}
    return cur


def _alone_lines(families: Sequence[str], labels: dict[str, str], curves: dict[str, Mixture],
                 blocked: dict[str, list[str]], notes: dict[str, list[str]], lines: list[str], metrics: dict) -> None:
    lines.append("Each family alone:")
    for v in families:
        if v not in curves:
            continue
        sig, hi, text = _reading(curves[v])
        metrics[v].update(sigma=sig, upper95=hi)
        lines.append(f"  {labels[v]:18s}: {text}")
        lines += [f"      blocked: {f}" for f in blocked[v]] + [f"      note (blocks nothing): {f}" for f in notes[v]]


def _part_lines(defs: Sequence[tuple[str, str, dict[str, int]]], labels: dict[str, str], curves: dict[str, Mixture],
                flags: list[str], blocked: dict[str, list[str]], lines: list[str]) -> dict[str, dict]:
    """Each (key, words, {family: coefficient}) of defs: that combination of the families' lam, its error (families
    independent), Satterthwaite dof, 95% bounds and the outcome on them; withheld where a family is blocked."""
    parts: dict[str, dict] = {}
    for key, text, coef in defs:
        bad = [f"{labels[v]}: {f}" for v in coef for f in blocked[v]] + [f"{labels[v]}: no fit" for v in coef
                                                                         if v not in curves and not blocked[v]]
        if flags or bad:
            lines.append(f"  {key:11s} withheld: " + "; ".join(flags + bad))
            parts[key] = {"withheld": flags + bad}
            continue
        value = sum(c * curves[v].lam for v, c in coef.items())
        se = math.sqrt(sum((c * curves[v].lam_se) ** 2 for v, c in coef.items()))
        nu = satterthwaite(((c * curves[v].lam_se) ** 2, curves[v].dof) for v, c in coef.items())
        lo, hi, outcome = _bounds(value, se, nu)
        sig = _t_sig(value, se, nu)
        parts[key] = {"value": value, "se": se, "dof": nu, "lower95": float(lo), "upper95": float(hi),
                      "outcome": outcome, "sigma": sig}
        lines.append(f"  {key:11s} {value:+.5f}, 95% [{lo}, {hi}] ({nu:.0f} dof), {_sigma(sig, '+')} sigma: "
                     f"{outcome}   ({text})")
    return parts


def _analyze_factorial(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                       window: int) -> Result:
    """Run 8; analyze calls it when the run has FACTORIAL circuits."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    if len(preps) < 2 or any(sa for sa, _ in preps):
        raise ValueError(f"run 8 needs spam copies in at least two A=|0> preparations, got {preps}")
    for v in FACTORIAL:
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the no-gate ones {preps}")
    extra = sorted({s.variant for s in settings} - {"spam", "bellp-mediated", *FACTORIAL})
    if extra:
        raise ValueError(f"run 8 has no {', '.join(extra)} circuits")
    ks = sorted({s.rounds for s in settings if s.variant == FACTORIAL[0]})
    if any(sorted({s.rounds for s in settings if s.variant == v}) != ks for v in FACTORIAL):
        raise ValueError("the four families must have the same k")

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly.",
             "Run 8: where the joint part of the untwirled copies comes from. A=|0>; with or without CX(A,M), "
             "CX(M,B); M measured, or A, M and B waiting as long (wait 40 cycles = 800 ns); where M is not measured "
             "its state follows a pattern per copy; where there is no CX, B gets a fixed echo (X in rounds 2, 4, 6).",
             "lam = joint flip weight per round: covariance of the mixture of a family's copies, slope over k >= 1, "
             "error from the spread between copies (jackknife).",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}."]
    metrics: dict = {"triple": [a, m, b], "window": window, "run": "factorial",
                     "preparations": [_prep_key(*p) for p in preps]}
    flags: list[str] = []  # block every reading
    blocked: dict[str, list[str]] = {v: [] for v in FACTORIAL}  # block the parts that use the family
    notes: dict[str, list[str]] = {v: [] for v in FACTORIAL}  # printed, block nothing

    ok = _phase_bell_check("bellp-mediated", settings, bits, lines, metrics)
    if ok is None:
        lines.append("Entanglement check: no bellp-mediated circuits in this run (descriptive only in run 8).")

    _spam_lines(settings, bits, window, lines, flags)
    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for v in FACTORIAL:
        cur = _family_lines(settings, bits, v, LABELS[v], ks, preps, window, spam_by, v in SAME_CIRCUIT,
                            v == IDENTICAL, lines, metrics, flags, blocked, notes)
        if cur is not None:
            curves[v] = cur
    _alone_lines(FACTORIAL, LABELS, curves, blocked, notes, lines, metrics)

    lines.append("lam(CX + M measured) = idle + measurement + gates + together (95%, outcome on the printed bounds):")
    parts = _part_lines(PARTS, LABELS, curves, flags, blocked, lines)
    metrics["parts"] = parts
    lines.append(_verdict(curves, parts, flags, blocked))
    metrics["verdict"] = lines[-1]

    lines.append("Secondary: lam given a linear model of M's record (z_A and x_B regressed, per circuit, on M's "
                 "outcomes, products of consecutive outcomes and, with the CX, B's net echo count; k >= 1, no k=0):")
    for v in FACTORIAL:
        if Setting(v, 1).mid_measured and v in curves:
            pos = [k for k in ks if k >= 1]
            _record_lines(settings, bits, v, pos, {k: curves[v].shot_se[k] for k in pos}, lines, metrics)
    if IDENTICAL in curves and "fx-gate" in curves:
        lines.append("Secondary: B's turn per round from x_B against B's net count of unrefocused windows (k >= 2; "
                     "description):")
        _turn_lines(settings, bits, parts, lines, metrics)
    metrics.update(flags=flags)
    return Result(lines, metrics)


def _verdict(curves: dict[str, Mixture], parts: dict[str, dict], flags: list[str],
             blocked: dict[str, list[str]]) -> str:
    """The plan's reading of the decomposition (docs/kalai/run-8.md, rules)."""
    if flags:
        return "NO VERDICT: " + "; ".join(flags)
    full = "fx-gate-mid"
    if blocked[full] or full not in curves:
        return "NO VERDICT: the full round (CX + M measured) is blocked or has no fit: " + "; ".join(blocked[full])
    sig, _, _ = _reading(curves[full])
    if not (math.isfinite(sig) and sig >= 3):
        return (f"NOT REPLICATED: lam of the full round is {_sigma(sig, '+')} sigma (needs >= 3): there is nothing to "
                "decompose")
    if any("withheld" in p for p in parts.values()):
        return "NO VERDICT on the decomposition: " + ", ".join(k for k, p in parts.items() if "withheld" in p) + \
            " withheld (above)"
    if any(not math.isfinite(p["sigma"]) for p in parts.values()):
        return "NO VERDICT on the decomposition: a part has no finite sigma"
    pos = [k for k, p in parts.items() if p["sigma"] >= PART_SIGMA]
    neg = [k for k, p in parts.items() if p["sigma"] <= -PART_SIGMA]
    tail = f"; below zero at {PART_SIGMA:g} sigma: {', '.join(neg)}" if neg else ""
    if not pos:
        return f"NOT LOCALISED: no part of lam reaches {PART_SIGMA:g} sigma" + tail
    return f"SOURCE: {' + '.join(pos)} (each at least {PART_SIGMA:g} sigma)" + tail
