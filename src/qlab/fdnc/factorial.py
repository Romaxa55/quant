"""Run 8 (docs/kalai/run-8.md): what the joint part of the untwirled copies needs. Four families of identical-in-kind
copies, A=|0>, B echoed by X every round: with or without CX(A,M) and CX(M,B), with M measured or waiting as long
instead. lam of each family; lam of the full round split into four parts (idle, what M's measurement adds, what the
CX add, what they add only together); and, where M is measured, how much of lam M's own record accounts for."""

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
    ("idle", "idle: A and B wait, M waits (no CX, no measurement)", {"fx-idle": 1}),
    ("measurement", "M's measurement adds (no CX): lam(M measured, no CX) - lam(idle)", {"fx-mid": 1, "fx-idle": -1}),
    ("gates", "the CX add (M waits): lam(CX, M waits) - lam(idle)", {"fx-gate": 1, "fx-idle": -1}),
    ("together", "only together: lam(CX + M measured) - lam(M measured) - lam(CX, M waits) + lam(idle)",
     {"fx-gate-mid": 1, "fx-mid": -1, "fx-gate": -1, "fx-idle": 1}),
)
PART_SIGMA = 3.0  # a part names a source in the verdict from this many sigma (four parts are read)
RECORD_READ_SIGMA = 3.0  # the record's share of lam is read only when that lam itself is this clear
CARRIED_SHARE = 0.5  # M's record "carries" lam if removing what it predicts takes away more than this share
LAG_SIGMA = 3.0  # outcomes correlated across consecutive shots beyond this: bursts or fast drift, the family blocked


def _bounds(value: float, se: float, dof: float) -> tuple[str, str, str]:
    """Printed 95% bounds (outward-rounded) and the outcome decided on them."""
    half = t_quantile(0.025, dof) * se
    lo, hi = _down(value - half, 5), _up(value + half, 5)
    outcome = "positive" if float(lo) > 0 else "negative" if float(hi) < 0 else "not resolved"
    return lo, hi, outcome


def _record_design(mm: np.ndarray) -> np.ndarray:
    """M's record as regressors: a constant, every outcome, every product of consecutive outcomes."""
    k = mm.shape[1]
    cols = [np.ones(len(mm))] + [mm[:, i] for i in range(k)] + [mm[:, i] * mm[:, i + 1] for i in range(k - 1)]
    return np.column_stack(cols).astype(np.float64)


def _given_record(z: np.ndarray, x: np.ndarray, mm: np.ndarray) -> tuple[float, float]:
    """(raw, given M's record) covariance of z and x in one circuit, both / (<z><x>). Given the record: z and x each
    regressed on _record_design (least squares), covariance of the residuals with n - p in the denominator."""
    zx = z.mean() * x.mean()
    raw = float(np.cov(z, x)[0, 1]) / zx
    d = _record_design(mm.astype(np.float64))
    rz = z - d @ np.linalg.lstsq(d, z, rcond=None)[0]
    rx = x - d @ np.linalg.lstsq(d, x, rcond=None)[0]
    return raw, float(rz @ rx) / (len(z) - d.shape[1]) / zx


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
    """(share of stuck shots, its value for independent fair-coin outcomes with this record's P(1), cov/<zx> in the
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


def _record_memory(mms: Sequence[np.ndarray]) -> dict[str, tuple[float, float]]:
    """P(1|1) - P(1|0) and P(1|11) - P(1|01) of consecutive outcomes of M (pooled over rounds), with 1-sigma errors.
    Both are 0 under any Pauli noise: M enters every measurement in a computational state."""
    out = {}
    mm = np.vstack(mms).astype(np.int8)
    if mm.shape[1] >= 2:
        prev, nxt = mm[:, :-1].ravel(), mm[:, 1:].ravel()
        a1, a0 = nxt[prev == 1].mean(), nxt[prev == 0].mean()
        out["first"] = (float(a1 - a0), math.sqrt(a1 * (1 - a1) / (prev == 1).sum() + a0 * (1 - a0) / (prev == 0).sum()))
    if mm.shape[1] >= 3:
        p2, p1, nx = mm[:, :-2].ravel(), mm[:, 1:-1].ravel(), mm[:, 2:].ravel()
        s11, s01 = (p2 == 1) & (p1 == 1), (p2 == 0) & (p1 == 1)
        c11, c01 = nx[s11].mean(), nx[s01].mean()
        out["second"] = (float(c11 - c01), math.sqrt(c11 * (1 - c11) / s11.sum() + c01 * (1 - c01) / s01.sum()))
    return out


def _record_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], variant: str, ks: Sequence[int],
                  lines: list[str], metrics: dict) -> None:
    """Secondary (docs/kalai/run-8.md): lam with and without what M's record predicts, and the record's memory."""
    label = LABELS[variant]
    by_cell: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
    mms: dict[int, list[np.ndarray]] = {k: [] for k in ks}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant:
            continue
        z, x = _zx(s, arr, "B")
        by_cell.setdefault((s.rounds, s.sa, s.sb), {})[s.instance] = _given_record(z, x, arr[:, :s.n_mid])
        mms[s.rounds].append(arr[:, :s.n_mid])
    y_raw, y_given, y_diff, se_raw, se_given, se_diff, sizes = {}, {}, {}, {}, {}, {}, {}
    for k in ks:
        cells = [c for key, c in by_cell.items() if key[0] == k]
        ts = sorted(set.intersection(*(set(c) for c in cells)))
        # copy t of every preparation together, as the jackknife of the mixture leaves copy numbers out
        pooled = np.array([np.mean([c[t] for c in cells], axis=0) for t in ts])  # copies x (raw, given)
        diff, n = pooled[:, 1] - pooled[:, 0], len(ts)
        y_raw[k], y_given[k], y_diff[k] = (float(pooled[:, 0].mean()), float(pooled[:, 1].mean()),
                                           float(diff.mean()))
        se_raw[k], se_given[k], se_diff[k] = (float(pooled[:, 0].std(ddof=1) / math.sqrt(n)),
                                              float(pooled[:, 1].std(ddof=1) / math.sqrt(n)),
                                              float(diff.std(ddof=1) / math.sqrt(n)))
        sizes[k] = n
    raw = _fit_fixed(ks, y_raw, se_raw, se_raw)
    given = _fit_fixed(ks, y_given, se_given, se_raw)
    dfit = _fit_fixed(ks, y_diff, se_diff, se_raw)
    nu = _slope_dof(ks, se_diff, se_raw, sizes)
    lo, hi, outcome = _bounds(dfit.slope, dfit.slope_se, nu)
    raw_sig = _t_sig(raw.slope, raw.slope_se, _slope_dof(ks, se_raw, se_raw, sizes))
    if not (math.isfinite(raw_sig) and raw_sig >= RECORD_READ_SIGMA):
        reading = (f"not read: the per-circuit lam without the record is {_sigma(raw_sig, '+')} sigma "
                   f"(needs >= {RECORD_READ_SIGMA:g})")
    elif float(hi) < -CARRIED_SHARE * raw.slope:
        reading = f"M's record carries more than {CARRIED_SHARE:.0%} of lam"
    elif float(lo) > -CARRIED_SHARE * raw.slope:
        reading = f"M's record carries less than {CARRIED_SHARE:.0%} of lam"
    else:
        reading = "not resolved"
    mem = _record_memory(mms[max(ks)]) if mms[max(ks)] else {}
    lines.append(f"  {label}: per-circuit lam {raw.slope:+.5f} +- {raw.slope_se:.5f}, given M's record "
                 f"{given.slope:+.5f} +- {given.slope_se:.5f} (1 sigma); given minus raw {dfit.slope:+.5f}, 95% "
                 f"[{lo}, {hi}] ({nu:.0f} dof) -> {reading}")
    if mem:
        lines.append(f"      M's record at k={max(ks)}: P(1|1)-P(1|0) = "
                     + "  ".join(f"{name} {v:+.4f} +- {e:.4f}" for name, (v, e) in mem.items())
                     + " (1 sigma; 0 under any Pauli noise)")
    kmax = max(ks)
    split = np.array([_stuck_split(*_zx(s, arr, "B"), arr[:, :s.n_mid]) for s, arr in zip(settings, bits, strict=True)
                      if s.variant == variant and s.rounds == kmax])
    good = np.isfinite(split).all(axis=1)
    stuck = {}
    if good.sum() >= 2:
        sp = split[good]
        d = sp[:, 2] - sp[:, 3]
        stuck = {"run": stuck_run(kmax), "share": float(sp[:, 0].mean()), "share_iid": float(sp[:, 1].mean()),
                 "cov_stuck": float(sp[:, 2].mean()), "cov_rest": float(sp[:, 3].mean()), "diff": float(d.mean()),
                 "diff_se": float(d.std(ddof=1) / math.sqrt(len(d)))}
        lines.append(f"      k={kmax}, shots with a run of >= {stuck['run']} ones in M's record: {stuck['share']:.4f} "
                     f"(independent outcomes {stuck['share_iid']:.4f}); cov/<zx> there {stuck['cov_stuck']:+.4f}, "
                     f"in the rest {stuck['cov_rest']:+.4f}, difference {stuck['diff']:+.4f} +- {stuck['diff_se']:.4f}"
                     " (1 sigma, spread of circuits)")
    metrics.setdefault("record", {})[variant] = {"stuck": stuck,
        "lam_raw": raw.slope, "lam_raw_se": raw.slope_se, "lam_given": given.slope, "lam_given_se": given.slope_se,
        "diff": dfit.slope, "diff_se": dfit.slope_se, "diff_dof": nu, "lower95": float(lo), "upper95": float(hi),
        "outcome": outcome, "reading": reading, "y_raw": y_raw, "y_given": y_given, "memory_kmax": mem}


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
             "Run 8: where the joint part of the untwirled copies comes from. A=|0>, B echoed by X every round; "
             "with or without CX(A,M), CX(M,B); M measured, or waiting as long (wait 40 cycles = 800 ns).",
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

    spam = [(s, arr) for s, arr in zip(settings, bits, strict=True) if s.variant == "spam"]
    spam_stats = {t: _stats([_zx(s, arr, t) for s, arr in spam], window) for t in ("M", "B")}
    lines.append(f"No-gate diagnostic: Z_A flipped in {spam_stats['B'].flip_a:.2%}, X_M in "
                 f"{spam_stats['M'].flip_t:.2%}, X_B in {spam_stats['B'].flip_t:.2%} of shots.")
    if spam_stats["B"].z < 0.5 or spam_stats["B"].x < 0.5 or spam_stats["M"].x < 0.5:
        flags.append("no-gate outcomes barely match the prepared states: check bit order and rotation signs")

    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for v in FACTORIAL:
        label = LABELS[v]
        by, raw = _family(settings, bits, v, window)
        try:
            cur = _mixture_curve({**by, **spam_by}, preps, [0, *ks], label, COPIES_MIN)
        except ValueError as exc:
            blocked[v].append(f"no usable fit: {exc}")
            lines.append(f"{label} ({v}): no usable fit: {exc}")
            continue
        curves[v] = cur
        per, dropped, homog_p = _homogeneity(by, preps, ks, label, COPIES_MIN)
        lag, lag_se = _lag(raw, window)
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
                     f"   drift between circuits {d.slope:+.5f} +- {d.slope_se:.5f} per round ({_sigma(dsig, '+')} sigma)")
        if dropped:
            lines.append(f"    (homogeneity test leaves out the decayed {'; '.join(dropped)})")
        if cur.fit.dof > 0 and cur.fit.p < P_FLAG:
            notes[v].append(f"lam does not grow linearly with k (fit p = {cur.fit.p:.2g})")
        if not math.isnan(homog_p) and homog_p < P_FLAG:
            notes[v].append(f"lam differs between preparations (p = {homog_p:.2g})")
        if lag_se > 0 and abs(lag) > LAG_SIGMA * lag_se:
            blocked[v].append(f"outcomes correlate across consecutive shots ({_sigma(lag / lag_se, '+')} sigma): "
                              "bursts or drift faster than the window")
        if not math.isfinite(dsig):
            blocked[v].append("drift between circuits could not be computed")
        elif abs(dsig) > 3 and abs(d.slope) > DRIFT_RELEVANT * cur.lam_se:
            blocked[v].append(f"copies drift together between circuits ({_sigma(dsig, '+')} sigma, {d.slope:+.5f} "
                              f"per round, more than {DRIFT_RELEVANT} of lam's error)")
        if not (math.isfinite(cur.lam) and math.isfinite(cur.lam_se) and cur.lam_se > 0):
            blocked[v].append("lam or its error is not a number, or the error is 0")
        metrics[v] = {"lam": cur.lam, "lam_se": cur.lam_se, "lam_dof": cur.dof, "fit": asdict(cur.fit),
                      "fit_p": cur.fit.p, "y": cur.y, "y_se": cur.se, "zx": cur.zx, "between": cur.between,
                      "between_se": cur.between_se, "instances": cur.instances, "per_preparation": per,
                      "homogeneity_p": homog_p, "lag_cov": lag, "lag_cov_se": lag_se,
                      "drift": {"slope": d.slope, "slope_se": d.slope_se, "sigma": dsig},
                      "blocked": blocked[v], "notes": notes[v]}

    lines.append("Each family alone:")
    for v in FACTORIAL:
        if v not in curves:
            continue
        sig, hi, text = _reading(curves[v])
        metrics[v].update(sigma=sig, upper95=hi)
        lines.append(f"  {LABELS[v]:18s}: {text}")
        lines += [f"      blocked: {f}" for f in blocked[v]] + [f"      note (blocks nothing): {f}" for f in notes[v]]

    lines.append("lam(CX + M measured) = idle + measurement + gates + together (95%, outcome on the printed bounds):")
    parts: dict[str, dict] = {}
    for key, text, coef in PARTS:
        bad = [f"{LABELS[v]}: {f}" for v in coef for f in blocked[v]] + [f"{LABELS[v]}: no fit" for v in coef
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
    metrics["parts"] = parts
    lines.append(_verdict(curves, parts, flags, blocked))
    metrics["verdict"] = lines[-1]

    lines.append("Secondary: how much of lam M's own record accounts for (z_A and x_B regressed on M's outcomes and "
                 "on products of consecutive outcomes, per circuit; k >= 1, no k=0):")
    for v in FACTORIAL:
        if Setting(v, 1).mid_measured:
            _record_lines(settings, bits, v, [k for k in ks if k >= 1], lines, metrics)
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
