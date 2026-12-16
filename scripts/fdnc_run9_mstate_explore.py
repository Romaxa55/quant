"""Ninth FDNC run (docs/kalai/run-9.md), exploratory, written after the data; not part of its plan.

uv run python scripts/fdnc_run9_mstate_explore.py [runs/20261215-224152-fdnc_4-2-5-qi_Tuna-9.json]

Does the joint part depend on M's state? In rx-idle, rx-zm, rx-zq7 and rx-zq3 M's state in each round follows the
copy's pattern (|0> in round 1, then one of the 2^(k-1) patterns, every pattern equally often). Per circuit, the
within-circuit covariance y = cov(z_A, x_B) / <z_A x_B> is fitted as

    y = a + b0 * n0 + b1 * n1        (n1 rounds with M in |1>, n0 = k - n1 with M in |0>)

over the circuits of a family at k = 2, 4, 6 (both preparations; a separate a per preparation). b1 and b0 are the
joint part per round with M in |1> and in |0>: in rx-zm while M is read in that state, in rx-idle while M waits in it.
Errors: heteroskedasticity-robust (HC1) from the circuits' scatter, and a jackknife over copy numbers (both
preparations and all k of a copy number left out at once). Differences between families take the errors as
independent. Only these summaries are printed.

This is the per-circuit covariance, not the plan's lam (the covariance of the mixture of copies, which also holds the
spread between copies); the two agree here within errors (run 9's record lines: rx-zm per-circuit +0.00018).
"""

import math
import sys

import numpy as np

from qlab.fdnc.data import load_run
from qlab.fdnc.witness import _zx

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261215-224152-fdnc_4-2-5-qi_Tuna-9.json"
FAMILIES = {"rx-idle": "A, M, B wait", "rx-zm": "M read in Z", "rx-zq7": "q7 read in Z", "rx-zq3": "q3 read in Z"}

settings, bits, triple, data = load_run(PATH)
FIRST_AFTER = 1001615  # the first batch after the Tuna-9 outage: circuits in it and later ran on 15 December
late = {n for n, b in data["meta"]["qi_resumed_from"].items() if int(b) >= FIRST_AFTER}
rows: dict[str, list[tuple]] = {f: [] for f in FAMILIES}
for s, arr in zip(settings, bits, strict=True):
    if s.variant not in FAMILIES:
        continue
    pat = s.m_pattern
    if len(pat) != s.rounds or pat[0] != 0:
        sys.exit(f"{s.name}: unexpected pattern {pat}")
    z, x = _zx(s, arr, "B")
    y = float(np.cov(z, x)[0, 1]) / float(np.mean(z * x))
    flips = sum(pat[i] != (pat[i - 1] if i else 0) for i in range(len(pat)))  # X pulses on M (schemas.circuit)
    rows[s.variant].append((s.instance, 2 * s.sa + s.sb, s.rounds, sum(pat), y, flips, s.name in late,
                            float(np.mean(x))))


def design(r: list[tuple], flips: bool, cells: bool) -> tuple[np.ndarray, int]:
    """Columns: an intercept per preparation, then n0 and n1 (cells=False); or an intercept per (preparation, k), then
    n1 (cells=True: only b1 - b0 is identified, any function of k goes into the intercepts). M's X pulses last if
    flips. Returns the matrix and the index of the first coefficient reported."""
    a = np.array(r, dtype=float)
    keys = sorted(set(map(tuple, a[:, [1, 2]] if cells else a[:, [1]])))
    key = a[:, [1, 2]] if cells else a[:, [1]]
    cols = [np.all(key == np.array(c), axis=1).astype(float) for c in keys]
    cols += [a[:, 3]] if cells else [a[:, 2] - a[:, 3], a[:, 3]]
    if flips:
        cols.append(a[:, 5])
    return np.column_stack(cols), len(keys)


def fit(r: list[tuple], col: int, flips: bool = False, cells: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Least squares of column col of the rows (y, or x_B's mean) on the design; returns the reported coefficients
    ((b0, b1), or (b1 - b0,) with cells) and their HC1 covariance."""
    X, first = design(r, flips, cells)
    y = np.array([row[col] for row in r], dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    n, p = X.shape
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ ((X * res[:, None] ** 2).T @ X) @ bread * n / (n - p)
    sl = slice(first, first + (1 if cells else 2))
    return beta[sl], cov[sl, sl]


def jackknife(r: list[tuple], col: int, **kw) -> np.ndarray:
    ids = sorted({row[0] for row in r})
    est = np.array([fit([row for row in r if row[0] != t], col, **kw)[0] for t in ids])
    g = len(ids)
    dev = est - est.mean(axis=0)
    return (g - 1) / g * (dev.T @ dev)


def report(title: str, rows: dict[str, list[tuple]], flips: bool = False) -> None:
    res = {}
    print(title)
    for f, label in FAMILIES.items():
        (b0, b1), cov = fit(rows[f], 4, flips=flips)
        jk = jackknife(rows[f], 4, flips=flips)
        d = b1 - b0
        se_d = math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
        se_dj = math.sqrt(jk[0, 0] + jk[1, 1] - 2 * jk[0, 1])
        se0, se1 = math.sqrt(max(cov[0, 0], jk[0, 0])), math.sqrt(max(cov[1, 1], jk[1, 1]))
        se_dm = max(se_d, se_dj)
        res[f] = (b0, b1, se0, se1, d, se_dm)
        print(f"  {label:14s} ({f}, {len(rows[f])} circuits): M in |0> {b0:+.5f} +- {se0:.5f}   M in |1> {b1:+.5f} +- "
              f"{se1:.5f}   mean {(b0 + b1) / 2:+.5f}   |1> - |0> {d:+.5f} +- {se_d:.5f} / {se_dj:.5f} "
              f"({d / se_dm:+.1f} sigma on the larger)")
    print("  Against waiting (rx-idle), each state of M (errors added as independent, the larger of the two each):")
    i0, i1, s0, s1, idd, sid = res["rx-idle"]
    for f in ("rx-zm", "rx-zq7", "rx-zq3"):
        b0, b1, e0, e1, d, sd = res[f]
        print(f"    {FAMILIES[f]:14s} - waiting: M in |0> {b0 - i0:+.5f} +- {math.hypot(e0, s0):.5f} "
              f"({(b0 - i0) / math.hypot(e0, s0):+.1f} sigma)   M in |1> {b1 - i1:+.5f} +- {math.hypot(e1, s1):.5f} "
              f"({(b1 - i1) / math.hypot(e1, s1):+.1f} sigma)   difference of |1> - |0> {d - idd:+.5f} +- "
              f"{math.hypot(sd, sid):.5f} ({(d - idd) / math.hypot(sd, sid):+.1f} sigma)")
    print("  (the levels b0, b1 rest on a linear model in k: they are the slope over k -+ half of |1> - |0>; only the "
          "difference is new beyond the plan's lam)")


def report_cells(title: str, rows: dict[str, list[tuple]], col: int, scale: float = 1.0) -> None:
    """b1 - b0 with an intercept per (preparation, k): free of anything that depends on k alone."""
    print(title)
    out = {}
    for f, label in FAMILIES.items():
        (d,), cov = fit(rows[f], col, cells=True)
        jk = jackknife(rows[f], col, cells=True)
        se = math.sqrt(max(cov[0, 0], jk[0, 0]))
        out[f] = (d, se)
        print(f"  {label:14s}: per round with M in |1> instead of |0> {d * scale:+.5f} +- {se * scale:.5f} "
              f"({d / se:+.1f} sigma)")
    d, se = out["rx-zm"][0] - out["rx-idle"][0], math.hypot(out["rx-zm"][1], out["rx-idle"][1])
    print(f"  M read in Z - waiting: {d * scale:+.5f} +- {se * scale:.5f} ({d / se:+.1f} sigma)")


report("Per round, from the per-circuit covariance (1 sigma; HC1 / jackknife over copy numbers):", rows)
report("\nThe same with the number of X pulses on M as a further regressor:", rows, flips=True)
report_cells("\n|1> - |0> of y with an intercept per (preparation, k):", rows, 4)
early = {f: [r for r in rs if not r[6]] for f, rs in rows.items()}
report("\nAs the first, on the circuits run on 12 December only (before the outage; no longer balanced):", early)
report_cells("\n|1> - |0> of y with an intercept per (preparation, k), 12 December only:", early, 4)
report_cells("\nB's mean x_B per round with M in |1> instead of |0> (intercept per (preparation, k); a normalisation "
             "of y, not a joint part):", rows, 7)
