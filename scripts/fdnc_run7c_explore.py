"""Exploratory analysis of the seventh FDNC run (docs/kalai/run-7c.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run7c_explore.py [runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json]

The twirl leaves A in |1> in some rounds' CX(A,M) and CX(M,B) (the untwirled copies keep A in |0>). For each twirled
instance: n = the number of CX slots (CX(A,M) and CX(M,B) of all rounds) where the twirl's frame has A in |1>. Within
each (k, preparation) cell, regress on n (fixed effects per cell; errors from the residual spread over instances):
1. ln<x_B>: B's error as a function of A's state in the CX parts, dp' = -slope / 2 per slot (the probes' units);
   <z_A> on the same slots shows the method sees A's own decay;
2. the within-circuit covariance of z_A and x_B (two windows of 4096 shots), raw and over <z_A><x_B>, and with <z_A>
   as a second regressor: does the joint part grow with the time A spends in |1>?
"""

import sys
from collections import defaultdict

import numpy as np

from qlab import fdnc as F

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json"


def instances(settings, bits, triple):
    a, m, _b = triple
    cells = defaultdict(list)
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != "twirled":
            continue
        state, n_am, n_mb = s.sa, 0, 0
        for op in F.build_ops(s, triple):
            if op[0] == "pauli" and op[1] == a and op[2] in "XY":
                state ^= 1
            elif op[0] == "cx":
                if op[1:] == (a, m):
                    n_am += state
                else:
                    n_mb += state
        z, x = F._zx(s, arr, "B")
        h = len(z) // 2
        cov = float(np.mean([np.cov(z[i:i + h], x[i:i + h])[0, 1] for i in (0, h)]))
        cells[(s.rounds, s.sa, s.sb)].append((n_am, n_mb, n_am + n_mb, z.mean(), x.mean(), cov))
    return {key: np.array(rows, float) for key, rows in cells.items()}


def fit(cells, regressors, response, ks=None):
    """Least squares with a free mean per cell; returns slopes and their 1-sigma errors."""
    xs, ys = [], []
    for key, r in cells.items():
        if ks and key[0] not in ks:
            continue
        x = np.column_stack([f(r) for f in regressors])
        y = response(r)
        xs.append(x - x.mean(0))
        ys.append(y - y.mean())
    x, y = np.vstack(xs), np.concatenate(ys)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ beta
    dof = len(y) - x.shape[1] - len(xs)
    se = np.sqrt(np.diag(res @ res / dof * np.linalg.inv(x.T @ x)))
    return beta, se, dof


def line(label, beta, se, dof):
    return f"  {label}: " + ", ".join(f"{b:+.5f} +- {s:.5f} ({b / s:+.1f} sigma)" for b, s in zip(beta, se)) + f"  [dof {dof}]"


if __name__ == "__main__":
    settings, bits, triple, _run = F.load_run(PATH)
    cells = instances(settings, bits, triple)
    n_am, n_mb, n = (lambda r: r[:, 0]), (lambda r: r[:, 1]), (lambda r: r[:, 2])
    zbar, lnx = (lambda r: r[:, 3]), (lambda r: np.log(r[:, 4]))
    raw, norm = (lambda r: r[:, 5]), (lambda r: r[:, 5] / (r[:, 3] * r[:, 4]))
    print("CX slots with A in |1> per instance, mean (sd) per cell:")
    for key in sorted(cells):
        r = cells[key]
        print(f"  k={key[0]} {F._prep_key(key[1], key[2])}: {len(r)} instances, CX(A,M) {r[:, 0].mean():.2f} "
              f"({r[:, 0].std():.2f}), CX(M,B) {r[:, 1].mean():.2f} ({r[:, 1].std():.2f})")
    print("1. per CX slot with A in |1> (1 sigma):")
    beta, se, dof = fit(cells, [n], lnx)
    print(line("ln<x_B> on n", beta, se, dof) + f"  ->  dp' = {-beta[0] / 2:+.5f} +- {se[0] / 2:.5f}")
    print(line("ln<x_B> on CX(A,M), CX(M,B) slots", *fit(cells, [n_am, n_mb], lnx)))
    print(line("<z_A> on CX(A,M), CX(M,B) slots", *fit(cells, [n_am, n_mb], zbar)))
    print("2. within-circuit covariance of z_A and x_B per CX slot with A in |1> (1 sigma):")
    print(line("raw cov on n", *fit(cells, [n], raw)))
    print(line("cov/<z_A><x_B> on n", *fit(cells, [n], norm)))
    print(line("cov/<z_A><x_B> on n and <z_A>", *fit(cells, [n, zbar], norm)))
    for k in (1, 2, 4, 8):
        print(line(f"raw cov on n, k={k}", *fit(cells, [n], raw, ks=(k,))))
