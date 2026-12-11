"""Exploratory, after the data (docs/kalai/run-8.md, "Откуда вопрос"): M's mid-circuit record in saved Kalai runs.

Under any Pauli noise M's mid-circuit outcomes are uniform, independent of each other and of A's and B's final
outcomes: M enters every measurement in a computational state. For each family with M measured this prints
  - the record's memory: P(1|1) - P(1|0) and P(1|11) - P(1|01) of consecutive outcomes, and P(1) in the first and last
    round of the longest k;
  - how much of x_B's and z_A's variance the record predicts (R^2 of the per-circuit regression, mean over circuits;
    the chance level for p regressors and n shots is about (p - 1) / n);
  - lam without and given the record (slope over k >= 1 of the per-circuit covariance / <zx>, mean over circuits);
  - at the longest k, shots whose record has a long run of 1s (as a leaked M would read) against independent outcomes,
    and the covariance there and in the rest.

    uv run python scripts/fdnc_mrecord_explore.py runs/<run>.json [...]
"""

import sys
from collections import defaultdict

import numpy as np

from qlab import fdnc as F

SKIP = ("spam", "probe", "bellp-mediated", "bellp-direct", "bell-mediated", "bell-direct")


def r2(y: np.ndarray, d: np.ndarray) -> float:
    res = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    return 1 - res.var() / y.var()


def slope(ks, ys, ses):
    k, y, w = np.array(ks, float), np.array(ys), 1 / np.array(ses) ** 2
    a = np.column_stack([np.ones_like(k), k])
    cov = np.linalg.inv(a.T @ (a * w[:, None]))
    b = cov @ (a.T @ (w * y))
    return b[1], np.sqrt(cov[1, 1])


def main(path: str) -> None:
    settings, bits, triple, _ = F.load_run(path)
    print(f"\n=== {path.split('/')[-1]}  triple {tuple(triple)}")
    fam = defaultdict(lambda: defaultdict(list))
    for s, arr in zip(settings, bits, strict=True):
        if s.variant in SKIP or s.basis or s.n_mid < 1:
            continue
        fam[s.variant][s.rounds].append((s, arr))
    for v, by_k in sorted(fam.items()):
        ks = sorted(by_k)
        kmax = ks[-1]
        mem = F._record_memory([arr[:, :kmax] for _, arr in by_k[kmax]]) if kmax >= 2 else {}
        last = np.vstack([arr[:, :kmax] for _, arr in by_k[kmax]])
        print(f"  {v}: k={kmax}, {len(by_k[kmax])} circuits: memory "
              + "  ".join(f"{n} {m:+.4f} +- {e:.4f}" for n, (m, e) in mem.items())
              + f"   P(1) round 1 {last[:, 0].mean():.3f}, round {kmax} {last[:, -1].mean():.3f}")
        rows = {}
        for k in ks:
            vals = []
            for s, arr in by_k[k]:
                z, x = F._zx(s, arr, "B")
                mm = arr[:, :k].astype(np.float64)
                d = F._record_design(mm)
                vals.append((*F._given_record(z, x, mm), r2(x, d), r2(z, d), (d.shape[1] - 1) / len(z)))
            rows[k] = np.array(vals)
        line = "    R2 of the record for x_B / z_A (chance): " + "  ".join(
            f"k={k}: {r[:, 2].mean():.4f} / {r[:, 3].mean():.4f} ({r[:, 4].mean():.4f})" for k, r in rows.items())
        print(line)
        if len(ks) >= 2:
            se = {k: r.std(0, ddof=1) / np.sqrt(len(r)) for k, r in rows.items()}
            raw = slope(ks, [rows[k][:, 0].mean() for k in ks], [se[k][0] for k in ks])
            given = slope(ks, [rows[k][:, 1].mean() for k in ks], [se[k][1] for k in ks])
            diff = slope(ks, [(rows[k][:, 1] - rows[k][:, 0]).mean() for k in ks],
                         [(rows[k][:, 1] - rows[k][:, 0]).std(ddof=1) / np.sqrt(len(rows[k])) for k in ks])
            print(f"    lam per circuit {raw[0]:+.5f} +- {raw[1]:.5f}, given the record {given[0]:+.5f} +- "
                  f"{given[1]:.5f}, given minus raw {diff[0]:+.5f} +- {diff[1]:.5f} (1 sigma)")
        if kmax >= 4:
            sp = np.array([F._stuck_split(*F._zx(s, arr, "B"), arr[:, :kmax]) for s, arr in by_k[kmax]])
            sp = sp[np.isfinite(sp).all(axis=1)]
            dd = sp[:, 2] - sp[:, 3]
            print(f"    k={kmax}: runs of >= {F.stuck_run(kmax)} ones in {sp[:, 0].mean():.4f} of shots (independent "
                  f"{sp[:, 1].mean():.4f}); cov/<zx> there {sp[:, 2].mean():+.4f}, rest {sp[:, 3].mean():+.4f}, "
                  f"difference {dd.mean():+.4f} +- {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
