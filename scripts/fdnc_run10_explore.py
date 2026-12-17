"""Exploration of the tenth FDNC run (docs/kalai/run-10.md), after its merge; not part of its plan.

uv run python scripts/fdnc_run10_explore.py [runs/20261216-105714-fdnc_4-2-5-qi_Tuna-9.json]

1. The run-10 analysis on the "clean" shots of rs-z0 and rs-z1: those whose record of M equals M's state at every
   reading (rs-w0 and rs-w1 have no record and keep every shot).
2. Law of total covariance in rs-z0 and rs-z1 per k: cov/(<z><x>) inside the groups "clean" and "a reading off M's
   state", and between them; <z_A> and <x_B> by group.
3. rs-z1 and rs-z0 per k: raw cov(z_A, x_B) by m, the number of readings off M's state, and <x_B> by m.
4. Next-shot covariance (z_A of a shot with x_B of the next, inside each circuit) per k, and its slope over k after
   dividing by <z><x> as y is divided.
Outcomes of a run that has been analysed by its plan; nothing here changes run 10's verdict.
"""

import math
import sys

import numpy as np

from qlab.cli.build import DEFAULT_WINDOW
from qlab.fdnc.data import load_run
from qlab.fdnc.mstate import _analyze_mstate
from qlab.fdnc.stats import _windowed_cov
from qlab.fdnc.witness import _zx

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261216-105714-fdnc_4-2-5-qi_Tuna-9.json"
settings, bits, triple, meta = load_run(PATH)
window = meta.get("window", DEFAULT_WINDOW) or DEFAULT_WINDOW
ZS = {"rs-z0": 0, "rs-z1": 1}


def clean_mask(s, arr) -> np.ndarray:
    return (arr[:, :s.n_mid].astype(np.int8) == ZS[s.variant]).all(axis=1)


def se_mean(a) -> str:
    a = np.asarray(a, dtype=float)
    return f"{a.mean():+.5f} +- {a.std(ddof=1) / math.sqrt(len(a)):.5f}"


print("1. The run-10 analysis on the clean shots of rs-z0 and rs-z1 (every shot of rs-w0, rs-w1):")
nb = [arr[clean_mask(s, arr)] if s.variant in ZS else arr for s, arr in zip(settings, bits, strict=True)]
res = _analyze_mstate(settings, nb, triple, window)
keys = ("lam =", "<z x>", "  state ", "  read0 ", "  read1 ", "  wait1 ", "STATE-DEPENDENT", "NO VERDICT")
for line in res.lines:
    if any(k in line for k in keys) and "jackknife" not in line:
        print("  " + line[:230])

print("\n2. Law of total covariance by M's record (clean / a reading off M's state), mean over circuits +- spread:")
for v in ZS:
    for k in sorted({s.rounds for s in settings if s.variant == v}):
        tot, wit, bet, groups = [], [], [], {0: [], 1: []}
        for s, arr in zip(settings, bits, strict=True):
            if s.variant != v or s.rounds != k:
                continue
            z, x = _zx(s, arr, "B")
            off = ~clean_mask(s, arr)
            zb, xb = z.mean(), x.mean()
            w = b = 0.0
            for g, sel in ((0, ~off), (1, off)):
                if not sel.any():
                    continue
                p, zs, xs = sel.mean(), z[sel].mean(), x[sel].mean()
                w += p * (np.mean(z[sel] * x[sel]) - zs * xs)
                b += p * (zs - zb) * (xs - xb)
                groups[g].append((p, zs, xs))
            tot.append((np.mean(z * x) - zb * xb) / (zb * xb))
            wit.append(w / (zb * xb))
            bet.append(b / (zb * xb))
        g0, g1 = np.mean(groups[0], axis=0), np.mean(groups[1], axis=0)
        print(f"  {v} k={k}: total {se_mean(tot)}  inside the groups {se_mean(wit)}  between {se_mean(bet)}   "
              f"clean share {g0[0]:.3f}: <z_A> {g0[1]:.4f} <x_B> {g0[2]:.3f} | off: <z_A> {g1[1]:.4f} <x_B> {g1[2]:.3f}")

print("\n3. Raw cov(z_A, x_B) by m = readings off M's state (groups of at least 200 shots), mean over circuits +- spread:")
for v in ZS:
    for k in sorted({s.rounds for s in settings if s.variant == v}):
        by_m: dict[int, list] = {}
        for s, arr in zip(settings, bits, strict=True):
            if s.variant != v or s.rounds != k:
                continue
            z, x = _zx(s, arr, "B")
            m = (arr[:, :s.n_mid].astype(np.int8) != ZS[v]).sum(axis=1)
            for g in range(k + 1):
                sel = m == g
                if sel.sum() >= 200:
                    by_m.setdefault(g, []).append((np.mean(z[sel] * x[sel]) - z[sel].mean() * x[sel].mean(),
                                                   sel.mean(), x[sel].mean()))
        parts = [f"m={g}: {se_mean([r[0] for r in rows])} (share {np.mean([r[1] for r in rows]):.3f}, "
                 f"<x_B> {np.mean([r[2] for r in rows]):.3f})" for g, rows in sorted(by_m.items())]
        print(f"  {v} k={k}: " + "; ".join(parts))

print("\n4. Next-shot covariance per k (windowed, as the plan's check) and the slope over k of lag/<z><x>:")
for v in ("rs-w0", "rs-w1", "rs-z0", "rs-z1"):
    per: dict[int, list] = {}
    for s, arr in zip(settings, bits, strict=True):
        if s.variant == v:
            per.setdefault(s.rounds, []).append(_zx(s, arr, "B"))
    ks = sorted(per)
    ys, ses, txt = [], [], []
    for k in ks:
        c, se = _windowed_cov([(z[:-1], x[1:]) for z, x in per[k]], window)
        zx = float(np.mean([z.mean() * x.mean() for z, x in per[k]]))
        ys.append(c / zx)
        ses.append(se / zx)
        txt.append(f"k={k}: {c:+.5f} +- {se:.5f}")
    w = 1 / np.array(ses) ** 2
    kk = np.array(ks, dtype=float)
    kb = float(np.sum(w * kk) / w.sum())
    sxx = float(np.sum(w * (kk - kb) ** 2))
    slope = float(np.sum(w * (kk - kb) * np.array(ys)) / sxx)
    sse = math.sqrt(1 / sxx)
    print(f"  {v}: " + "  ".join(txt) + f"   slope {slope:+.6f} +- {sse:.6f} ({slope / sse:+.1f} sigma)")
