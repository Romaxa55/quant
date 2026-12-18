"""Twelfth FDNC run (docs/kalai/run-12.md), secondary by its plan (description): how M held |1> over the run.

uv run python scripts/fdnc_run12_mrecord.py runs/<run 12's file>.json

Run 11 looked at this only after its data (scripts/fdnc_run11_explore.py, part 2); run 12's plan names it in advance.
Works on run 11's file too (rc-*), which is how it was checked before run 12.
1. The share of clean shots per circuit of M read in Z in |0> and in |1>, per k: quantiles, and the circuits with
   fewer than run 12's DROP_MIN clean shots.
2. By batch position (the batches are numbered in the order they were created; the run file's qi_resumed_from gives each
   circuit's batch), in NBIN bins: the medians over the circuits of M read in Z in |1> of the share reading 1 at the
   first reading, of the per-reading ratio of that share ((last / first) ** (1 / (k - 1)): how much of M's |1> a
   reading keeps), and of the clean share at k = 8; the clean share at k = 8 of M read in Z in |0> as the control; the
   rank correlation of the per-reading ratio with the batch position.
"""

import sys

import numpy as np

from qlab.fdnc import mclean
from qlab.fdnc.data import load_run

NBIN = 18

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
settings, bits, triple, data = load_run(sys.argv[1])
fams = mclean.MSTATE_DROP if any(s.variant in mclean.MSTATE_DROP for s in settings) else mclean.MSTATE_CLEAN
z0, z1 = fams[2], fams[3]
batch_of = {n: int(b) for n, b in data["meta"]["qi_resumed_from"].items()}
order = sorted(set(batch_of.values()))
pos = {b: i + 1 for i, b in enumerate(order)}


def med(a: list) -> str:
    return f"{np.median(a):.3f}" if a else "  -  "


def rank(a: np.ndarray) -> np.ndarray:
    """Ranks with ties at their mean rank."""
    _, inv, counts = np.unique(np.asarray(a, dtype=float), return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return ((end - counts + end - 1) / 2)[inv]


per = []
unplaced = 0
for s, arr in zip(settings, bits, strict=True):
    if not s.m_read:
        continue
    unplaced += s.name not in batch_of  # sent by the collection itself: not in qi_resumed_from, left out of part 2
    reads = (arr[:, :s.n_mid].astype(np.int8) == np.array(s.m_pattern, dtype=np.int8)).mean(axis=0)
    per.append({"v": s.variant, "k": s.rounds, "name": s.name, "pos": pos.get(batch_of.get(s.name)),
                "first": float(reads[0]), "ratio": float((reads[-1] / reads[0]) ** (1 / (len(reads) - 1))),
                "clean": int(mclean.clean_shots(s, arr).sum()), "shots": len(arr)})

print("1. Share of clean shots per circuit")
for v in (z0, z1):
    for k in sorted({p["k"] for p in per}):
        sh = np.array([p["clean"] / p["shots"] for p in per if p["v"] == v and p["k"] == k])
        q = np.quantile(sh, [0, 0.05, 0.5, 0.95, 1])
        print(f"  {v} k={k}: {len(sh)} circuits, min {q[0]:.3f} p5 {q[1]:.3f} median {q[2]:.3f} p95 {q[3]:.3f} "
              f"max {q[4]:.3f}")
low = sorted((p for p in per if p["clean"] < mclean.DROP_MIN), key=lambda p: p["clean"])
print(f"  under {mclean.DROP_MIN} clean shots: " + ("; ".join(f"{p['name']} {p['clean']} (batch position {p['pos']})"
                                                             for p in low) or "none"))

print(f"\n2. M's record by batch position (1..{len(order)}), medians over the circuits in each bin"
      + (f" ({unplaced} circuits without a batch in qi_resumed_from left out)" if unplaced else ""))
per = [p for p in per if p["pos"] is not None]
print(f"   positions | {z1} circuits, 1 at the first reading, per-reading ratio, clean share at k=8 (n) "
      f"| {z0} clean share at k=8 (n)")
edges = np.linspace(0, len(order), NBIN + 1).round().astype(int)
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    c1 = [p for p in per if p["v"] == z1 and lo < p["pos"] <= hi]
    c1k8 = [p["clean"] / p["shots"] for p in c1 if p["k"] == 8]
    c0k8 = [p["clean"] / p["shots"] for p in per if p["v"] == z0 and p["k"] == 8 and lo < p["pos"] <= hi]
    print(f"   {lo + 1:3d}-{hi:3d}   | {len(c1):3d}  {med([p['first'] for p in c1])}  {med([p['ratio'] for p in c1])}  "
          f"{med(c1k8)} ({len(c1k8):2d}) | {med(c0k8)} ({len(c0k8):2d})")
c1 = [p for p in per if p["v"] == z1]
r = np.array([p["ratio"] for p in c1])
print(f"   {z1} per-reading ratio: min {r.min():.3f} p10 {np.quantile(r, 0.1):.3f} median {np.median(r):.3f} "
      f"p90 {np.quantile(r, 0.9):.3f} max {r.max():.3f}; rank correlation with batch position "
      f"{np.corrcoef(rank(np.array([p['pos'] for p in c1])), rank(r))[0, 1]:+.3f}")
