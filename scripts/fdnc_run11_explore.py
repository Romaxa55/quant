"""Exploration of the eleventh FDNC run (docs/kalai/run-11.md), after its data; not part of its plan.

uv run python scripts/fdnc_run11_explore.py [runs/20261217-075253-fdnc_4-2-5-qi_Tuna-9.json]

The plan's verdict is NO VERDICT: a circuit of rc-z1 has 267 clean shots, the plan's floor is 1000. This looks at why
and at what the clean shots would say without the floor. Every choice below was made after the data.
1. The share of clean shots per circuit of rc-z0 and rc-z1, per k; the circuits under the floor.
2. M's record over the run, by batch position (the batches are numbered in the order they were created): per bin of
   positions, the medians over the circuits of rc-z1 of the share reading 1 at the first reading, of the per-reading
   ratio of that share ((last / first) ** (1 / (k - 1)): how much of M's |1> a reading keeps), and of the clean share
   at k = 8; rc-z0's clean share at k = 8 as the control.
3. The plan's clean-shot analysis with the floor removed: every circuit; then the early batches (positions 1-194, where
   M's |1> lasted about as in run 10) and the late ones (195-436). The halves cut every family, the no-gate copies
   included, by the same positions. The jackknife pairs copy t across the two preparations and the cut breaks the
   pairs; the copies are identical independent circuits, so in each half and each (family, k, preparation) they are
   numbered again in batch order and both preparations keep the smaller count.
Nothing here changes run 11's verdict.
"""
import dataclasses
import sys
from collections import defaultdict

import numpy as np

from qlab.fdnc import mclean
from qlab.fdnc.data import load_run

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261217-075253-fdnc_4-2-5-qi_Tuna-9.json"
EARLY_LAST = 194
NBIN = 18
PRINT = ("M waits", "M read in Z in |0>, clean", "M read in Z in |1>, clean", "  state", "  read0", "  read1",
         "  wait1", "NO VERDICT", "STATE-DEP", "NOT STATE")

settings, bits, triple, data = load_run(PATH)
window = data["meta"]["window"]
batch_of = {n: int(b) for n, b in data["meta"]["qi_resumed_from"].items()}
order = sorted(set(batch_of.values()))
pos = {b: i + 1 for i, b in enumerate(order)}
preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
assert preps == [(0, 0), (0, 1)], preps  # half() pairs sb = 0 with sb = 1


def med(a: list) -> str:
    return f"{np.median(a):.3f}" if a else "  -  "


def rank(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a))


per = []
for s, arr in zip(settings, bits, strict=True):
    if not s.m_read:
        continue
    reads = (arr[:, :s.n_mid].astype(np.int8) == np.array(s.m_pattern, dtype=np.int8)).mean(axis=0)
    per.append({"v": s.variant, "k": s.rounds, "name": s.name, "pos": pos[batch_of[s.name]],
                "batch": batch_of[s.name], "first": float(reads[0]),
                "ratio": float((reads[-1] / reads[0]) ** (1 / (len(reads) - 1))),
                "clean": int(mclean.clean_shots(s, arr).sum()), "shots": len(arr)})

print("1. Share of clean shots per circuit")
for v in ("rc-z0", "rc-z1"):
    for k in sorted({p["k"] for p in per}):
        sh = np.array([p["clean"] / p["shots"] for p in per if p["v"] == v and p["k"] == k])
        q = np.quantile(sh, [0, 0.05, 0.5, 0.95, 1])
        print(f"  {v} k={k}: {len(sh)} circuits, min {q[0]:.3f} p5 {q[1]:.3f} median {q[2]:.3f} p95 {q[3]:.3f} "
              f"max {q[4]:.3f}; below half the median {int((sh < 0.5 * q[2]).sum())}")
low = sorted(per, key=lambda p: p["clean"] / p["shots"])
print(f"  under the floor ({mclean.CLEAN_MIN}): " + "; ".join(
    f"{p['name']} {p['clean']} (batch {p['batch']}, position {p['pos']} of {len(order)})"
    for p in low if p["clean"] < mclean.CLEAN_MIN))
print("  the 5 lowest shares, the share reading M's state at each reading:")
for p in low[:5]:
    rec = next(arr for s, arr in zip(settings, bits, strict=True) if s.name == p["name"])
    s = next(s for s in settings if s.name == p["name"])
    reads = (rec[:, :s.n_mid].astype(np.int8) == np.array(s.m_pattern, dtype=np.int8)).mean(axis=0)
    print(f"    {p['name']} ({p['clean'] / p['shots']:.3f}, position {p['pos']}): "
          + " ".join(f"{r:.3f}" for r in reads))

print(f"\n2. M's record by batch position (1..{len(order)}), medians over the circuits in each bin")
print("   positions | rc-z1 circuits, 1 at the first reading, per-reading ratio, clean share at k=8 (n) "
      "| rc-z0 clean share at k=8 (n)")
edges = np.linspace(0, len(order), NBIN + 1).round().astype(int)
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    z1 = [p for p in per if p["v"] == "rc-z1" and lo < p["pos"] <= hi]
    z1k8 = [p["clean"] / p["shots"] for p in z1 if p["k"] == 8]
    z0k8 = [p["clean"] / p["shots"] for p in per if p["v"] == "rc-z0" and p["k"] == 8 and lo < p["pos"] <= hi]
    print(f"   {lo + 1:3d}-{hi:3d}   | {len(z1):3d}  {med([p['first'] for p in z1])}  {med([p['ratio'] for p in z1])}  "
          f"{med(z1k8)} ({len(z1k8):2d}) | {med(z0k8)} ({len(z0k8):2d})")
z1 = [p for p in per if p["v"] == "rc-z1"]
r = np.array([p["ratio"] for p in z1])
print(f"   rc-z1 per-reading ratio: min {r.min():.3f} p10 {np.quantile(r, 0.1):.3f} median {np.median(r):.3f} "
      f"p90 {np.quantile(r, 0.9):.3f} max {r.max():.3f}; rank correlation with batch position "
      f"{np.corrcoef(rank(np.array([p['pos'] for p in z1])), rank(r))[0, 1]:+.3f}")


def show(label: str, sel: list, xs: list) -> dict | None:
    print(f"\n  == {label}")
    try:
        res = mclean._analyze_mclean(sel, xs, triple, window)
    except ValueError as e:
        print(f"     analysis refused: {e}")
        return None
    for ln in res.lines:
        if ln.startswith("Secondary: share"):
            break
        if ln.startswith(PRINT):
            print("  " + ln.split("   (")[0].split("   [k=0")[0])
    for ln in res.lines:
        if ln.startswith(("Event check", "  M read in Z in |1>, clean shots: k=", "  read1 on every shot")):
            print("  " + ln)
    return res.metrics["parts"]["state"]


def half(lo: int, hi: int) -> tuple[list, list, dict]:
    cells = defaultdict(list)
    for s, arr in zip(settings, bits, strict=True):
        if lo <= pos[batch_of[s.name]] <= hi:
            cells[(s.variant, s.rounds, s.sa, s.sb)].append((pos[batch_of[s.name]], s, arr))
    sel, xs, kept = [], [], defaultdict(int)
    for (v, k, sa, _), items in cells.items():
        n = min(len(cells.get((v, k, sa, o), [])) for o in (0, 1))
        for t, (_, s, arr) in enumerate(sorted(items, key=lambda x: x[0])[:n]):
            sel.append(dataclasses.replace(s, instance=t))
            xs.append(arr)
            kept[v] += 1
    return sel, xs, dict(sorted(kept.items()))


print("\n3. The plan's clean-shot analysis with the floor removed (after the data; not a verdict)")
mclean.CLEAN_MIN = 0
show("every circuit", list(settings), list(bits))
state = []
for label, lo, hi in ((f"early, positions 1-{EARLY_LAST}", 1, EARLY_LAST),
                      (f"late, positions {EARLY_LAST + 1}-{len(order)}", EARLY_LAST + 1, len(order))):
    sel, xs, kept = half(lo, hi)
    state.append(show(f"{label}: circuits kept {kept}", sel, xs))
if all(s and "value" in s for s in state):
    d, se = state[1]["value"] - state[0]["value"], (state[0]["se"] ** 2 + state[1]["se"] ** 2) ** 0.5
    print(f"\n  late less early, 'state' on the clean shots: {d:+.6f} +- {se:.6f} (1 sigma), {d / se:+.1f} sigma")
