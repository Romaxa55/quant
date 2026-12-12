"""Exploratory analysis of the eighth FDNC run (docs/kalai/run-8.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run8_explore.py [runs/20261212-060207-fdnc_4-2-5-qi_Tuna-9.json] [boot]

1. Per family and k: y's error from the spread of the copies (jackknife, what the plan reads) against its error from
   shot noise inside the copies alone, and their ratio. Copies of fx-gate and fx-idle differ by M's state pattern (a
   full enumeration), copies of fx-gate-mid and fx-mid are identical.
2. Bootstrap over shots (boot resamples, 200 by default): shots resampled inside each covariance window of every
   circuit, the circuits themselves held fixed; lam of each family and the four parts, and their spread. This is the
   error given this set of circuits (shot noise only, no drift between circuits); the plan's errors take the copies as
   a sample.
3. Copies of fx-gate at each k: <x_B>, <z_A> and the covariance of z_A and x_B inside the copy (plain, no windows)
   against M's pattern: B's net count of unrefocused windows n and the rounds w with M in |1>. The same for
   fx-gate-mid, per shot, with M's state taken from its record (round 1: |0>; round j: the outcome of round j - 1):
   the covariance inside each circuit's shots with that n, averaged over the circuits by shots. The covariance here is
   raw (not over <z_A><x_B>): a joint flip gives a raw covariance proportional to <x_B>, so part of its fall with |n|
   is <x_B> itself.
4. fx-gate-mid at the largest k: shots with M "stuck" (a run of ones as the plan's secondary line counts it) against
   the rest inside the same n (0 and +2, the n those records give): cov/<z_A><x_B> per circuit, mean and its error
   over the circuits (1 sigma). Is the stuck-M difference only the mix of n?

sigma in 2 is the plain ratio value / bootstrap spread, no Student tail.
"""

import sys

import numpy as np

from qlab import fdnc as F
from qlab.fdnc.factorial import FACTORIAL, _echo_count, _longest_run, _net_windows, stuck_run
from qlab.fdnc.schemas import COPIES_MIN
from qlab.fdnc.twirl import _mixture_curve, _sums
from qlab.fdnc.witness import _zx

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261212-060207-fdnc_4-2-5-qi_Tuna-9.json"
BOOT = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SHORT = {"fx-gate-mid": "CX + M measured", "fx-mid": "M measured, no CX", "fx-gate": "CX, M waits",
         "fx-idle": "no CX, M waits"}

settings, bits, triple, data = F.load_run(PATH)
window = int(data["meta"]["window"])
circ = [(s, *_zx(s, arr, "B"), arr) for s, arr in zip(settings, bits, strict=True)
        if s.variant in (*FACTORIAL, "spam")]
preps = sorted({(s.sa, s.sb) for s, *_ in circ if s.variant == "spam"})
ks = sorted({s.rounds for s, *_ in circ if s.variant == "fx-gate-mid"})


def curves(zx_of):
    """lam of each family (Mixture) with z, x per circuit from zx_of(index)."""
    by: dict[str, dict] = {v: {} for v in (*FACTORIAL, "spam")}
    for i, (s, *_rest) in enumerate(circ):
        z, x = zx_of(i)
        by[s.variant].setdefault((s.rounds, s.sa, s.sb), {})[s.instance] = _sums(z, x, window)
    return {v: _mixture_curve({**by[v], **by["spam"]}, preps, [0, *ks], v, COPIES_MIN) for v in FACTORIAL}


def parts(lam):
    return {"idle": lam["fx-idle"], "measurement": lam["fx-mid"] - lam["fx-idle"],
            "gates": lam["fx-gate"] - lam["fx-idle"],
            "together": lam["fx-gate-mid"] - lam["fx-mid"] - lam["fx-gate"] + lam["fx-idle"]}


base = curves(lambda i: (circ[i][1], circ[i][2]))
print(f"run {PATH}: window {window}, k = {ks}, preparations {preps}")
print("\n1. y's error per k: jackknife over copies (the plan's) / shot noise inside the copies alone / ratio")
for v in FACTORIAL:
    c = base[v]
    cells = "  ".join(f"k={k}: {c.se[k]:.5f}/{c.shot_se[k]:.5f}/{c.se[k] / c.shot_se[k]:.1f}" for k in ks)
    print(f"  {SHORT[v]:18s} {cells}")

rng = np.random.default_rng(2026)
splits = []
for s, z, x, _ in circ:
    n_win = max(1, len(z) // window)
    splits.append([len(w) for w in np.array_split(np.arange(len(z)), n_win)])


def resample(i):
    _, z, x, _ = circ[i]
    idx, start = [], 0
    for n in splits[i]:
        idx.append(start + rng.integers(0, n, n))
        start += n
    idx = np.concatenate(idx)
    return z[idx], x[idx]


lam0 = {v: base[v].lam for v in FACTORIAL}
boot = {v: [] for v in FACTORIAL}
for _ in range(BOOT):
    cur = curves(resample)
    for v in FACTORIAL:
        boot[v].append(cur[v].lam)
bl = {v: np.array(boot[v]) for v in FACTORIAL}
print(f"\n2. lam per round with the circuits held fixed: bootstrap over shots inside windows ({BOOT} resamples)")
print("   family / part        lam        jackknife (plan)   bootstrap sd   value / bootstrap sd")
for v in FACTORIAL:
    sd = float(bl[v].std(ddof=1))
    print(f"  {SHORT[v]:20s} {lam0[v]:+.5f}   {base[v].lam_se:.5f}            {sd:.5f}        {lam0[v] / sd:+.1f}")
p0 = parts(lam0)
pb = parts(bl)
jk = {"idle": base["fx-idle"].lam_se,
      "measurement": np.hypot(base["fx-mid"].lam_se, base["fx-idle"].lam_se),
      "gates": np.hypot(base["fx-gate"].lam_se, base["fx-idle"].lam_se),
      "together": np.sqrt(sum(base[v].lam_se ** 2 for v in FACTORIAL))}
for name in ("idle", "measurement", "gates", "together"):
    sd = float(np.std(pb[name], ddof=1))
    print(f"  {name:20s} {p0[name]:+.5f}   {jk[name]:.5f}            {sd:.5f}        {p0[name] / sd:+.1f}")
bt = data["metrics"].get("b_turn", {})
if "leak" in bt:
    rest = p0["together"] - bt["leak"]
    rest_se = float(np.hypot(np.std(pb["together"], ddof=1), bt["leak_se"]))
    print(f"  together less the echo-leak estimate of the run ({bt['leak']:+.5f} +- {bt['leak_se']:.5f}): "
          f"{rest:+.5f} +- {rest_se:.5f} (bootstrap and leak errors added as independent), {rest / rest_se:+.1f}")

print("\n3. by M's pattern: n = B's net count of unrefocused windows, w = rounds with M in |1> (k >= 2)")
print("   fx-gate: per copy (both preparations); fx-gate-mid: per shot from M's record, pooled over copies")
for k in ks:
    if k < 2:
        continue
    rows = []
    for s, z, x, arr in circ:
        if s.variant == "fx-gate" and s.rounds == k:
            m = np.array(s.m_pattern, dtype=np.int64)[None, :]
            n = int(_net_windows(m)[0])
            cov = float(np.cov(z, x)[0, 1])
            rows.append((n, int(m.sum()), z.mean(), x.mean(), cov))
    rows = np.array(rows)
    zs, xs, ns, ws = [], [], [], []
    gcov: dict[int, list[float]] = {}  # n -> [sum of shots x covariance, shots]
    for s, z, x, arr in circ:
        if s.variant == "fx-gate-mid" and s.rounds == k:
            mm = arr[:, :s.n_mid].astype(np.int64)
            n_shot = _echo_count(mm)
            zs.append(z), xs.append(x), ns.append(n_shot), ws.append(mm[:, :-1].sum(axis=1))
            for n in np.unique(n_shot):
                sel = n_shot == n
                if sel.sum() > 2:
                    e = gcov.setdefault(int(n), [0.0, 0])
                    e[0] += sel.sum() * float(np.cov(z[sel], x[sel])[0, 1])
                    e[1] += int(sel.sum())
    zg, xg, ng, wg = (np.concatenate(a) for a in (zs, xs, ns, ws))
    print(f"  k={k}:")
    for n in sorted(set(rows[:, 0].astype(int)) | set(np.unique(ng).tolist())):
        sel = rows[:, 0] == n
        gm = ng == n
        g = (f"{int(sel.sum()):2d} copies  <x_B> {rows[sel, 3].mean():+.3f}  <z_A> {rows[sel, 2].mean():.4f}  "
             f"cov {rows[sel, 4].mean():+.5f}") if sel.any() else " 0 copies" + " " * 47
        h = (f"share {gm.mean():.3f}  <x_B> {xg[gm].mean():+.3f}  <z_A> {zg[gm].mean():.4f}  "
             f"cov {gcov[n][0] / gcov[n][1]:+.5f}") if n in gcov else ""
        print(f"    n={n:+d}  fx-gate: {g}   | fx-gate-mid: {h}")
    for w in sorted(set(rows[:, 1].astype(int))):
        sel = rows[:, 1] == w
        gm = wg == w
        print(f"    w={w}  fx-gate: {int(sel.sum()):2d} copies  <z_A> {rows[sel, 2].mean():.4f}   "
              f"| fx-gate-mid: share {gm.mean():.3f}  <z_A> {zg[gm].mean():.4f}")
    za = np.array([r[2] for r in rows])
    wa = np.array([r[1] for r in rows])
    slope = np.polyfit(wa, za, 1)[0]
    res = za - np.polyval(np.polyfit(wa, za, 1), wa)
    se = np.sqrt(res.var(ddof=2) / ((wa - wa.mean()) ** 2).sum())
    zw = np.polyfit(wg, zg, 1)[0]
    print(f"    <z_A> per round with M in |1>: fx-gate {slope:+.5f} +- {se:.5f} (1 sigma, over copies); "
          f"fx-gate-mid {zw:+.5f} (per shot, pooled)")

kmax = max(ks)
run = stuck_run(kmax)
print(f"\n4. fx-gate-mid, k={kmax}: shots with a run of >= {run} ones in M's record against the rest, inside the same n")
for n in (0, 2):
    vals: dict[bool, list[float]] = {True: [], False: []}
    shots = {True: 0, False: 0}
    for s, z, x, arr in circ:
        if s.variant != "fx-gate-mid" or s.rounds != kmax:
            continue
        mm = arr[:, :s.n_mid].astype(np.int64)
        same_n = _echo_count(mm) == n
        stuck = _longest_run(mm) >= run
        for flag in (True, False):
            sel = same_n & (stuck == flag)
            if sel.sum() < 30:
                continue
            vals[flag].append(float(np.cov(z[sel], x[sel])[0, 1] / (z[sel].mean() * x[sel].mean())))
            shots[flag] += int(sel.sum())
    (a, b) = (np.array(vals[True]), np.array(vals[False]))
    d = a.mean() - b.mean()
    d_se = float(np.hypot(a.std(ddof=1) / np.sqrt(len(a)), b.std(ddof=1) / np.sqrt(len(b))))
    print(f"  n={n:+d}: stuck {a.mean():+.4f} +- {a.std(ddof=1) / np.sqrt(len(a)):.4f} ({len(a)} circuits, {shots[True]} shots)"
          f"  rest {b.mean():+.4f} +- {b.std(ddof=1) / np.sqrt(len(b)):.4f} ({shots[False]} shots)"
          f"  difference {d:+.4f} +- {d_se:.4f} ({d / d_se:+.1f})")
