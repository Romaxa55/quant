"""Before the tenth FDNC run (docs/kalai/run-10.md): the plan's circuits on the stim model, and the expected
precision from run 9's data.

uv run python scripts/fdnc_run10_check.py [run 9's runs/*.json]

1. The plan's command builds 4 families x 4 k x 2 preparations x 32 copies + 64 spam circuits; on the stim model with
   independent noise no family has a lam and the verdict is NOT STATE-DEPENDENT; with the model's joint part in rs-z0
   only it is STATE-DEPENDENT with read0; in rs-z0 and rs-z1 NOT STATE-DEPENDENT with read0 and read1; in every family
   every difference cancels. 4000 shots per circuit (the run has 32768).
2. Expected precision: run 9's lam errors of rx-zm (M read in Z) and rx-idle (waiting) on k = 2, 4, 6 at 32768 shots
   and 32 copies stand for rs-z<s> and rs-w<s>; k = 8 is extrapolated from run 9's y errors per k (their weighted slope
   error over k = 2..8 against k = 2..6, as lam's fit leaves k = 0 out; that shortcut misses part of lam's error, so
   only its ratio is used). The error of 'state' adds four such errors as independent. Power to reach -3 sigma for a
   few sizes of 'state'.
3. <zx> at k = 8 from run 9's closest copies: rx-zm with M's pattern all 0 (for rs-z0) and 0 then all 1 (for rs-z1),
   rx-idle with the same patterns (for rs-w0, rs-w1); per k the mean of <z_A x_B> over those circuits, extrapolated
   linearly from k = 4, 6.
"""

import json
import math
import re
import sys
from statistics import NormalDist

import numpy as np

from qlab import fdnc as F
from qlab.cli.args import parser
from qlab.cli.build import _build

RUN9 = sys.argv[1] if len(sys.argv) > 1 else "runs/20261215-224152-fdnc_4-2-5-qi_Tuna-9.json"
RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "32", "-s", "32768",
       "-t", "qi:Tuna-9"]
TRIPLE = (4, 2, 5)
SHOTS = 4000

args = parser().parse_args(RUN)
args.experiment = args.command
exp = _build(args)
plan = [F.setting_from_name(n) for n in exp.meta["settings"]]
print(f"1. {len(exp.circuits)} circuits x {exp.shots if args.shots is None else args.shots} shots: "
      + ", ".join(f"{v} {sum(s.variant == v for s in plan)}" for v in ("spam", *F.MSTATE)))
assert len(plan) == 4 * 4 * 2 * 32 + 64

import qlab.fdnc.noise as N  # noqa: E402

real_ops = N.build_ops
joint = F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.002)
cases = (("independent noise", F.Noise(p2=0.06, p1=0.001, readout=0.05, prep=0.01, idle=0.02), None,
          r"NOT STATE-DEPENDENT: .*; no other difference reaches 3 sigma"),
         ("joint part in rs-z0 only", joint, {"rs-z0"}, r"STATE-DEPENDENT: reading M in \|0> .*at least 3 sigma: read0"),
         ("joint part in rs-z0 and rs-z1", joint, {"rs-z0", "rs-z1"},
          r"NOT STATE-DEPENDENT: .*at least 3 sigma: read0, read1"),
         ("joint part in every family", joint, set(F.MSTATE), r"NOT STATE-DEPENDENT: .*"))
for title, noise, only, expect in cases:
    N.build_ops = real_ops if only is None or only == set(F.MSTATE) else (
        lambda s, t, only=only: real_ops(s, t) if s.variant in only else [op for op in real_ops(s, t)
                                                                           if op[0] != "joint"])
    bits = F.simulate(plan, TRIPLE, noise, SHOTS, seed=7)
    res = F.analyze(plan, bits, TRIPLE, window=2048)
    ok = re.fullmatch(expect, res.metrics["verdict"]) is not None
    print(f"   {title}: {res.metrics['verdict']}  [{'as expected' if ok else 'NOT AS EXPECTED'}]")
    print("     lam: " + "  ".join(f"{v} {res.metrics[v]['lam']:+.5f}" for v in F.MSTATE)
          + "   <zx> at k=8: " + "  ".join(f"{res.metrics[v]['zx'][8]:.3f}" for v in F.MSTATE))
N.build_ops = real_ops

m = json.load(open(RUN9))["metrics"]


def slope_se(ks, se):
    w = 1 / np.array(se) ** 2
    k = np.array(ks, dtype=float)
    kb = (w * k).sum() / w.sum()
    return math.sqrt(1 / (w * (k - kb) ** 2).sum())


print("\n2. Expected precision (from run 9, 32768 shots, 32 copies):")
gain = {}
for fam in ("rx-zm", "rx-idle"):
    y_se = {int(k): v for k, v in m[fam]["y_se"].items()}
    zx = {int(k): v for k, v in m[fam]["zx"].items()}
    step = (y_se[6] - y_se[2]) / 4  # y's error per k grows about linearly over k = 2..6
    y_se[8] = y_se[6] + 2 * max(step, 0.0)
    zx8 = zx[6] - (zx[2] - zx[6]) / 2
    gain[fam] = slope_se([2, 4, 6, 8], [y_se[k] for k in (2, 4, 6, 8)]) / slope_se(
        [2, 4, 6], [y_se[k] for k in (2, 4, 6)])
    print(f"   {fam}: lam's error on k = 2, 4, 6 {m[fam]['lam_se']:.7f}; with k = 8 about x{gain[fam]:.2f} -> "
          f"{m[fam]['lam_se'] * gain[fam]:.7f}; <zx> at k = 8 about {zx8:.2f} (k = 6: {zx[6]:.3f})")
for label, g in (("k = 2, 4, 6", {"rx-zm": 1.0, "rx-idle": 1.0}), ("k = 2, 4, 6, 8", gain)):
    se = math.sqrt(2 * (m["rx-zm"]["lam_se"] * g["rx-zm"]) ** 2 + 2 * (m["rx-idle"]["lam_se"] * g["rx-idle"]) ** 2)
    powers = "; ".join(f"-{e:.5f}: {e / se:.1f} sigma, power {NormalDist().cdf(e / se - 3):.0%}"
                       for e in (0.00008, 0.00010, 0.00012, 0.00015, 0.00017, 0.00020))
    print(f"   'state' on {label}: error {se:.7f} (1 sigma), 3 sigma = {3 * se:.5f}; {powers}")

print("\n3. <zx> by M's state, from run 9's closest copies (mean of <z_A x_B> per circuit):")
from qlab.fdnc.data import load_run  # noqa: E402
from qlab.fdnc.witness import _zx  # noqa: E402

settings, bits, _, _ = load_run(RUN9)
zx: dict[tuple[str, str, int], list[float]] = {}
for st, arr in zip(settings, bits, strict=True):
    if st.variant not in ("rx-zm", "rx-idle"):
        continue
    pat = st.m_pattern
    kind = "all 0" if not any(pat) else "0 then all 1" if all(pat[1:]) else None
    if kind:
        z, x = _zx(st, arr, "B")
        zx.setdefault((st.variant, kind, st.rounds), []).append(float(np.mean(z * x)))
for fam, kind, new in (("rx-zm", "all 0", "rs-z0"), ("rx-zm", "0 then all 1", "rs-z1"), ("rx-idle", "all 0", "rs-w0"),
                       ("rx-idle", "0 then all 1", "rs-w1")):
    got = {k: float(np.mean(zx[(fam, kind, k)])) for k in (2, 4, 6)}
    k8 = got[6] + (got[6] - got[4])
    n = sum(len(zx[(fam, kind, k)]) for k in (2, 4, 6))
    print(f"   {fam}, pattern {kind} (for {new}, {n} circuits): " + "  ".join(f"k={k}: {v:.3f}" for k, v in got.items())
          + f"  -> k=8 about {k8:.2f}")
