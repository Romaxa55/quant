"""Before the eleventh FDNC run (docs/kalai/run-11.md): the plan's circuits on the stim model, and the expected
precision from run 10's data.

uv run python scripts/fdnc_run11_check.py [run 10's runs/*.json]

1. The plan's command builds 4 families x 4 k x 2 preparations x 64 copies + 128 spam circuits, named rc-*, each one
   op for op run 10's rs-* circuit. On the stim model (2000 shots per circuit; the run has 32768): with independent
   noise the verdict is NOT STATE-DEPENDENT with nothing named; with the model's joint part in rc-z0 only it is
   STATE-DEPENDENT with read0; in rc-z0 and rc-z1 NOT STATE-DEPENDENT with read0 and read1; with a joint flip of A and B
   that comes with a flip of M after each reading (X_M X_A Z_B) the clean shots show no lam and the verdict is NOT
   STATE-DEPENDENT with nothing named, while every shot of rc-z0 and rc-z1 shows it; with the plan's alternative, an
   event after each reading that flips A and B and drops an excited M (X_A Z_B in rc-z0, X_M X_A Z_B in rc-z1), the
   clean-shot verdict is STATE-DEPENDENT with read0 only, and the event check says such an event could explain it.
2. Expected precision: run 10's data read as run 11 (rs-* renamed rc-*, the clean shots of rs-z0, rs-z1): the families'
   lam errors at 32 copies, scaled to 64 (error ~ 1/sqrt(copies)); the error of 'state' and the power to reach -3 sigma
   for a few sizes; the share of clean shots and <zx> at k = 8. The event check: 'state' on every shot if only readings
   in |0> add, -(1 - s) x read0 (clean), with run 10's s and read0, its error at 64 copies and the power to reach -3
   sigma.
3. The next-shot check: run 10's slopes over k of the next-shot covariance and their errors, scaled to 64 copies; the
   chance that a family with no such slope is blocked.
"""

import math
import re
import sys
from dataclasses import replace
from statistics import NormalDist

from qlab import fdnc as F
from qlab.cli.args import parser
from qlab.cli.build import DEFAULT_WINDOW, _build

RUN10 = sys.argv[1] if len(sys.argv) > 1 else "runs/20261216-105714-fdnc_4-2-5-qi_Tuna-9.json"
RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "64", "--clean-record",
       "-s", "32768", "-t", "qi:Tuna-9"]
TRIPLE = (4, 2, 5)
SHOTS = 2000
COPIES, COPIES10 = 64, 32

args = parser().parse_args(RUN)
args.experiment = args.command
exp = _build(args)
plan = [F.setting_from_name(n) for n in exp.meta["settings"]]
print(f"1. {len(exp.circuits)} circuits x {args.shots} shots: "
      + ", ".join(f"{v} {sum(s.variant == v for s in plan)}" for v in ("spam", *F.MSTATE_CLEAN)))
assert len(plan) == 4 * 4 * 2 * COPIES + 2 * COPIES
assert all(F.build_ops(s, TRIPLE) == F.build_ops(replace(s, variant="rs-" + s.variant[3:]), TRIPLE)
           for s in plan if s.mstate)
print("   every rc-* circuit is run 10's rs-* circuit, op for op")

import stim  # noqa: E402

import qlab.fdnc.noise as N  # noqa: E402

real_ops, real_stim = N.build_ops, N.to_stim
joint = F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.002)
indep = F.Noise(p2=0.06, p1=0.001, readout=0.05, prep=0.01, idle=0.02)
a, m, b = TRIPLE


def event_stim(ops, noise, active, p=0.002, only_in_1=False):
    c = real_stim(ops, noise, active)
    if not any(op[0] == "midz" for op in ops):
        return c
    flip_m = not only_in_1 or ("x", m) in ops  # only_in_1: M flips with the event only where it is in |1> (rc-z1)
    out = stim.Circuit()
    for inst in c:
        out.append(inst)
        if inst.name == "M" and [t.value for t in inst.targets_copy()] == [m]:
            out.append("CORRELATED_ERROR", ([stim.target_x(m)] if flip_m else []) + [stim.target_x(a),
                                                                                    stim.target_z(b)], p)
    return out


cases = (("independent noise", indep, None, False, r"NOT STATE-DEPENDENT: .*; no other difference reaches 3 sigma"),
         ("joint part in rc-z0 only", joint, {"rc-z0"}, False,
          r"STATE-DEPENDENT: reading M in \|0> .*at least 3 sigma: read0"),
         ("joint part in rc-z0 and rc-z1", joint, {"rc-z0", "rc-z1"}, False,
          r"NOT STATE-DEPENDENT: .*at least 3 sigma: read0, read1"),
         ("joint flip with a flip of M after each reading", indep, None, "event",
          r"NOT STATE-DEPENDENT: .*; no other difference reaches 3 sigma"),
         ("event seen only in |1> (the plan's alternative)", indep, None, "only_in_1",
          r"STATE-DEPENDENT: .*; at least 3 sigma: read0"))
for title, noise, only, event, expect in cases:
    N.build_ops = real_ops if only is None else (
        lambda s, t, only=only: real_ops(s, t) if s.variant in only else [op for op in real_ops(s, t)
                                                                           if op[0] != "joint"])
    N.to_stim = (real_stim if not event else event_stim if event == "event"
                 else lambda o, n, act: event_stim(o, n, act, only_in_1=True))
    bits = F.simulate(plan, TRIPLE, noise, SHOTS, seed=7)
    res = F.analyze(plan, bits, TRIPLE, window=DEFAULT_WINDOW)
    v = res.metrics["verdict"]
    lams = "  ".join(f"{s}: {res.metrics[s]['lam']:+.5f}" for s in F.MSTATE_CLEAN)
    every = "  ".join(f"{s} every shot {res.metrics['every_shot'][s]['lam']:+.5f} +- "
                      f"{res.metrics['every_shot'][s]['lam_se']:.5f}" for s in ("rc-z0", "rc-z1"))
    ok = re.fullmatch(expect, v) is not None
    check = res.metrics["every_shot"]["event_check"]
    if event == "only_in_1":
        ok = ok and "could explain" in check
    print(f"   {title}: {v}\n      {lams}\n      {every}\n      event check: {check}\n      as expected: {ok}")
    assert ok, title
N.build_ops, N.to_stim = real_ops, real_stim

print(f"\n2. Expected precision from run 10 ({RUN10}) read as run 11:")
settings, bits10, triple, meta = F.load_run(RUN10)
rc = [replace(s, variant="rc-" + s.variant[3:]) if s.variant.startswith("rs-") else s for s in settings]
res10 = F.analyze(rc, bits10, triple, window=meta.get("window", DEFAULT_WINDOW) or DEFAULT_WINDOW)
scale = math.sqrt(COPIES10 / COPIES)
se = {v: res10.metrics[v]["lam_se"] for v in F.MSTATE_CLEAN}
for v in F.MSTATE_CLEAN:
    print(f"   {v}: lam error at {COPIES10} copies {se[v]:.7f}, at {COPIES} {se[v] * scale:.7f}; <zx> at k=8 "
          f"{res10.metrics[v]['zx'][8]:.3f}")
state_se = math.sqrt(sum(x ** 2 for x in se.values())) * scale
print(f"   'state' on the clean shots: error {state_se:.7f} (1 sigma) at {COPIES} copies, 3 sigma {3 * state_se:.5f}; "
      f"run 10's own reading {res10.metrics['parts']['state']['value']:+.5f} +- "
      f"{res10.metrics['parts']['state']['se']:.5f} (exploratory)")
nd = NormalDist()
print("   power to reach -3 sigma: " + ", ".join(f"{-e:+.5f}: {nd.cdf(e / state_se - 3):.0%}"
                                               for e in (0.00008, 0.00010, 0.00012, 0.00015, 0.00020)))
ev = res10.metrics["every_shot"]
s_off = ev["models"]["s"]
r0 = res10.metrics["parts"]["read0"]["value"]
ev_se = ev["parts"]["state"]["se"] * scale
pred = -(1 - s_off) * r0
print(f"   event check: if only readings in |0> add, 'state' on every shot ~ -(1 - s) x read0 = -(1 - {s_off:.3f}) x "
      f"{r0:+.5f} = {pred:+.5f}; its error at {COPIES} copies {ev_se:.7f} (run 10: {ev['parts']['state']['se']:.7f} at "
      f"{COPIES10}); power to reach -3 sigma {nd.cdf(-pred / ev_se - 3):.0%}; with an event seen only in |1> it is ~0")
share = res10.metrics["clean_share"]
print("   clean shots at k = 2, 4, 6, 8: " + "; ".join(f"{v} " + ", ".join(f"{share[v][k]:.3f}" for k in sorted(share[v]))
                                                       for v in share))

print(f"\n3. Next-shot check (slope over k of the next-shot covariance), run 10 and scaled to {COPIES} copies:")
for v in F.MSTATE_CLEAN:
    s, e = res10.metrics[v]["lag_slope"], res10.metrics[v]["lag_slope_se"]
    print(f"   {v}: {s:+.6f} +- {e:.6f} ({s / e:+.1f} sigma); at {COPIES} copies the error about {e * scale:.6f}, the "
          f"threshold 3 sigma = {3 * e * scale:.6f} against 0.25 of lam's error {0.25 * se[v] * scale:.7f}")
print(f"   a family with no slope is blocked with probability {2 * (1 - nd.cdf(3)):.2%}; any of four about "
      f"{1 - (2 * nd.cdf(3) - 1) ** 4:.1%} (if the true error is 1.1x the windowed one, as the spread of copies "
      f"suggests: {2 * (1 - nd.cdf(3 / 1.1)):.2%} and {1 - (2 * nd.cdf(3 / 1.1) - 1) ** 4:.1%})")
