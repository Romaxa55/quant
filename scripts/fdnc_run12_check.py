"""Before the twelfth FDNC run (docs/kalai/run-12.md): the plan's circuits on the stim model, the drop rule, and the
expected precision from run 11's data.

uv run python scripts/fdnc_run12_check.py [run 11's runs/*.json]

1. The plan's command builds 4 families x 4 k x 2 preparations x 96 copies + 192 spam circuits, named rd-*, each one
   op for op run 11's rc-* circuit. On the stim model (2000 shots per circuit; the run has 32768), run 11's cases:
   independent noise, NOT STATE-DEPENDENT with nothing named; the model's joint part in rd-z0 only, STATE-DEPENDENT with
   read0; in rd-z0 and rd-z1, NOT STATE-DEPENDENT with read0 and read1; a joint flip of A and B with a flip of M after
   each reading, no lam on the clean shots; the event seen only in |1>, STATE-DEPENDENT with read0 only and the event
   check "could explain". The drop rule on independent noise: one circuit of rd-z1 without clean shots is dropped with
   its pair and the family is analysed; ten at one k (10.4% of 96) block the family: NO VERDICT.
2. Expected precision: run 11's data read as run 12 (rc-* renamed rd-*; with run 12's rule no circuit is dropped, the
   fewest clean shots were 267): the families' lam errors at 64 copies, scaled to 96 (error ~ 1/sqrt(copies)); the
   error of 'state' on the clean shots and the power to reach -3 sigma for a few sizes; the event check: 'state' on
   every shot if only readings in |0> add, the model the code prints (read1 on every shot ~ s x read0 on the clean
   shots): s x read0 (clean) - read0 (every shot), with run 11's read0 and s of the whole run and of its two halves
   (exploratory, scripts/fdnc_run11_explore.py), its error at 96 and at 64 copies and the power to reach -3 sigma.
3. The next-shot check: run 11's slopes over k of the next-shot covariance and their errors, scaled to 96 copies; the
   chance that a family is blocked if its slope is real: rd-z0 at run 11's slope and at runs 10 and 11 pooled.
"""

import math
import re
import sys
from dataclasses import replace
from statistics import NormalDist

from qlab import fdnc as F
from qlab.cli.args import parser
from qlab.cli.build import DEFAULT_WINDOW, _build
from qlab.fdnc.fmt import _sigma

RUN11 = sys.argv[1] if len(sys.argv) > 1 else "runs/20261217-075253-fdnc_4-2-5-qi_Tuna-9.json"
RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "96", "--clean-drop",
       "-s", "32768", "-t", "qi:Tuna-9"]
TRIPLE = (4, 2, 5)
SHOTS = 2000
COPIES, COPIES11 = 96, 64
S_HALVES = (0.350, 0.540)  # run 11, exploratory: s of batches 1-194 and 195-436
RUN10_LAG_Z0 = (-0.000003, 0.000024)  # run 10's rs-z0 slope over k of the next-shot covariance (docs/kalai/run-11.md)

args = parser().parse_args(RUN)
args.experiment = args.command
exp = _build(args)
plan = [F.setting_from_name(n) for n in exp.meta["settings"]]
print(f"1. {len(exp.circuits)} circuits x {args.shots} shots: "
      + ", ".join(f"{v} {sum(s.variant == v for s in plan)}" for v in ("spam", *F.MSTATE_DROP)))
assert len(plan) == 4 * 4 * 2 * COPIES + 2 * COPIES
assert all(F.build_ops(s, TRIPLE) == F.build_ops(replace(s, variant="rc-" + s.variant[3:]), TRIPLE)
           for s in plan if s.mstate)
print("   every rd-* circuit is run 11's rc-* circuit, op for op")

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
    flip_m = not only_in_1 or ("x", m) in ops  # only_in_1: M flips with the event only where it is in |1> (rd-z1)
    out = stim.Circuit()
    for inst in c:
        out.append(inst)
        if inst.name == "M" and [t.value for t in inst.targets_copy()] == [m]:
            out.append("CORRELATED_ERROR", ([stim.target_x(m)] if flip_m else []) + [stim.target_x(a),
                                                                                    stim.target_z(b)], p)
    return out


cases = (("independent noise", indep, None, False, r"NOT STATE-DEPENDENT: .*; no other difference reaches 3 sigma"),
         ("joint part in rd-z0 only", joint, {"rd-z0"}, False,
          r"STATE-DEPENDENT: reading M in \|0> .*at least 3 sigma: read0"),
         ("joint part in rd-z0 and rd-z1", joint, {"rd-z0", "rd-z1"}, False,
          r"NOT STATE-DEPENDENT: .*at least 3 sigma: read0, read1"),
         ("joint flip with a flip of M after each reading", indep, None, "event",
          r"NOT STATE-DEPENDENT: .*; no other difference reaches 3 sigma"),
         ("event seen only in |1> (the plan's alternative)", indep, None, "only_in_1",
          r"STATE-DEPENDENT: .*; at least 3 sigma: read0"))
indep_bits = None
for title, noise, only, event, expect in cases:
    N.build_ops = real_ops if only is None else (
        lambda s, t, only=only: real_ops(s, t) if s.variant in only else [op for op in real_ops(s, t)
                                                                           if op[0] != "joint"])
    N.to_stim = (real_stim if not event else event_stim if event == "event"
                 else lambda o, n, act: event_stim(o, n, act, only_in_1=True))
    bits = F.simulate(plan, TRIPLE, noise, SHOTS, seed=7)
    if title == "independent noise":
        indep_bits = bits
    res = F.analyze(plan, bits, TRIPLE, window=DEFAULT_WINDOW)
    v = res.metrics["verdict"]
    lams = "  ".join(f"{s}: {res.metrics[s]['lam']:+.5f}" for s in F.MSTATE_DROP)
    every = "  ".join(f"{s} every shot {res.metrics['every_shot'][s]['lam']:+.5f} +- "
                      f"{res.metrics['every_shot'][s]['lam_se']:.5f}" for s in ("rd-z0", "rd-z1"))
    ok = re.fullmatch(expect, v) is not None and not any(d["copies"] for d in res.metrics["dropped"].values())
    check = res.metrics["every_shot"]["event_check"]
    if event == "only_in_1":
        ok = ok and "could explain" in check
    print(f"   {title}: {v}\n      {lams}\n      {every}\n      event check: {check}\n      as expected: {ok}")
    assert ok, title
N.build_ops, N.to_stim = real_ops, real_stim

for n_empty, expect_blocked in ((1, False), (10, True)):
    bits = [x.copy() for x in indep_bits]
    empty = sorted({s.instance for s in plan if s.variant == "rd-z1" and s.rounds == 8})[:n_empty]
    for s, x in zip(plan, bits, strict=True):
        if s.variant == "rd-z1" and s.rounds == 8 and s.sb == 1 and s.instance in empty:
            x[:, 0] = False  # M's first reading off its state in every shot: no clean shot
    res = F.analyze(plan, bits, TRIPLE, window=DEFAULT_WINDOW)
    d = res.metrics["dropped"]["rd-z1"]
    blocked = "rd-z1" not in res.metrics
    ok = (blocked == expect_blocked and len(d["copies"]) == n_empty
          and (blocked or res.metrics["rd-z1"]["instances"][8] == COPIES - n_empty)
          and res.metrics["verdict"].startswith("NO VERDICT") == expect_blocked)
    print(f"   drop rule, {n_empty} circuit(s) of rd-z1 at k=8 without clean shots: dropped share {d['share'][8]:.3f}, "
          f"family {'blocked' if blocked else 'analysed'}; {res.metrics['verdict'][:60]}; as expected: {ok}")
    assert ok

print(f"\n2. Expected precision from run 11 ({RUN11}) read as run 12:")
settings, bits11, triple, meta = F.load_run(RUN11)
rd = [replace(s, variant="rd-" + s.variant[3:]) if s.variant.startswith("rc-") else s for s in settings]
res11 = F.analyze(rd, bits11, triple, window=meta["meta"].get("window", DEFAULT_WINDOW) or DEFAULT_WINDOW)
print("   dropped with run 12's rule: " + "; ".join(f"{v}: {', '.join(d['copies']) or 'none'}"
                                                   for v, d in res11.metrics["dropped"].items()))
print(f"   verdict on run 11's data with run 12's rule (exploratory for run 11; here only for the errors): "
      f"{res11.metrics['verdict']}")
scale = math.sqrt(COPIES11 / COPIES)
se = {v: res11.metrics[v]["lam_se"] for v in F.MSTATE_DROP}
for v in F.MSTATE_DROP:
    print(f"   {v}: lam error at {COPIES11} copies {se[v]:.7f}, at {COPIES} {se[v] * scale:.7f}; <zx> at k=8 "
          f"{res11.metrics[v]['zx'][8]:.3f}")
state_se = math.sqrt(sum(x ** 2 for x in se.values())) * scale
nd = NormalDist()
print(f"   'state' on the clean shots: error {state_se:.7f} (1 sigma) at {COPIES} copies, 3 sigma {3 * state_se:.5f}; "
      f"run 11 with the floor removed {res11.metrics['parts']['state']['value']:+.5f} +- "
      f"{res11.metrics['parts']['state']['se']:.5f} (exploratory)")
print("   power to reach -3 sigma: " + ", ".join(f"{-e:+.5f}: {nd.cdf(e / state_se - 3):.0%}"
                                               for e in (0.00006, 0.00008, 0.00010, 0.00012, 0.00015, 0.00019)))
ev = res11.metrics["every_shot"]
r0, r0e = res11.metrics["parts"]["read0"]["value"], ev["parts"]["read0"]["value"]
ev_se = ev["parts"]["state"]["se"] * scale
for label, s_off in (("run 11", ev["models"]["s"]), ("run 11, batches 1-194", S_HALVES[0]),
                     ("run 11, batches 195-436", S_HALVES[1])):
    pred = s_off * r0 - r0e
    print(f"   event check, s of {label} = {s_off:.3f}: 'state' on every shot ~ s x read0 (clean) - read0 (every shot) "
          f"= {s_off:.3f} x {r0:+.6f} - {r0e:+.6f} = {pred:+.6f}; error at {COPIES} copies {ev_se:.7f}, power to "
          f"reach -3 sigma {nd.cdf(-pred / ev_se - 3):.0%}; at {COPIES11} copies "
          f"{nd.cdf(-pred / ev['parts']['state']['se'] - 3):.0%}")
print(f"   run 11's observed 'state' on every shot {ev['parts']['state']['value']:+.7f}: power at {COPIES} copies "
      f"{nd.cdf(-ev['parts']['state']['value'] / ev_se - 3):.0%}")
print(f"   (run 11's own error of 'state' on every shot {ev['parts']['state']['se']:.7f} at {COPIES11} copies; with an "
      "event seen only in |1> it is ~0)")
share = res11.metrics["clean_share"]
print("   clean shots at k = 2, 4, 6, 8: "
      + "; ".join(f"{v} " + ", ".join(f"{share[v][k]:.3f}" for k in sorted(share[v])) for v in share))

print(f"\n3. Next-shot check (slope over k of the next-shot covariance), run 11 and scaled to {COPIES} copies:")
for v in F.MSTATE_DROP:
    s, e = res11.metrics[v]["lag_slope"], res11.metrics[v]["lag_slope_se"]
    print(f"   {v}: {s:+.6f} +- {e:.6f} ({_sigma(s / e, '+')} sigma); at {COPIES} copies the error about "
          f"{e * scale:.6f}, the threshold 3 sigma = {3 * e * scale:.6f} against 0.25 of lam's error "
          f"{0.25 * se[v] * scale:.7f}")
print(f"   a family with no slope is blocked with probability {2 * (1 - nd.cdf(3)):.2%}; any of four about "
      f"{1 - (2 * nd.cdf(3) - 1) ** 4:.1%}")
s11, e11 = res11.metrics["rd-z0"]["lag_slope"], res11.metrics["rd-z0"]["lag_slope_se"]
w10, w11 = RUN10_LAG_Z0[1] ** -2, e11 ** -2
pooled = (RUN10_LAG_Z0[0] * w10 + s11 * w11) / (w10 + w11)
pooled_se = (w10 + w11) ** -0.5
e96 = e11 * scale
for label, true in (("run 11's", s11), (f"runs 10 and 11 pooled ({pooled:+.7f} +- {pooled_se:.7f})", pooled)):
    z = abs(true) / e96
    print(f"   if rd-z0's slope is real, at {label} value: {z:.2f} of its error at {COPIES} copies; blocked with "
          f"probability {(1 - nd.cdf(3 - z)) + nd.cdf(-3 - z):.0%}")
