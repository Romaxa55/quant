"""Exploratory analysis of the sixth FDNC run (docs/kalai/run-6-twirl.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run6_explore.py [runs/20261210-230735-fdnc_0-1-4-qi_Tuna-9.json]

0. The twirled circuits of this run (triple 0-1-4): each is the unitary of its untwirled circuit, and after
   transpiling to a model of Tuna-9 each stretch between barriers is the operator this code built.
1. Per family: <z_A>, <x_B> (sign-corrected), y_k and its part from the covariance of the circuits' means; how much
   that part adds to the slope; the slope's error from shot noise alone and from the jackknife.
2. The two parts of the run (Tuna-9 went offline after 300 of the 421 circuits; the rest ran after it came back),
   per preparation: <z_A>, <x_B> and the windowed covariance inside circuits / <zx>, with errors from the spread
   over circuits.
3. The twirl analysis (k = 1, 2, 4) on the first part alone, each k keeping the instance numbers present in both
   preparations.
4. First part, twirled instances: how the share of rounds in which the twirl leaves A in |1> (during CX(A,M),
   CX(M,B) and M's measurement window) goes with the instance's <z_A> and <x_B>.
"""

import itertools
import math
import sys
from collections import defaultdict

import numpy as np

from qlab import fdnc as F

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261210-230735-fdnc_0-1-4-qi_Tuna-9.json"
KEYS = {F._prep_key(sa, sb): (sa, sb) for sa, sb in itertools.product((0, 1), repeat=2)}


def unitary(ops, triple):
    """The circuit with M's mid-circuit measurement as its H alone and no final measurements (as in the tests)."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(3)
    for op in ops:
        q = [triple.index(v) for v in op[1:] if isinstance(v, int) and v in triple]
        if op[0] in ("x", "h"):
            getattr(qc, op[0])(q[0])
        elif op[0] == "pauli":
            getattr(qc, op[2].lower())(q[0])
        elif op[0] == "cx":
            qc.cx(q[0], q[1])
        elif op[0] == "mid":
            qc.h(q[0])
    return Operator(qc)


def segments(qc):
    out, cur = [], []
    for inst in qc.data:
        if inst.operation.name == "barrier":
            out.append(cur)
            cur = []
        else:
            cur.append(inst)
    return out + [cur]


def segment_operator(qc, insts, active):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    sub = QuantumCircuit(len(active))
    for inst in insts:
        sub.append(inst.operation, [active.index(qc.find_bit(q).index) for q in inst.qubits])
    return Operator(sub)


def circuits(settings, triple) -> None:
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import generate_preset_pass_manager

    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=edges, seed=1)
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, **F.transpile_options(triple))
    twirled = [s for s in settings if s.variant == "twirled"]
    bad_unitary = bad_segment = 0
    for s in twirled:
        plain = F.Setting("mediated-barrier", s.rounds, s.sa, s.sb)
        bad_unitary += not unitary(F.build_ops(s, triple), triple).equiv(unitary(F.build_ops(plain, triple), triple))
        qc = F.circuit(s, triple)
        isa = pm.run(qc)
        mine, theirs = segments(qc), segments(isa)
        bad_segment += len(mine) != len(theirs) or any(
            not segment_operator(qc, x, list(triple)).equiv(segment_operator(isa, y, list(triple)))
            for x, y in zip(mine, theirs, strict=True) if not any(i.operation.name == "measure" for i in x + y))
    print(f"0. {len(twirled)} twirled circuits of this run: unitary differs from the untwirled one in {bad_unitary}; "
          f"a stretch between barriers differs after transpiling (model of Tuna-9) in {bad_segment}")


def decay(settings, bits, preps, window) -> None:
    print("1. per family: <z_A>, <x_B> per preparation, y_k and its part from the covariance of the circuits' means")
    spam, _ = F._family(settings, bits, "spam", window)
    for v, need in (("twirled", F.TWIRL_MIN), ("mediated-barrier", F.COPIES_MIN)):
        by, _ = F._family(settings, bits, v, window)
        print(f"  {v}")
        for k in (0, 1, 2, 4, 8):
            cells = [(spam if k == 0 else by)[(k, *p)] for p in preps]
            cov, zx, btw, _ = F._mixture_point(cells)
            zs = [np.mean([c[1] / c[0] for c in cell.values()]) for cell in cells]
            xs = [np.mean([c[2] / c[0] for c in cell.values()]) for cell in cells]
            print(f"    k={k}: <zx> {zx:.3f}  <z> {zs[0]:.3f}/{zs[1]:.3f}  <x> {xs[0]:.3f}/{xs[1]:.3f}  "
                  f"y {-math.log(1 - cov / zx):+.4f}  of it between circuits {btw / zx:+.4f}")
        cur = F._mixture_curve({**by, **spam}, preps, [0, 1, 2, 4], v, need)
        pos = [1, 2, 4]
        c = F._slope_coeffs(pos, cur.shot_se)
        print(f"    k = 1, 2, 4: slope {cur.fit.slope:+.5f}, of it from the covariance of the circuits' means "
              f"{sum(c[k] * cur.between[k] for k in pos):+.5f}; slope error from shot noise alone "
              f"{math.sqrt(sum((c[k] * cur.shot_se[k]) ** 2 for k in pos)):.5f}, jackknife {cur.fit.slope_se:.5f}")


def parts(settings, bits, first, preps, window) -> None:
    print(f"2. the two parts: {len(first)} circuits before Tuna-9 went offline, {len(settings) - len(first)} after")
    print("   <z_A>, <x_B> per preparation (error from the spread over circuits); windowed covariance inside the")
    print("   circuits / <zx>, pooled over the circuits and preparations of each part (jackknife over circuits)")
    for v in ("spam", "mediated-barrier", "twirled"):
        for k in sorted({s.rounds for s in settings if s.variant == v}):
            means, pooled = [], {}
            for p in preps:
                got = {}
                for before in (True, False):
                    got[before] = np.array([F._zx(s, arr, "B") for s, arr in zip(settings, bits, strict=True)
                                            if s.variant == v and s.rounds == k and (s.sa, s.sb) == p
                                            and (s.name in first) == before], float)
                for i, name in ((0, "<z>"), (1, "<x>")):
                    b, a = got[True][:, i].mean(axis=1), got[False][:, i].mean(axis=1)
                    se = math.hypot(b.std(ddof=1) / math.sqrt(len(b)), a.std(ddof=1) / math.sqrt(len(a))) \
                        if min(len(a), len(b)) > 1 else float("nan")
                    means.append(f"{name} {F._prep_key(*p)} {b.mean():.3f} -> {a.mean():.3f} "
                                 f"({a.mean() - b.mean():+.3f} +- {se:.3f})")
            for before in (True, False):
                r = np.array([F._sums(*F._zx(s, arr, "B"), window) for s, arr in zip(settings, bits, strict=True)
                              if s.variant == v and s.rounds == k and (s.name in first) == before])
                loo = [(r[:, 4].sum() - r[j, 4]) / (r[:, 3].sum() - r[j, 3]) for j in range(len(r))]
                n = len(r)
                pooled[before] = (r[:, 4].sum() / r[:, 3].sum(), math.sqrt((n - 1) / n * np.sum((np.array(loo) - np.mean(loo)) ** 2)), n)
            (b, bse, bn), (a, ase, an) = pooled[True], pooled[False]
            d, dse = a - b, math.hypot(bse, ase)
            print(f"  {v:16s} k={k} ({bn}/{an} circuits): cov/<zx> {b:+.4f} +- {bse:.4f} -> {a:+.4f} +- {ase:.4f} "
                  f"(diff {d:+.4f} +- {dse:.4f}, {d / dse:+.1f} sigma);  " + "  ".join(means))


def first_part(settings, bits, first, triple, preps, window) -> None:
    pick = [(s, b) for s, b in zip(settings, bits, strict=True)
            if s.rounds <= 4 and (s.name in first or s.variant == "bellp-mediated")]
    have = defaultdict(set)
    for s, _ in pick:
        if s.instance >= 0:
            have[(s.variant, s.rounds, s.sa, s.sb)].add(s.instance)
    both = {(v, k): have[(v, k, *preps[0])] & have[(v, k, *preps[1])] for v, k, *_ in have}
    pick = [(s, b) for s, b in pick if s.instance < 0 or s.instance in both[(s.variant, s.rounds)]]
    counts = "; ".join(f"{v} " + "/".join(str(len(both[(v, k)])) for k in sorted(k for w, k in both if w == v))
                       for v in ("twirled", "mediated-barrier", "spam"))
    print(f"3. twirl analysis, k = 1, 2, 4, first part only; instances per preparation by k: {counts}")
    ss, bb = [s for s, _ in pick], [b for _, b in pick]
    spam, _ = F._family(ss, bb, "spam", window)
    by, _ = F._family(ss, bb, "twirled", window)
    cur = F._mixture_curve({**by, **spam}, preps, [0, 1, 2, 4], "twirled", F.TWIRL_MIN)
    c = F._slope_coeffs([1, 2, 4], cur.shot_se)
    shot = math.sqrt(sum((c[k] * cur.shot_se[k]) ** 2 for k in (1, 2, 4)))
    print(f"  twirled slope error: shot noise alone {shot:.5f}, jackknife {cur.fit.slope_se:.5f} "
          f"({cur.fit.slope_se / shot:.1f} times)")
    res = F.analyze(ss, bb, triple)
    for line in res.lines:
        if not line.startswith(("Qubits", "lam =", "Preparations", "Growth", "  c +")):
            print("  " + line)


def frames(settings, bits, first, triple) -> None:
    print("4. first part, twirled instances: share of rounds with A in |1> vs the instance's <z_A> and <x_B>")
    a, m, b = triple
    rows = []
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != "twirled" or s.name not in first:
            continue
        state, at = s.sa, {"CX(A,M)": [], "CX(M,B)": [], "M window": []}
        for op in F.build_ops(s, triple):
            if op[0] == "pauli" and op[1] == a and op[2] in "XY":
                state ^= 1
            elif op[0] == "cx":
                at["CX(A,M)" if op[1:] == (a, m) else "CX(M,B)"].append(state)
            elif op[0] == "mid":
                at["M window"].append(state)
        z, x = F._zx(s, arr, "B")
        rows.append((s.rounds, *(np.mean(v) for v in at.values()), z.mean(), x.mean()))
    r = np.array(rows, float)
    print(f"  share of rounds with A in |1>: CX(A,M) {r[:, 1].mean():.2f}, CX(M,B) {r[:, 2].mean():.2f}, "
          f"M window {r[:, 3].mean():.2f}")
    for k in (1, 2, 4, 8):
        s = r[r[:, 0] == k]
        print(f"  k={k} ({len(s)} instances): " + "  ".join(
            f"{name}: z corr {np.corrcoef(s[:, i], s[:, 4])[0, 1]:+.2f}, x corr {np.corrcoef(s[:, i], s[:, 5])[0, 1]:+.2f}"
            for i, name in enumerate(("CX(A,M)", "CX(M,B)", "M window"), start=1)))


if __name__ == "__main__":
    settings, bits, triple, run = F.load_run(PATH)
    first = set(run["meta"]["qi_resumed_from"])
    preps = [KEYS[key] for key in run["meta"]["preps"]]
    window = run["meta"]["window"]
    circuits(settings, triple)
    decay(settings, bits, preps, window)
    parts(settings, bits, first, preps, window)
    first_part(settings, bits, first, triple, preps, window)
    frames(settings, bits, first, triple)
