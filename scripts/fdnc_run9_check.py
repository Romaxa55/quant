"""Checks of the ninth FDNC run's circuits before it runs (docs/kalai/run-9.md).

uv run python scripts/fdnc_run9_check.py [copies] [shots] [run-8 file] [--precision: item 4 only]

1. Without noise every circuit returns z_A = x_B = +1 in every shot (stim); M's record in rx-zm is its pattern, Q's in
   rx-zq<Q> is all 0.
2. The sign theorem's premise (one_sided_faults): no single Pauli on M or on Q flips an outcome, none on A flips X_B,
   none on B flips Z_A — for every circuit with k <= 4 and the first two copies with k = 6.
3. The files QI gets (this code's transpile with QI's Tuna-9 target, then cQASM): each stretch between barriers is
   the operator of the code's circuit on A, M, B and Q (in a stretch with measurements: the same qubits measured, the
   rest the same operator); every wait is there with its length; per circuit k waits of 10 cycles on A, M and B (and
   on Q in rx-zq<Q>, so Q's readings are never back to back), and k of 40 cycles in rx-idle only; M measured k times in rx-hm and rx-zm, Q in rx-zq<Q>, no other qubit mid-circuit;
   no CZ; Q in every barrier of rx-zq<Q> and in no barrier of the other families.
4. Expected precision from run 8: its fx-mid and fx-idle at k = 2, 4, 6 are rx-hm and rx-idle op for op. Their lam, the
   'measurement' difference and its error there; the ratio of the copies' spread to shot noise per k; that error at
   this run's shots, the part of the spread beyond shot noise kept as it is.
"""

import math
import sys
from collections import Counter
from statistics import NormalDist

import numpy as np

from qlab import fdnc as F
from qlab.backends import _transpile, make_target, qi_circuit_files

TRIPLE = (4, 2, 5)
QUBITS = (7, 3)
ROUNDS = (2, 4, 6)
ARGS = [a for a in sys.argv[1:] if a != "--precision"]
COPIES = int(ARGS[0]) if len(ARGS) > 0 else 32
SHOTS = int(ARGS[1]) if len(ARGS) > 1 else 32768
RUN8 = ARGS[2] if len(ARGS) > 2 else "runs/20261212-060207-fdnc_4-2-5-qi_Tuna-9.json"


def segments(qc):
    out, cur = [], []
    for inst in qc.data:
        if inst.operation.name == "barrier":
            out.append(cur)
            cur = []
        else:
            cur.append(inst)
    return out + [cur]


def segment_operator(qc, insts, qubits):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    sub = QuantumCircuit(len(qubits))
    for inst in insts:
        sub.append(inst.operation, [qubits.index(qc.find_bit(q).index) for q in inst.qubits])
    return Operator(sub)


def waits(qc, insts):
    return [(qc.find_bit(i.qubits[0]).index, int(i.operation.duration)) for i in insts if i.operation.name == "delay"]


def check_files(rx, n):
    t = make_target("qi:Tuna-9")
    opts = F.transpile_options(TRIPLE, n)
    circuits = [F.circuit(s, TRIPLE, n) for s in rx]
    isa = _transpile(circuits, t.backend, opts)
    files = qi_circuit_files(circuits, t.backend, opts)
    bad_seg = bad_wait = bad_file = 0
    for s, qc, out in zip(rx, circuits, isa, strict=True):
        q = s.readout_qubit
        qubits = [*TRIPLE, *([q] if q >= 0 else [])]
        mine, theirs = segments(qc), segments(out)
        if len(mine) != len(theirs):
            bad_seg += 1
            continue
        for x, y in zip(mine, theirs, strict=True):
            meas_x = sorted(qc.find_bit(i.qubits[0]).index for i in x if i.operation.name == "measure")
            meas_y = sorted(out.find_bit(i.qubits[0]).index for i in y if i.operation.name == "measure")
            ops_x = [i for i in x if i.operation.name not in ("delay", "measure")]
            ops_y = [i for i in y if i.operation.name not in ("delay", "measure")]
            if meas_x != meas_y or not segment_operator(qc, ops_x, qubits).equiv(segment_operator(out, ops_y, qubits)):
                bad_seg += 1
                break
        bad_wait += [sorted(waits(qc, seg)) for seg in mine] != [sorted(waits(out, seg)) for seg in theirs]
        text = files[s.name]
        k = s.rounds
        a, m, b = TRIPLE
        read = m if s.variant in ("rx-hm", "rx-zm") else q
        count = {f"wait({w}) q[{p}]": text.count(f"wait({w}) q[{p}]") for w in (40, 10) for p in TRIPLE}
        count |= {f"measure q[{p}]": text.count(f"= measure q[{p}]") for p in range(9)}
        count |= {"CZ": text.count("CZ "), "barriers on Q": sum(text.count(f"barrier q[{p}]") for p in QUBITS)}
        want = {f"wait(40) q[{p}]": k if s.variant == "rx-idle" else 0 for p in TRIPLE}
        want |= {f"wait(10) q[{p}]": k for p in TRIPLE}
        count |= {f"wait(10) q[{p}]": text.count(f"wait(10) q[{p}]") for p in QUBITS}
        want |= {f"wait(10) q[{p}]": k if p == q else 0 for p in QUBITS}  # Q waits between its readings
        want |= {f"measure q[{p}]": (k if p == read else 0) + (p in (a, b)) for p in range(9)}
        want |= {"CZ": 0, "barriers on Q": text.count(f"barrier q[{a}]") if q >= 0 else 0}
        bad_file += count != want
    print(f"3. QI files: {len(rx)} circuits on {n} qubits; a stretch between barriers differs from the code's in "
          f"{bad_seg}, the waits differ in {bad_wait}, the counts of waits, measurements, CZ or Q's barriers differ in "
          f"{bad_file}")


def shot_scaled(cur, ks, factor):
    """lam's error and dof with every point's shot-noise variance times factor and the rest of its spread kept."""
    se = {k: math.sqrt(max(cur.se[k] ** 2 - cur.shot_se[k] ** 2, 0.0) + factor * cur.shot_se[k] ** 2) for k in ks}
    shot = {k: math.sqrt(factor) * cur.shot_se[k] for k in ks}
    c = F._slope_coeffs(ks, shot)
    return math.sqrt(sum((c[k] * se[k]) ** 2 for k in ks)), F._slope_dof(ks, se, shot, cur.instances)


def precision():
    settings, bits, _, data = F.load_run(RUN8)
    window = data["meta"].get("window", 4096)
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    shots8 = int(np.median([len(arr) for arr in bits]))
    spam_by, _ = F._family(settings, bits, "spam", window)
    curves = {}
    for v in ("fx-mid", "fx-idle"):
        by, _ = F._family(settings, bits, v, window)
        curves[v] = F._mixture_curve({**by, **spam_by}, preps, [0, *ROUNDS], v, F.COPIES_MIN)
        cur = curves[v]
        print(f"   run 8 {v} at k = 2, 4, 6: lam {cur.lam:+.5f} +- {cur.lam_se:.5f} (1 sigma, {cur.dof:.0f} dof); "
              "copies' spread / shot noise per k: "
              + "  ".join(f"k={k}: {cur.se[k] / cur.shot_se[k]:.2f}" for k in ROUNDS))
    mid, idle = curves["fx-mid"], curves["fx-idle"]
    value = mid.lam - idle.lam
    se = math.hypot(mid.lam_se, idle.lam_se)
    nu = F.satterthwaite([(mid.lam_se ** 2, mid.dof), (idle.lam_se ** 2, idle.dof)])
    print(f"   run 8 'measurement' at k = 2, 4, 6: {value:+.5f} +- {se:.6f} (1 sigma, {nu:.0f} dof), "
          f"{F._sigma(F._t_sig(value, se, nu), '+')} sigma ({shots8} shots per circuit)")
    factor = shots8 / SHOTS
    (se_m, dof_m), (se_i, dof_i) = shot_scaled(mid, ROUNDS, factor), shot_scaled(idle, ROUNDS, factor)
    se9 = math.hypot(se_m, se_i)
    nu9 = F.satterthwaite([(se_m ** 2, dof_m), (se_i ** 2, dof_i)])
    half = F.t_quantile(0.025, nu9) * se9
    print(f"   at {SHOTS} shots, {COPIES} copies: 'readout' error about {se9:.6f} (1 sigma, {nu9:.0f} dof), 95% "
          f"half-width {half:.5f}; run 8's value would be {F._sigma(F._t_sig(value, se9, nu9), '+')} sigma; "
          f"+0.00026 (run 8 on every k) would be {F._sigma(F._t_sig(0.00026, se9, nu9), '+')} sigma; 3 sigma needs "
          f"{F._up(F.t_quantile(1 - NormalDist().cdf(3.0), nu9) * se9, 5)}")


def main() -> None:
    if "--precision" in sys.argv:
        print("4. expected precision:")
        precision()
        return
    plan = F.plan_readout(ROUNDS, COPIES, QUBITS)
    rx = [s for s in plan if s.readout]
    n = F.width(TRIPLE, plan)
    print(f"plan: {len(plan)} circuits on {n} qubits, "
          + ", ".join(f"{v} {c}" for v, c in sorted(Counter(s.variant for s in plan).items())))

    bad = bad_rec = 0
    for s, arr in zip(rx, F.simulate(rx, TRIPLE, F.Noise(), 64), strict=True):
        z, x = F._zx(s, arr, "B")
        bad += not ((z == 1).all() and (x == 1).all())
        mm = arr[:, :s.n_mid]
        if s.variant == "rx-zm":
            bad_rec += not (mm == np.array(s.m_pattern, dtype=bool)).all()
        elif s.readout_qubit >= 0:
            bad_rec += bool(mm.any())
    print(f"1. noiseless: {len(rx)} circuits, outcomes other than the prepared ones in {bad}, a record other than "
          f"M's pattern (rx-zm) or all 0 (rx-zq) in {bad_rec}")

    tried = [s for s in rx if s.rounds <= 4 or s.instance < 2]
    broken = [s.name for s in tried if F.one_sided_faults(s, TRIPLE)]
    print(f"2. premise of the sign theorem: {len(tried)} circuits, broken in {len(broken)} {broken[:3]}")

    check_files(rx, n)
    print("4. expected precision:")
    precision()


if __name__ == "__main__":
    main()
