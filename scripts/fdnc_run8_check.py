"""Checks of the eighth FDNC run's circuits before it runs (docs/kalai/run-8.md).

uv run python scripts/fdnc_run8_check.py [copies]

1. Without noise every circuit of the four families returns z_A = x_B = +1 in every shot (stim).
2. The sign theorem's premise (one_sided_faults): no single Pauli on M flips an outcome, none on A flips X_B, none
   on B flips Z_A — for every circuit with k <= 4 and the first copies with k = 6.
3. The files QI gets (this code's transpile with QI's Tuna-9 target, then cQASM): each stretch between barriers is
   the operator of the code's circuit on A, M, B (in a stretch with measurements: the same qubits measured, and the
   rest the same operator); every wait is there with its length, on A, M and B alike; M is measured k times in
   fx-gate-mid and fx-mid and never mid-circuit in fx-gate and fx-idle; CZ(A,M) and CZ(M,B) k times with the CX,
   never without.
"""

import sys
from collections import Counter

from qlab import fdnc as F
from qlab.backends import _transpile, make_target, qi_circuit_files

TRIPLE = (4, 2, 5)
COPIES = int(sys.argv[1]) if len(sys.argv) > 1 else 32


def segments(qc):
    out, cur = [], []
    for inst in qc.data:
        if inst.operation.name == "barrier":
            out.append(cur)
            cur = []
        else:
            cur.append(inst)
    return out + [cur]


def segment_operator(qc, insts):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    sub = QuantumCircuit(3)
    for inst in insts:
        sub.append(inst.operation, [TRIPLE.index(qc.find_bit(q).index) for q in inst.qubits])
    return Operator(sub)


def waits(qc, insts):
    return [(qc.find_bit(i.qubits[0]).index, int(i.operation.duration)) for i in insts if i.operation.name == "delay"]


def main() -> None:
    plan = F.plan_factorial((1, 2, 4, 6), COPIES)
    fx = [s for s in plan if s.factorial]
    print(f"plan: {len(plan)} circuits, " + ", ".join(f"{v} {n}" for v, n in Counter(s.variant for s in plan).items()))

    bad = 0
    for s, arr in zip(fx, F.simulate(fx, TRIPLE, F.Noise(), 64), strict=True):
        z, x = F._zx(s, arr, "B")
        bad += not ((z == 1).all() and (x == 1).all())
    print(f"1. noiseless: {len(fx)} circuits, outcomes other than the prepared ones in {bad}")

    tried = [s for s in fx if s.rounds <= 4 or s.instance < 2]  # k = 6: the first two copies
    bad = [s.name for s in tried if F.one_sided_faults(s, TRIPLE)]
    print(f"2. premise of the sign theorem: {len(tried)} circuits, broken in {len(bad)} {bad[:3]}")

    t = make_target("qi:Tuna-9")
    opts = F.transpile_options(TRIPLE)
    circuits = [F.circuit(s, TRIPLE) for s in fx]
    isa = _transpile(circuits, t.backend, opts)
    files = qi_circuit_files(circuits, t.backend, opts)
    bad_seg = bad_wait = bad_file = 0
    for s, qc, out in zip(fx, circuits, isa, strict=True):
        mine, theirs = segments(qc), segments(out)
        if len(mine) != len(theirs):
            bad_seg += 1
            continue
        for x, y in zip(mine, theirs, strict=True):
            # a stretch with measurements: the same qubits measured, the rest (M's H before its measurement, and in
            # the last stretch B's H) the same operator
            meas_x = sorted(qc.find_bit(i.qubits[0]).index for i in x if i.operation.name == "measure")
            meas_y = sorted(out.find_bit(i.qubits[0]).index for i in y if i.operation.name == "measure")
            ops_x = [i for i in x if i.operation.name not in ("delay", "measure")]
            ops_y = [i for i in y if i.operation.name not in ("delay", "measure")]
            if meas_x != meas_y or not segment_operator(qc, ops_x).equiv(segment_operator(out, ops_y)):
                bad_seg += 1
                break
        # per stretch, in any order across qubits (waits on different qubits run side by side)
        bad_wait += [sorted(waits(qc, seg)) for seg in mine] != [sorted(waits(out, seg)) for seg in theirs]
        text = files[s.name]
        k = s.rounds
        count = {f"wait({n}) q[{q}]": text.count(f"wait({n}) q[{q}]") for n in (40, 10) for q in TRIPLE}
        count |= {"measure q[2]": text.count("= measure q[2]"),
                  "CZ A-M": text.count("CZ q[4], q[2]") + text.count("CZ q[2], q[4]"),
                  "CZ M-B": text.count("CZ q[2], q[5]") + text.count("CZ q[5], q[2]")}
        want = {f"wait(40) q[{q}]": 0 if s.mid_measured else k for q in TRIPLE}
        want |= {f"wait(10) q[{q}]": 0 if s.gates else k for q in TRIPLE}
        want |= {"measure q[2]": k if s.mid_measured else 0, "CZ A-M": k if s.gates else 0,
                 "CZ M-B": k if s.gates else 0}
        bad_file += count != want
    print(f"3. QI files: {len(fx)} circuits; a stretch between barriers differs from the code's in {bad_seg}, the "
          f"waits differ in {bad_wait}, the counts of waits, CZ or M's measurements differ in {bad_file}")


if __name__ == "__main__":
    main()
