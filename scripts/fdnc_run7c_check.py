"""Circuit check of the seventh FDNC run (docs/kalai/run-7c.md), written after the data: its difference d came out
negative, and the inherited rule says to check the circuits first.

uv run python scripts/fdnc_run7c_check.py [runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json]

The sixth run's check (scripts/fdnc_run6_explore.py, part 0) on this run's twirled -iz instances, and the same check on
its probes: each is the unitary of its untwirled circuit, and after transpiling to a model of Tuna-9 (not QI's own
compiler) each stretch between barriers is the operator this code built.
"""

import importlib.util
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json"


def load_run6_explore():
    spec = importlib.util.spec_from_file_location("fdnc_run6_explore", "scripts/fdnc_run6_explore.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probes(ex6, settings, triple) -> None:
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import generate_preset_pass_manager

    F = ex6.F
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=edges, seed=1)
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, **F.transpile_options(triple))
    found = [s for s in settings if s.variant == "probe"]
    bad_unitary = bad_segment = 0
    for s in found:
        plain = F.Setting("mediated-barrier", s.rounds, s.sa, s.sb)
        bad_unitary += not ex6.unitary(F.build_ops(s, triple), triple).equiv(
            ex6.unitary(F.build_ops(plain, triple), triple))
        qc = F.circuit(s, triple)
        isa = pm.run(qc)
        mine, theirs = ex6.segments(qc), ex6.segments(isa)
        bad_segment += len(mine) != len(theirs) or any(
            not ex6.segment_operator(qc, x, list(triple)).equiv(ex6.segment_operator(isa, y, list(triple)))
            for x, y in zip(mine, theirs, strict=True) if not any(i.operation.name == "measure" for i in x + y))
    print(f"0b. {len(found)} probes of this run: unitary differs from the untwirled one in {bad_unitary}; "
          f"a stretch between barriers differs after transpiling (model of Tuna-9) in {bad_segment}")


if __name__ == "__main__":
    ex6 = load_run6_explore()
    settings, _bits, triple, _run = ex6.F.load_run(PATH)
    ex6.circuits(settings, triple)
    probes(ex6, settings, triple)
