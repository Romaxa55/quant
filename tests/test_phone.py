import cmath
import math

import pytest
from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qlab import phone as P

TUNA9 = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]


def _ideal(shots=20000):
    qcs = P.plan(P.DEFAULT_LAYOUT)
    sim = AerSimulator(seed_simulator=11)
    res = sim.run(transpile(qcs, sim, optimization_level=1), shots=shots).result()
    return [res.get_counts(i) for i in range(len(qcs))]


def test_ideal_protocol_moves_the_message_and_only_the_coherent_family_keeps_coherence():
    fams, lines, metrics = P.analyze_counts(_ideal())
    assert fams[P.CONTROL].transfer == 0 and fams[P.CONTROL].pop == 1
    for name in P.FAMILIES:
        assert fams[name].transfer == 1 and fams[name].pop == 1
    coh = fams["coherent"]
    assert abs(coh.coherence) == pytest.approx(0.5, abs=0.01) and coh.fidelity == pytest.approx(1, abs=0.01)
    assert [round(p, 1) for p in coh.parity] == [1.0, 0.5, -0.5, -1.0, -0.5, 0.5]  # cos(4 phi)
    for name in ("environment", "measured"):
        proj, se = P.along(fams[name], coh)
        assert abs(proj) < 4 * se
    assert lines[-1].startswith("Reading: the message moves to the paper with or without coherent branches")
    assert metrics["families"]["coherent"]["transfer"] == 1


def test_coherence_is_read_at_any_phase():
    n = 100_000
    for theta in (0.0, 1.0, -2.5):
        counts = []
        for phi in P.phases():
            p = 0.6 * math.cos(P.FREQ * phi + theta)
            counts.append({"000000": round(n * (1 + p) / 2), "000001": round(n * (1 - p) / 2)})
        f = P.family("coherent", {"111110": n}, counts)
        assert abs(f.coherence) == pytest.approx(0.3, abs=0.003)
        assert cmath.phase(f.coherence) == pytest.approx(theta, abs=0.02)
        assert f.coherence_se == pytest.approx(math.sqrt(sum((1 - (0.6 * math.cos(P.FREQ * phi + theta)) ** 2)
                                                           * math.cos(P.FREQ * phi + theta) ** 2
                                                           for phi in P.phases()) / n) / len(P.phases()), rel=0.01)


def test_layout_must_be_coupled_and_distinct():
    assert P.check_layout(P.DEFAULT_LAYOUT, TUNA9)["F"] == 4
    with pytest.raises(ValueError, match="M-P"):
        P.check_layout((1, 6, 4, 7, 2, 8, 0), TUNA9)
    with pytest.raises(ValueError, match="different qubits"):
        P.check_layout((1, 1, 4, 7, 2, 5, 0), TUNA9)


def test_transpiling_keeps_every_step_and_the_controls_differ_by_one_gate():
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9, seed=1)
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, optimization_level=1,
                                      initial_layout=list(range(max(P.DEFAULT_LAYOUT) + 1)), routing_method="none")
    coh, env = pm.run([P.circuit("coherent", P.DEFAULT_LAYOUT), P.circuit("environment", P.DEFAULT_LAYOUT)])

    def ops(qc, skip_e):
        e = P.DEFAULT_LAYOUT[-1]
        return [(i.operation.name, tuple(qc.find_bit(q).index for q in i.qubits), tuple(i.operation.params))
                for i in qc.data if not (skip_e and i.operation.num_qubits == 1
                                         and qc.find_bit(i.qubits[0]).index == e)]

    assert sum(name == "cz" for name, _, _ in ops(coh, False)) == 10
    assert ops(coh, True) == ops(env, True)  # the same circuit apart from E's single-qubit gates


def test_cli_runs_on_the_simulator(capsys):
    from qlab.cli import main

    assert main(["phone", "-s", "300", "--seed", "2"]) == 0
    assert "Message transfer" in capsys.readouterr().out
