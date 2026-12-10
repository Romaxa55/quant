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
    assert coh.parity == pytest.approx([math.cos(6 * phi) for phi in P.phases()], abs=0.03)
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


def _key(bits):
    return "".join(str(b) for b in reversed(bits))  # role i = classical bit i, bit 0 rightmost


def _exact(states, weights):
    """Z-basis counts and the parities of plan() for a mixture of six-qubit pure states (role i = qubit i)."""
    import numpy as np

    def sigma(phi):
        return np.array([[0, np.exp(-1j * phi)], [np.exp(1j * phi), 0]])

    n = 10_000_000
    z, pars = {}, []
    for idx in range(64):
        w = sum(wt * abs(s[idx]) ** 2 for s, wt in zip(states, weights, strict=True))
        if w > 1e-12:
            z[_key([(idx >> i) & 1 for i in range(6)])] = round(n * w)
    for phi in P.phases():
        op = np.array([[1]])
        for role in reversed(P.MEASURED):  # most significant qubit first
            op = np.kron(op, sigma(-phi if role == P.FLIPPED else phi))
        p = sum(wt * (s.conj() @ op @ s).real for s, wt in zip(states, weights, strict=True))
        pars.append({"000000": round(n * (1 + p) / 2), "000001": round(n * (1 - p) / 2)})
    return z, pars


def test_only_the_target_pair_counts_as_coherence():
    """Mixtures with true fidelity 1/2 and no six-qubit entanglement: the old frequency-4 reading saw 0.61-0.75."""
    import numpy as np

    def vec(*strings):
        v = np.zeros(64, complex)
        for s in strings:
            v[sum(b << i for i, b in enumerate(s))] = 1 / math.sqrt(len(strings))
        return v

    a, b = P.TARGET["phone"]
    psi = vec(a, b)
    for flip in ((4, 5), (0,)):  # X_M X_P (an X on M before the paper is written), X_Q
        fa = tuple(x ^ (i in flip) for i, x in enumerate(a))
        fb = tuple(x ^ (i in flip) for i, x in enumerate(b))
        z, pars = _exact([psi, vec(fa, fb)], [0.5, 0.5])
        f = P.family("coherent", z, pars)
        assert abs(f.coherence) == pytest.approx(0.25, abs=1e-3)
        assert f.fidelity == pytest.approx(0.5, abs=1e-3)


def _vec(*strings):
    import numpy as np

    v = np.zeros(64, complex)
    for s in strings:
        v[sum(b << i for i, b in enumerate(s))] = 1 / math.sqrt(len(strings))
    return v


def test_no_other_pair_of_strings_reads_as_coherence():
    a, _ = P.TARGET["phone"]
    for idx in range(32):
        x = tuple((idx >> i) & 1 for i in range(6))
        xbar = tuple(1 - b for b in x)
        z, pars = _exact([_vec(x, xbar)], [1.0])
        expected = 0.5 if a in (x, xbar) else 0.0
        assert abs(P.family("coherent", z, pars).coherence) == pytest.approx(expected, abs=1e-4), x


def test_coherence_is_the_target_matrix_element_for_any_state():
    import numpy as np

    rng = np.random.default_rng(5)
    a, b = (sum(v << i for i, v in enumerate(s)) for s in P.TARGET["phone"])
    for alpha in (0.7, -2.0, 3.0):
        target = np.zeros(64, complex)
        target[a], target[b] = 1 / math.sqrt(2), cmath.exp(1j * alpha) / math.sqrt(2)
        noise = [s / np.linalg.norm(s) for s in rng.normal(size=(7, 64)) + 1j * rng.normal(size=(7, 64))]
        states, weights = [target, *noise], [0.4, *(0.6 * rng.dirichlet(np.ones(7)))]
        rho_ba = sum(w * s[b] * s[a].conj() for s, w in zip(states, weights, strict=True))
        z, pars = _exact(states, weights)
        assert abs(P.family("coherent", z, pars).coherence - rho_ba) < 1e-5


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


def test_from_run_reanalyses_saved_counts_offline(tmp_path, capsys):
    import json

    from qlab.cli import main

    counts = _ideal(shots=2000)
    names = [qc.name for qc in P.plan(P.DEFAULT_LAYOUT)]
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"experiment": "phone", "backend": "Tuna-9", "job_ids": ["1", "2"], "counts": counts,
                               "meta": {"circuits": names, "phases": P.PHASES}}))
    assert main(["phone", "--from-run", str(run), "-t", "qi:Tuna-9"]) == 0  # the target is never contacted
    out = capsys.readouterr().out
    assert out.splitlines()[1:] == P.analyze_counts(counts)[1]
    run.write_text(json.dumps({"experiment": "phone", "counts": counts, "note": "partial", "meta": {
        "circuits": names, "layout": dict(zip(P.ROLES, P.DEFAULT_LAYOUT, strict=True))}}))
    assert main(["phone", "--from-run", str(run)]) == 0
    got = capsys.readouterr()
    assert "carries a note: partial" in got.err and got.out.splitlines()[1].startswith("Layout: Q=q1, R=q6")
    assert got.out.splitlines()[2:] == P.analyze_counts(counts)[1]
    run.write_text(json.dumps({"experiment": "fdnc", "counts": counts, "meta": {"circuits": names}}))
    assert main(["phone", "--from-run", str(run)]) == 2
    assert "not a run of these phone circuits" in capsys.readouterr().err
