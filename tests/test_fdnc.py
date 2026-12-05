import numpy as np
import pytest
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import make_target

TRIPLE = (0, 1, 3)
TUNA9_EDGES = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]
TUNA_LIKE = F.Noise(p2=0.06, p1=0.001, readout=0.05, prep=0.01, idle=0.02)


def test_no_single_fault_flips_both_outcomes():
    reached, unreached = F.single_fault_signature()
    assert unreached == ["XY", "XZ", "YY", "YZ"]
    # every Pauli in the signature flips both Z_A (X part on A) and X_B (Z part on B)
    assert all(p[0] in "XY" and p[1] in "YZ" for p in unreached)
    assert not any(p[0] in "XY" and p[1] in "YZ" for p in reached)


def test_independent_noise_gives_no_signal():
    sets = F.plan((1, 2, 4))
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), TRIPLE)
    med, direct = res.metrics["mediated"], res.metrics["direct"]
    assert abs(med["lam"]) < 4 * med["lam_se"]
    assert res.metrics["lam_sigma"] < 3
    # a directly gated pair carries the ordinary two-qubit depolarizing part: 0.06 * 16/15
    assert direct["lam"] == pytest.approx(0.064, abs=4 * direct["lam_se"] + 0.003)


def test_injected_joint_term_is_recovered():
    sets = F.plan((1, 2))
    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(sets, F.simulate(sets, TRIPLE, noise, 60_000, seed=5), TRIPLE)
    med = res.metrics["mediated"]
    assert med["lam"] == pytest.approx(0.03, abs=4 * med["lam_se"])
    assert res.metrics["lam_sigma"] > 5
    assert med["w_markov"] >= 0.03 - 4 * med["lam_se"]


def test_noiseless_model_is_exact():
    sets = F.plan((1, 2))
    res = F.analyze(sets, F.simulate(sets, TRIPLE, F.Noise(), 2_000, seed=1), TRIPLE)
    for name in ("mediated", "direct"):
        for g in res.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1 and g["flip_both"] == 0


def test_circuits_keep_both_cz_on_pinned_tuna9_qubits():
    backend = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9_EDGES, seed=1)
    pm = generate_preset_pass_manager(backend=backend, seed_transpiler=7, **F.transpile_options(TRIPLE))
    for s in F.plan((1, 2)):
        isa = pm.run(F.circuit(s, TRIPLE))
        czs = [tuple(sorted(isa.find_bit(q).index for q in inst.qubits))
               for inst in isa.data if inst.operation.name == "cz"]
        if s.variant == "mediated":
            assert czs == [(0, 1), (1, 3)] * s.rounds
        elif s.variant == "direct":
            assert czs == [(0, 1)] * s.rounds
        else:
            assert czs == []


def test_routing_is_refused_instead_of_silently_moving_qubits():
    backend = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9_EDGES, seed=1)
    bad = (0, 3, 1)  # 0-3 is not coupled on Tuna-9
    pm = generate_preset_pass_manager(backend=backend, seed_transpiler=7, **F.transpile_options(bad))
    with pytest.raises(Exception, match="not routed"):
        pm.run(F.circuit(F.Setting("mediated", 1, 0, 0), bad))


def test_check_triple():
    assert F.check_triple(TRIPLE, TUNA9_EDGES) == TRIPLE
    with pytest.raises(ValueError, match="must be coupled"):
        F.check_triple((0, 3, 1), TUNA9_EDGES)
    with pytest.raises(ValueError, match="coupled directly"):
        F.check_triple((0, 1, 2), [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(ValueError, match="distinct"):
        F.check_triple((0, 0, 1))


def test_qiskit_circuits_on_ideal_simulator():
    exp = X.fdnc(TRIPLE, [1, 2])
    ex = make_target("ideal", seed=3).run(exp.circuits, 1_000, memory=True, transpile_options=exp.transpile)
    report = exp.analyze(ex)
    for name in ("mediated", "direct"):
        for g in report.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1
    # the mid-circuit X measurement of M is a fair coin; only the frame Z_A^m depends on it
    settings = F.plan([1, 2])
    i = next(i for i, s in enumerate(settings) if s.variant == "mediated" and s.rounds == 1)
    m = F.bits_from_strings(ex.results[i].bitstrings, settings[i].n_clbits)[:, 0]
    assert 0.4 < m.mean() < 0.6


def test_bits_and_packing_roundtrip():
    bits = F.bits_from_strings(["001", "110"], 3)
    assert bits.tolist() == [[True, False, False], [False, True, True]]
    rng = np.random.default_rng(0)
    raw = rng.random((1001, 5)) < 0.3
    assert (F.unpack(F.pack(raw)) == raw).all()
    with pytest.raises(ValueError):
        F.bits_from_strings(["01"], 3)


def test_plan_rejects_bad_input():
    with pytest.raises(ValueError):
        F.plan([0])
    with pytest.raises(ValueError):
        F.plan([1], ["teleport"])
