import itertools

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


def tuna9():
    return GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9_EDGES, seed=1)


def test_no_single_fault_flips_both_outcomes_in_one_round():
    reached, unreached = F.single_fault_signature()
    assert unreached == ["XY", "XZ", "YY", "YZ"]
    # every Pauli in the signature flips both Z_A (X part on A) and X_B (Z part on B)
    assert all(p[0] in "XY" and p[1] in "YZ" for p in unreached)
    assert not any(p[0] in "XY" and p[1] in "YZ" for p in reached)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_no_single_fault_flips_both_outcomes_over_k_rounds_without_reset(k):
    a, m, b = TRIPLE
    for sa, sb in itertools.product((0, 1), repeat=2):
        s = F.Setting("mediated", k, sa, sb)
        assert F.both_flip_mechanisms(s, TRIPLE, crosstalk=[(a, m), (m, b)]) == []
    # the check has teeth: noise that touches A and B together, or a direct gate, does flip both
    assert F.both_flip_mechanisms(F.Setting("mediated", k), TRIPLE, crosstalk=[(a, b)])
    assert F.both_flip_mechanisms(F.Setting("direct", k), TRIPLE)


def test_independent_noise_gives_no_signal():
    sets = F.plan((1, 2, 4))
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), TRIPLE)
    med, direct = res.metrics["mediated"], res.metrics["direct"]
    assert abs(med["lam"]) < 4 * med["lam_se"]
    assert res.metrics["lam_sigma"] < 3
    assert any(line.startswith("No joint depolarizing part") for line in res.lines)
    # a directly gated pair carries the ordinary two-qubit depolarizing part: 0.06 * 16/15
    assert direct["lam"] == pytest.approx(0.064, abs=4 * direct["lam_se"] + 0.003)
    assert res.metrics["bell-mediated"]["entangled"] and res.metrics["bell-direct"]["entangled"]


def test_injected_joint_term_is_recovered():
    sets = F.plan((1, 2))
    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(sets, F.simulate(sets, TRIPLE, noise, 60_000, seed=5), TRIPLE)
    med = res.metrics["mediated"]
    assert med["lam"] == pytest.approx(0.03, abs=4 * med["lam_se"])
    assert res.metrics["lam_sigma"] > 5
    assert any(line.startswith("EXCESS") for line in res.lines)


def test_noiseless_model_is_exact():
    sets = F.plan((1, 2))
    res = F.analyze(sets, F.simulate(sets, TRIPLE, F.Noise(), 4_000, seed=1), TRIPLE)
    for name in ("mediated", "direct"):
        for g in res.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1 and g["flip_both"] == 0
        assert res.metrics[f"bell-{name}"]["fidelity_lower"] == 1


def test_effect_that_does_not_grow_with_k_gets_no_verdict():
    """Hardware run 977780: preparations erased between rounds made lam jump between k; must not be averaged."""
    sets = F.plan((1, 2, 4))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 40_000, seed=3)
    for i, s in enumerate(sets):
        if s.variant == "mediated" and s.rounds == 2:  # outcomes forced to one value, like a wiped register
            bits[i][:, s.n_mid:] = False
    with pytest.raises(ValueError, match="decayed"):
        F.analyze(sets, bits, TRIPLE)


def test_preparation_dependent_correlation_is_flagged():
    sets = F.plan((1, 2))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=9)
    rng = np.random.default_rng(0)
    for i, s in enumerate(sets):
        if s.variant == "mediated" and s.sa == 1:  # correlated flips only when A starts in |1>
            hit = rng.random(len(bits[i])) < 0.02 * s.rounds
            bits[i][hit, s.n_mid] ^= True
            bits[i][hit, s.n_mid + 1] ^= True
    res = F.analyze(sets, bits, TRIPLE)
    assert any("differs between preparations" in line for line in res.lines)
    assert any(line.startswith("NO VERDICT") for line in res.lines)


def test_flag_on_the_direct_gate_withholds_only_the_ratio_that_uses_it():
    """Hardware run 977810-977831: the direct gate's lam depended on the input (p = 5e-5), the mediated pair's did not."""
    sets = F.plan((1, 2))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=9)
    rng = np.random.default_rng(0)
    for i, s in enumerate(sets):
        if s.variant == "direct" and s.sa == 1:
            hit = rng.random(len(bits[i])) < 0.02 * s.rounds
            bits[i][hit, s.n_mid] ^= True
            bits[i][hit, s.n_mid + 1] ^= True
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["flags"] == []
    assert any("direct: lam differs between preparations" in f for f in res.metrics["direct_flags"])
    assert not any(line.startswith("NO VERDICT") for line in res.lines)
    assert any(line.startswith("No joint depolarizing part") for line in res.lines)
    assert any("§2.2" in line and "withheld" in line for line in res.lines)
    assert "c_vs_direct_joint_upper95" not in res.metrics


def test_circuits_keep_every_cz_on_pinned_tuna9_qubits():
    pm = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **F.transpile_options(TRIPLE))
    for s in F.plan((1, 2)):
        isa = pm.run(F.circuit(s, TRIPLE))
        assert "reset" not in isa.count_ops()
        czs = [tuple(sorted(isa.find_bit(q).index for q in inst.qubits))
               for inst in isa.data if inst.operation.name == "cz"]
        if s.mediated:
            assert czs == [(0, 1), (1, 3)] * s.rounds
        elif s.variant in ("direct", "bell-direct"):
            assert czs == [(0, 1)] * s.rounds
        else:
            assert czs == []


def test_routing_is_refused_instead_of_silently_moving_qubits():
    bad = (0, 3, 1)  # 0-3 is not coupled on Tuna-9
    pm = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **F.transpile_options(bad))
    with pytest.raises(Exception, match="not routed"):
        pm.run(F.circuit(F.Setting("mediated", 1), bad))


def test_check_triple():
    assert F.check_triple(TRIPLE, TUNA9_EDGES) == TRIPLE
    with pytest.raises(ValueError, match="must be coupled"):
        F.check_triple((0, 3, 1), TUNA9_EDGES)
    with pytest.raises(ValueError, match="coupled directly"):
        F.check_triple((0, 1, 2), [(0, 1), (1, 2), (0, 2)])
    with pytest.raises(ValueError, match="distinct"):
        F.check_triple((0, 0, 1))


def test_qiskit_circuits_and_software_frame_on_ideal_simulator():
    exp = X.fdnc(TRIPLE, [1, 2])
    ex = make_target("ideal", seed=3).run(exp.circuits, 1_500, memory=True, transpile_options=exp.transpile)
    report = exp.analyze(ex)
    for name in ("mediated", "direct"):
        for g in report.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1
        # the XX correlation of the mediated Bell pair is +1 only after the Z_A^m correction
        assert report.metrics[f"bell-{name}"]["fidelity_lower"] == 1
    settings = F.plan([1, 2])
    i = next(i for i, s in enumerate(settings) if s.variant == "mediated" and s.rounds == 2)
    mids = F.bits_from_strings(ex.results[i].bitstrings, settings[i].n_clbits)[:, :2]
    assert (0.4 < mids.mean(axis=0)).all() and (mids.mean(axis=0) < 0.6).all()


def test_chi2_sf_matches_tables():
    for x, dof in ((3.841, 1), (5.991, 2), (7.815, 3), (9.488, 4)):
        assert F.chi2_sf(x, dof) == pytest.approx(0.05, abs=2e-4)
    assert F.chi2_sf(0.0, 3) == 1.0


def test_bits_and_packing_roundtrip():
    bits = F.bits_from_strings(["001", "110"], 3)
    assert bits.tolist() == [[True, False, False], [False, True, True]]
    rng = np.random.default_rng(0)
    raw = rng.random((1001, 5)) < 0.3
    assert (F.unpack(F.pack(raw)) == raw).all()
    for bad in (["01"], ["0x3"], ["0 1"]):
        with pytest.raises(ValueError):
            F.bits_from_strings(bad, 3)


def test_plan_rejects_bad_input_and_is_shuffled():
    for rounds in ([0, 1], [1], []):
        with pytest.raises(ValueError):
            F.plan(rounds)
    with pytest.raises(ValueError):
        F.plan([1, 2], ["teleport"])
    sets = F.plan([1, 2])
    assert len(sets) == 4 + 2 * (2 * 4 + 2)
    assert [s.variant for s in sets] != sorted(s.variant for s in sets)
    assert F.plan([1, 2]) == sets  # seeded: the saved meta maps results back


def test_setting_names_roundtrip_and_round_selection():
    sets = F.plan([1, 2, 4])
    assert [F.setting_from_name(s.name) for s in sets] == sets
    bits = F.simulate(sets, TRIPLE, F.Noise(), 10, seed=0)
    kept, _ = F.select_rounds(sets, bits, [1, 2])
    assert all(s.rounds in (1, 2) for s in kept if s.variant in F.VARIANTS)
    assert sum(s.variant == "spam" for s in kept) == 4 and sum(s.variant.startswith("bell") for s in kept) == 4
    with pytest.raises(ValueError):
        F.setting_from_name("fdnc-mediated-k1-2+")


def _memory_strings(bits: np.ndarray) -> list[str]:
    n = bits.shape[1]
    raw = (bits[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
    return [raw[i:i + n] for i in range(0, len(raw), n)]


def test_saved_run_is_reanalysed_and_written_as_strict_json(tmp_path, monkeypatch):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2, 4])
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 20_000, seed=4)]
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    before = json.loads(path.read_text())

    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,2", "--write-metrics"]) == 0

    def reject(constant):
        raise AssertionError(f"non-strict JSON: {constant}")

    data = json.loads(path.read_text(), parse_constant=reject)
    assert data["shots"] == before["shots"] and data["meta"] == before["meta"]
    assert data["analysis"]["use_rounds"] == [1, 2]
    assert data["metrics"]["mediated"]["fit"]["dof"] == 0 and data["metrics"]["mediated"]["fit_p"] is None
    assert data["metrics"]["flags"] == [] and data["metrics"]["lam_sigma"] < 3
    assert cli._finite({"a": [float("nan"), 1.0, float("inf")]}) == {"a": [None, 1.0, None]}
