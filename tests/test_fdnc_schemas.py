import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA9_EDGES, TWIRL_PLAN, tuna9
from qiskit.transpiler import generate_preset_pass_manager

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import make_target


def test_circuits_keep_every_cz_on_pinned_tuna9_qubits():
    pm = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **F.transpile_options(TRIPLE))
    a, m, b = TRIPLE
    plans = (F.plan((1, 2)) + F.plan((1, 2), preps=((0, 0), (0, 1)), phase_bell=True)
             + F.plan((1, 2), variants=("mediated-barrier", "mid-only"), preps=((0, 0), (0, 1)), phase_bell=True)
             + [s for s in TWIRL_PLAN if s.rounds <= 2])
    for s in plans:
        isa = pm.run(F.circuit(s, TRIPLE))
        assert "reset" not in isa.count_ops()
        ops = [(inst.operation.name, {isa.find_bit(q).index for q in inst.qubits}) for inst in isa.data]
        if s.mediated:
            # bellp-mediated, mediated-barrier: a barrier on the target between CZ(M,B) and M's measurement
            for r in range(s.rounds):
                last_cz = [i for i, (n, qs) in enumerate(ops) if n == "cz" and qs == {m, b}][r]
                meas = [i for i, (n, qs) in enumerate(ops) if n == "measure" and qs == {m}][r]
                fenced = any(n == "barrier" and b in qs for n, qs in ops[last_cz + 1:meas])
                assert fenced == s.barrier_before_mid, s.name
        if s.variant == "mid-only":
            # B's preparation is fenced off from M's first measurement, as in the witness
            meas = [i for i, (n, qs) in enumerate(ops) if n == "measure" and qs == {m}]
            assert len(meas) == s.rounds and any(n == "barrier" and b in qs for n, qs in ops[:meas[0]]), s.name
        czs = [tuple(sorted(isa.find_bit(q).index for q in inst.qubits))
               for inst in isa.data if inst.operation.name == "cz"]
        if s.mediated:
            assert czs == [(0, 1), (1, 3)] * s.rounds
        elif s.variant in ("direct", "bell-direct", "bellp-direct"):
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


def test_plan_with_preparations_and_phase_robust_bell():
    sets = F.plan((1, 2, 4), preps=A0, phase_bell=True)
    kinds = [s.variant for s in sets]
    assert kinds.count("spam") == 2 and kinds.count("mediated") == 6 and kinds.count("direct") == 6
    assert sorted(s.basis for s in sets if s.variant == "bellp-mediated") == sorted(F.BELL_PHASE_BASES)
    assert len({s.name for s in sets}) == len(sets) == 24
    assert all(F.setting_from_name(s.name) == s for s in sets)
    assert {(s.sa, s.sb) for s in sets if s.variant in ("spam", *F.VARIANTS)} == set(A0)
    assert F.plan((1, 2, 4)) == F.plan((1, 2, 4), preps=F.SIGNS, phase_bell=False)  # defaults unchanged
    with pytest.raises(ValueError):
        F.plan((1, 2), preps=[(0, 0)])
    assert F.parse_preps("0+, 0-") == F.parse_preps("0-,0+") == A0
    assert F.plan((1, 2), preps=A0[::-1]) == F.plan((1, 2), preps=A0)  # order does not change the shuffle
    assert F.plan((1, 2), preps=F.SIGNS[::-1]) == F.plan((1, 2))
    for bad in ("0+", "0+,2-", "0x,1+", "0+,0+"):
        with pytest.raises(ValueError):
            F.parse_preps(bad)


def test_phase_robust_bell_circuit_runs_the_target_gate_before_the_mediator_is_measured():
    a, m, b = TRIPLE
    ops = F.build_ops(F.Setting("bellp-mediated", 1, basis="YX"), TRIPLE)
    i = ops.index(("cx", m, b))
    assert ops[i + 1] == ("barrier", a, m, b) and ops[i + 2] == ("mid", m, 0)
    assert ops[-2:] == [("my", a, 1), ("mx", b, 2)]
    legacy = F.build_ops(F.Setting("bell-mediated", 1, basis="ZZ"), TRIPLE)
    assert legacy[legacy.index(("cx", m, b)) + 1] == ("mid", m, 0)  # earlier runs keep their exact circuits
