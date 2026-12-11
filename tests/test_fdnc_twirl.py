import itertools
import math

import numpy as np
import pytest
from fdnc_support import A0, RUNS, TRIPLE, TUNA_LIKE, TWIRL_PLAN, tuna9
from qiskit.transpiler import generate_preset_pass_manager

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import make_target


def test_image_through_cx_undoes_every_pauli():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    cx = QuantumCircuit(2)
    cx.cx(0, 1)
    for pc, pt in itertools.product("IXYZ", repeat=2):
        qc = QuantumCircuit(2)
        for q, p in ((0, pc), (1, pt)):
            if p != "I":
                getattr(qc, p.lower())(q)
        qc.cx(0, 1)
        for q, p in zip((0, 1), F._image_through_cx(pc, pt), strict=True):
            if p != "I":
                getattr(qc, p.lower())(q)
        assert Operator(qc).equiv(Operator(cx)), (pc, pt)


def _skeleton(ops):
    return [op for op in ops if op[0] not in ("pauli", "barrier")]


def test_twirl_plan_and_circuits():
    a, m, b = TRIPLE
    kinds = [s.variant for s in TWIRL_PLAN]
    assert kinds.count("spam") == 8 and kinds.count("twirled") == 48 and kinds.count("mediated-barrier") == 24
    assert kinds.count("bellp-mediated") == 5 and len(TWIRL_PLAN) == 85
    assert all(F.setting_from_name(s.name) == s for s in TWIRL_PLAN) and len({s.name for s in TWIRL_PLAN}) == 85
    assert F.Setting("twirled", 2, 0, 1, instance=5).name == "fdnc-twirled-k2-0--t5"
    assert F.setting_from_name("fdnc-spam-k0-0+-t3") == F.Setting("spam", 0, 0, 0, instance=3)
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-twirled-k2-0-")  # a twirled circuit is always one of its instances
    paulis = set()
    for s in (s for s in TWIRL_PLAN if s.variant == "twirled"):
        ops = F.build_ops(s, TRIPLE)
        assert ops == F.build_ops(s, TRIPLE)  # the Paulis follow from the circuit's name
        plain = F.Setting("mediated-barrier", s.rounds, s.sa, s.sb)
        assert _skeleton(ops) == _skeleton(F.build_ops(plain, TRIPLE))  # the same gates, measurements and frame
        for i, op in enumerate(ops):
            if op[0] == "cx":  # the idle qubit's two equal Paulis are fenced off the CX on both sides
                assert ops[i - 1] == ops[i + 1] == ("barrier", a, m, b)
            if op[0] == "mid":
                assert ops[i - 1] == ("barrier", a, m, b) and ops[i + 1:i + 3] == [("joint", a, b), ("barrier", a, m, b)]
        paulis |= {(op[1], op[2]) for op in ops if op[0] == "pauli"}
    assert paulis == set(itertools.product((a, m, b), "XYZ"))
    with pytest.raises(ValueError, match="at least 8 twirl instances"):
        F.plan_twirl((1, 2), 4, 4, preps=A0)
    with pytest.raises(ValueError, match="planned by plan_twirl"):
        F.plan((1, 2), variants=("twirled",), preps=A0, phase_bell=True)  # unnumbered: could not be read back
    with pytest.raises(ValueError, match="needs --phase-robust-bell"):
        X.fdnc(TRIPLE, [1, 2], preps=A0, twirl=8)
    with pytest.raises(ValueError, match="pick one"):
        X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True, mid_only=True, twirl=8)
    exp = X.fdnc(TRIPLE, [1, 2, 4], preps=A0, phase_bell=True, twirl=8, copies=4)
    assert exp.meta["settings"] == [s.name for s in TWIRL_PLAN] and exp.meta["twirl"] == {"instances": 8, "copies": 4}


@pytest.mark.parametrize("k", [1, 2])
def test_no_one_sided_fault_reaches_the_other_outcome_when_twirled(k):
    # Paulis are Cliffords that only flip signs: the supports of Z_A and X_B carried back are those of the plain
    # witness, whatever the instance. Two instances, A in |0> and |1>, keep the O(length^2) check short.
    for t, (sa, sb) in itertools.product(range(2), ((0, 0), (1, 1))):
        assert F.one_sided_faults(F.Setting("twirled", k, sa, sb, instance=t), (4, 2, 5)) == []


def test_twirled_circuits_are_the_ideal_witness():
    for s, arr in zip(TWIRL_PLAN, F.simulate(TWIRL_PLAN, TRIPLE, F.Noise(), 64, seed=1), strict=True):
        if not s.variant.startswith("bell"):
            z, x = F._zx(s, arr, "B")
            assert (z == 1).all() and (x == 1).all(), s.name
    exp = X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True, twirl=8, copies=4)  # the qiskit circuits, transpiled
    report = exp.analyze(make_target("ideal", seed=3).run(exp.circuits, 200, memory=True,
                                                          transpile_options=exp.transpile))
    assert report.metrics["flags"] == [] and report.metrics["bellp-mediated"]["entangled"]
    assert all(v == 0 for v in report.metrics["twirled"]["y"].values())
    assert any(line.startswith("Not detected") for line in report.lines)


def test_mixture_covariance_is_the_covariance_of_the_pooled_shots():
    rng = np.random.default_rng(0)
    cells, pooled = [], []
    for _ in range(2):  # preparations
        inst, zs, xs = {}, [], []
        for t in range(5):  # instances whose means differ
            z = np.where(rng.random(3000) < 0.1 + 0.05 * t, -1.0, 1.0)
            x = np.where(rng.random(3000) < 0.3 - 0.04 * t, -1.0, 1.0)
            inst[t] = F._sums(z, x, window=1 << 20)
            zs.append(z)
            xs.append(x)
        cells.append(inst)
        pooled.append((np.concatenate(zs), np.concatenate(xs), zs, xs))
    cov, zx, between, _ = F._mixture_point(cells)
    n = sum(len(z) for z, *_ in pooled)
    assert cov == pytest.approx(sum(len(z) * np.cov(z, x)[0, 1] for z, x, *_ in pooled) / n, rel=1e-3)
    assert zx == pytest.approx(sum((z * x).sum() for z, x, *_ in pooled) / n)
    means = [(np.array([v.mean() for v in zs]), np.array([v.mean() for v in xs])) for *_, zs, xs in pooled]
    assert between == pytest.approx(sum(3000 * np.sum((mz - mz.mean()) * (mx - mx.mean())) for mz, mx in means) / n)
    assert between < 0  # A's flips rise with the instance number, B's fall


def test_twirl_run_on_the_noise_model():
    bits = F.simulate(TWIRL_PLAN, TRIPLE, TUNA_LIKE, 20_000, seed=3)
    res = F.analyze(TWIRL_PLAN, bits, TRIPLE)
    m = res.metrics
    assert m["verdict_witness"] == "twirled" and m["flags"] == [] and m["copies_notes"] == []
    assert abs(m["lam_sigma"]) < 3 and any(line.startswith("Not detected") for line in res.lines)
    assert m["twirled"]["instances"] == {0: 4, 1: 8, 2: 8, 4: 8} and m["mediated-barrier"]["instances"][4] == 4
    assert m["untwirled_minus_twirled"]["outcome"] == "not resolved"
    with pytest.raises(ValueError, match="a twirl run"):
        F.growth_shape(TWIRL_PLAN, bits, "mediated-barrier")
    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(TWIRL_PLAN, F.simulate(TWIRL_PLAN, TRIPLE, noise, 20_000, seed=3), TRIPLE)
    tw = res.metrics["twirled"]
    assert tw["lam"] == pytest.approx(0.03, abs=4 * tw["lam_se"]) and res.metrics["lam_sigma"] > 5
    assert any(line.startswith("EXCESS: joint part on a pair that never interacted, after twirling")
               for line in res.lines)


def test_drift_between_circuits_blocks_the_twirled_verdict():
    plan = F.plan_twirl((1, 2, 4), 16, 16, preps=A0)
    rng = np.random.default_rng(10)
    out = []
    for s, arr in zip(plan, F.simulate(plan, TRIPLE, TUNA_LIKE, 8000, seed=3), strict=True):
        arr = arr.copy()
        if s.variant in ("twirled", "mediated-barrier") and rng.random() < 0.5:
            q = 0.03 * s.rounds  # this circuit ran in a bad stretch: A and B flip more, independently in each shot
            arr[rng.random(len(arr)) < q, s.n_mid] ^= True
            arr[rng.random(len(arr)) < q, s.n_mid + 1] ^= True
        out.append(arr)
    res = F.analyze(plan, out, TRIPLE)
    assert res.metrics["drift_between_copies"]["sigma"] > 5
    assert res.metrics["lam_sigma"] > 3  # the drift alone would read as a HINT on the twirled witness
    assert any(line.startswith("NO VERDICT: identical copies drift together") and "more than 0.25" in line
               for line in res.lines)


def test_twirl_analysis_rejects_incomplete_runs():
    bits = F.simulate(TWIRL_PLAN, TRIPLE, F.Noise(), 64, seed=1)
    pairs = list(zip(TWIRL_PLAN, bits, strict=True))
    for drop, words in (
        (lambda s: s.variant == "mediated-barrier" and s.rounds == 4, "same k"),
        (lambda s: s.variant == "twirled" and (s.rounds, s.sb, s.instance) == (2, 1, 3), "different instances"),
        (lambda s: s.variant == "twirled" and s.instance >= 4, "4 instances per preparation, the error needs 8"),
    ):
        kept = [(s, b) for s, b in pairs if not drop(s)]
        with pytest.raises(ValueError, match=words):
            F.analyze([s for s, _ in kept], [b for _, b in kept], TRIPLE)
    # too few copies: no exception, but drift between circuits is unchecked, so no verdict
    kept = [(s, b) for s, b in pairs if not (s.variant == "mediated-barrier" and s.instance >= 2)]
    res = F.analyze([s for s, _ in kept], [b for _, b in kept], TRIPLE)
    assert "NO VERDICT: no usable untwirled copies: drift between circuits is not checked" in res.lines
    assert "the error needs 4" in res.metrics["copies_no_fit"] and "untwirled_minus_twirled" not in res.metrics
    with pytest.raises(ValueError, match="appears twice"):
        F.analyze(TWIRL_PLAN + [TWIRL_PLAN[0]], bits + [bits[0]], TRIPLE)


def test_twirl_removes_coherent_errors_end_to_end():
    """The qiskit circuits, transpiled to Tuna-9's gates, on aer with a fixed coherent error on every CZ of A-M and
    M-B: the untwirled copies pick up a curved, input-dependent covariance, the mixture of twirled instances none,
    so the twirl Paulis survive the transpiler (an optimiser that merged them would leave the coherent error)."""
    from qiskit.quantum_info import Pauli
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, coherent_unitary_error
    from scipy.linalg import expm

    rng = np.random.default_rng(3)
    nm = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    a, m, b = TRIPLE
    for pair in ((a, m), (m, b)):
        h = sum(rng.normal() * Pauli("".join(p)).to_matrix() for p in itertools.product("IXYZ", repeat=2)
                if "".join(p) != "II")
        for qs in (pair, pair[::-1]):
            nm.add_quantum_error(coherent_unitary_error(expm(-0.05j * h)), "cz", list(qs))
    exp = X.fdnc(TRIPLE, [1, 2, 4, 8], preps=A0, phase_bell=True, twirl=16, copies=8)
    settings = [F.setting_from_name(n) for n in exp.meta["settings"]]
    isa = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **exp.transpile).run(exp.circuits)
    res = AerSimulator(noise_model=nm).run(isa, shots=2000, memory=True, seed_simulator=11).result()
    bits = [F.bits_from_strings(res.get_memory(i), s.n_clbits) for i, s in enumerate(settings)]
    m_ = F.analyze(settings, bits, TRIPLE).metrics
    cp, tw = m_["mediated-barrier"], m_["twirled"]
    assert cp["y"][8] > 0.05 and m_["copies_notes"]  # the coherent error flags the copies (nonlinear, input-dependent)
    assert all(abs(tw["y"][k]) < 4 * tw["y_se"][k] + 1e-9 for k in (1, 2, 4, 8))
    assert m_["flags"] == [] and abs(m_["lam_sigma"]) < 3
    assert m_["untwirled_minus_twirled"]["outcome"] == "positive"  # printed although the copies are flagged


def test_twirl_on_the_command_line(capsys):
    from qlab import cli

    base = ["fdnc", "--triple", "0,1,3", "--rounds", "1,2", "--preps", "0+,0-", "--stim"]
    for extra, words in ((["--twirl", "8"], "--twirl needs --phase-robust-bell"),
                         (["--twirl", "8", "--mid-only", "--phase-robust-bell"], "pick one"),
                         (["--copies", "4", "--phase-robust-bell"], "--copies goes with --twirl"),
                         (["--twirl", "4", "--phase-robust-bell"], "at least 8 twirl instances")):
        assert cli.main(base + extra) == 2
        assert words in capsys.readouterr().err
    assert cli.main(base + ["--twirl", "8", "--copies", "4", "--phase-robust-bell", "-s", "4000", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "[61 circuits x 4000 shots, simulator]" in out
    assert "twirled: lam = " in out and "untwirled copies: lam = " in out and "Drift between circuits" in out
    saved = RUNS / "20261210-142859-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--twirl", "8", "--phase-robust-bell"]) == 2
    assert "choose the circuits of a new run" in capsys.readouterr().err


def _segments(qc):
    """Instructions between barriers."""
    out, cur = [], []
    for inst in qc.data:
        if inst.operation.name == "barrier":
            out.append(cur)
            cur = []
        else:
            cur.append(inst)
    return out + [cur]


def _segment_operator(qc, insts, active):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    sub = QuantumCircuit(len(active))
    for inst in insts:
        sub.append(inst.operation, [active.index(qc.find_bit(q).index) for q in inst.qubits])
    return Operator(sub)


def test_transpiled_twirl_keeps_every_pauli_between_its_barriers():
    """Each stretch between two barriers of the transpiled circuit is the same operator as in the circuit this code
    builds: no twirl Pauli (of an idle qubit, of M's measurement window) is cancelled or moved across a barrier."""
    pm = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **F.transpile_options(TRIPLE))
    active = list(TRIPLE)
    for s in [s for s in TWIRL_PLAN if s.variant == "twirled" and s.rounds <= 2][:12]:
        qc = F.circuit(s, TRIPLE)
        isa = pm.run(qc)
        mine, theirs = _segments(qc), _segments(isa)
        assert len(mine) == len(theirs), s.name
        for x, y in zip(mine, theirs, strict=True):
            if any(i.operation.name == "measure" for i in x + y):
                continue
            assert _segment_operator(qc, x, active).equiv(_segment_operator(isa, y, active)), s.name


def _unitary_ops(ops, triple):
    """The circuit with M's mid-circuit measurement as its H alone and no final measurements."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(3)
    for op in ops:
        kind, args = op[0], op[1:]
        q = [triple.index(v) for v in args if isinstance(v, int) and v in triple]
        if kind in ("x", "h"):
            getattr(qc, kind)(q[0])
        elif kind == "pauli":
            getattr(qc, args[1].lower())(q[0])
        elif kind == "cx":
            qc.cx(q[0], q[1])
        elif kind == "mid":
            qc.h(q[0])
    return Operator(qc)


def test_twirled_circuit_is_the_untwirled_unitary():
    for k, (sa, sb), t in itertools.product((1, 2, 3), F.SIGNS, range(10)):
        tw = F.build_ops(F.Setting("twirled", k, sa, sb, instance=t), TRIPLE)
        plain = F.build_ops(F.Setting("mediated-barrier", k, sa, sb), TRIPLE)
        assert _unitary_ops(tw, TRIPLE).equiv(_unitary_ops(plain, TRIPLE)), (k, sa, sb, t)


def test_jackknife_error_matches_the_spread_over_instance_draws():
    """Instances that differ (their own error rates and their own joint flips, as coherent errors seen through
    different twirls would): the jackknife errors of y_k and of lam match their spread over repeated draws."""
    rng = np.random.default_rng(5)
    ys, ses, lams, lam_ses = [], [], [], []
    for _ in range(200):
        by = {}
        for k, sb in itertools.product((1, 2, 4), (0, 1)):
            cell = {}
            for t in range(16):
                n = 1500
                a_t, b_t, q_t = rng.uniform(0.02, 0.10, 2).tolist() + [rng.uniform(0, 0.03) * k]
                both = rng.random(n) < q_t
                z = np.where((rng.random(n) < a_t) ^ both, -1.0, 1.0)
                x = np.where((rng.random(n) < b_t) ^ both, -1.0, 1.0)
                cell[t] = F._sums(z, x, 4096)
            by[(k, 0, sb)] = cell
        cur = F._mixture_curve(by, [(0, 0), (0, 1)], [1, 2, 4], "synthetic", 8)
        ys.append(cur.y[1])
        ses.append(cur.se[1])
        lams.append(cur.lam)
        lam_ses.append(cur.lam_se)
    assert np.sqrt(np.mean(np.square(ses))) == pytest.approx(np.std(ys, ddof=1), rel=0.15)
    assert np.sqrt(np.mean(np.square(lam_ses))) == pytest.approx(np.std(lams, ddof=1), rel=0.15)


def test_linearity_flag_keeps_its_rate_when_the_instance_spread_grows_with_k():
    """The chi^2 of the linearity flag is the best line's in the jackknife errors, not the fixed-weight line's:
    with errors that grow with k (the spread of instances under coherent errors) the latter flags 3-5x too often."""
    rng = np.random.default_rng(7)
    ks, shot = [1, 2, 4, 8], {1: 0.001, 2: 0.0015, 4: 0.0025, 8: 0.005}
    true = {k: shot[k] * f for k, f in zip(ks, (1, 1, 1.5, 3), strict=True)}
    flagged = 0
    for _ in range(10_000):
        y = {k: 0.001 * k + rng.normal(0, true[k]) for k in ks}
        se = {k: true[k] * math.sqrt(rng.chisquare(31) / 31) for k in ks}  # a jackknife over 32 instances
        flagged += F._fit_fixed(ks, y, se, shot).p < F.P_FLAG
    assert flagged / 10_000 < 0.02
    y, se = {1: 0.01, 2: 0.025, 4: 0.04, 8: 0.09}, {1: 0.002, 2: 0.002, 4: 0.006, 8: 0.02}
    fixed, best = F._fit_fixed(ks, y, se, shot), F._wls(ks, [y[k] for k in ks], [se[k] for k in ks])
    assert fixed.chi2 == pytest.approx(best.chi2) and fixed.slope != pytest.approx(best.slope)


def test_sigma_of_a_twirled_reading_that_is_not_a_number():
    assert math.isnan(F._t_sig(math.nan, 1.0, 10)) and math.isnan(F._t_sig(1.0, math.nan, 10))
    assert F._t_sig(0.3, 0.0, 10) == math.inf and F._t_sig(-0.3, 0.0, 10) == -math.inf
    assert F._t_sig(0.0, 0.0, 10) == 0.0
    cur = F.Mixture("x", {}, {}, {}, {}, {}, {}, {}, F.Fit(0.01, math.nan, 0.0, 2), 0.01, math.nan, 30.0)
    sig, hi, text = F._reading(cur)  # used to give sigma 0 and then crash on the printed bound
    assert math.isnan(sig) and math.isnan(hi) and text.startswith("no reading")


def _window_paulis_on_a(ops, a, m, b):
    """A's Paulis right after each of M's measurement windows: the round's closing barrier fences them off (before
    the window they run together with the second cycle's closing Paulis, so only this side is clean)."""
    out = []
    for i, op in enumerate(ops):
        if op[0] != "mid":
            continue
        j = i + 3
        while j < len(ops) and ops[j][0] == "pauli":
            out += [ops[j][2]] if ops[j][1] == a else []
            j += 1
    return out


def test_iz_window_keeps_a_in_its_prepared_state_while_m_is_measured():
    a, m, b = TRIPLE
    plan = F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ")
    tw = [s for s in plan if s.variant == "twirled"]
    assert len(tw) == 48 and all(s.name.endswith("-iz") and s.window_a == "IZ" for s in tw)
    assert all(F.setting_from_name(s.name) == s for s in plan) and len({s.name for s in plan}) == len(plan)
    assert [s.name for s in plan if s.variant != "twirled"] == [s.name for s in TWIRL_PLAN if s.variant != "twirled"]
    assert not any("-iz" in s.name for s in TWIRL_PLAN)
    with pytest.raises(ValueError, match="-iz belongs to twirled circuits only"):
        F.setting_from_name("fdnc-mediated-barrier-k2-0+-t1-iz")
    with pytest.raises(ValueError, match="A's window Paulis"):
        F.plan_twirl((1, 2), 8, 4, preps=A0, window_a="XZ")
    with pytest.raises(ValueError, match="other than IXYZ only when twirled"):
        F.Setting("mediated-barrier", 2, 0, 0, instance=1, window_a="IZ")
    with pytest.raises(ValueError, match="one of"):
        F.Setting("twirled", 2, 0, 0, instance=1, window_a="XY")

    seen_iz, seen_full = set(), set()
    for s in tw:
        ops = F.build_ops(s, TRIPLE)
        seen_iz |= set(_window_paulis_on_a(ops, a, m, b))
        plain = F.build_ops(F.Setting("mediated-barrier", s.rounds, s.sa, s.sb), TRIPLE)
        assert _skeleton(ops) == _skeleton(plain)
        full = F.Setting("twirled", s.rounds, s.sa, s.sb, instance=s.instance)
        seen_full |= set(_window_paulis_on_a(F.build_ops(full, TRIPLE), a, m, b))
    assert seen_iz == {"Z"} and {"X", "Y"} <= seen_full  # the check sees X and Y where the full twirl has them
    for k, t in itertools.product((1, 2, 3), range(4)):
        s = F.Setting("twirled", k, 0, 1, instance=t, window_a="IZ")
        assert _unitary_ops(F.build_ops(s, TRIPLE), TRIPLE).equiv(
            _unitary_ops(F.build_ops(F.Setting("mediated-barrier", k, 0, 1), TRIPLE), TRIPLE))
    assert F.one_sided_faults(F.Setting("twirled", 2, 0, 0, instance=1, window_a="IZ"), (4, 2, 5)) == []

    for s, arr in zip(plan, F.simulate(plan, TRIPLE, F.Noise(), 64, seed=1), strict=True):
        if not s.variant.startswith("bell"):
            z, x = F._zx(s, arr, "B")
            assert (z == 1).all() and (x == 1).all(), s.name
    res = F.analyze(plan, F.simulate(plan, TRIPLE, TUNA_LIKE, 10_000, seed=4), TRIPLE)
    assert res.metrics["verdict_witness"] == "twirled" and abs(res.metrics["lam_sigma"]) < 3
    assert any(line.startswith("In M's measurement window A gets only I or Z") for line in res.lines)
    full = F.analyze(TWIRL_PLAN, F.simulate(TWIRL_PLAN, TRIPLE, TUNA_LIKE, 4000, seed=5), TRIPLE)
    assert not any("A gets only I or Z" in line for line in full.lines)

    exp = X.fdnc(TRIPLE, [1, 2, 4], preps=A0, phase_bell=True, twirl=8, copies=4, twirl_window_a="IZ")
    assert exp.meta["settings"] == [s.name for s in plan]
    assert exp.meta["twirl"] == {"instances": 8, "copies": 4, "window_a": "IZ"}
    assert "A gets only I or Z" in exp.meta["witness"]
    with pytest.raises(ValueError, match="--twirl-window-a goes with --twirl"):
        X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True, mid_only=True, twirl_window_a="IZ")


def test_iz_window_on_the_command_line(capsys):
    from qlab import cli

    base = ["fdnc", "--triple", "0,1,3", "--rounds", "1,2", "--preps", "0+,0-", "--stim", "--phase-robust-bell"]
    assert cli.main(base + ["--twirl-window-a", "IZ"]) == 2
    assert "--twirl-window-a goes with --twirl" in capsys.readouterr().err
    assert cli.main(base + ["--twirl", "8", "--copies", "4", "--twirl-window-a", "IZ", "-s", "4000", "--seed", "2"]) == 0
    assert "twirled: lam = " in capsys.readouterr().out
    saved = RUNS / "20261211-025437-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--twirl-window-a", "IZ"]) == 2
    assert "--twirl-window-a, --probe and --probe-rounds choose the circuits of a new run" in capsys.readouterr().err
