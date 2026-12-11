import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager

from qlab import backends as B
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
    assert any(line.startswith("Not detected") for line in res.lines)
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
    """Hardware run 977810-977831: the direct gate's lam depended on the input (p = 5e-5), the mediated one's not."""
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
    assert any(line.startswith("Not detected") for line in res.lines)
    assert any("§2.2" in line and "withheld" in line for line in res.lines)
    assert "c_vs_direct_joint_upper95" not in res.metrics
    # the gate-error comparison uses the direct gate's fidelity decay, not its covariance, so it stays
    assert res.metrics["c_vs_gate_error_upper95"] > 0


def _inject_prep_dependent_flips(sets, bits, variant, rate=0.02):
    rng = np.random.default_rng(0)
    for i, s in enumerate(sets):
        if s.variant == variant and s.sa == 1:
            hit = rng.random(len(bits[i])) < rate * s.rounds
            bits[i][hit, s.n_mid] ^= True
            bits[i][hit, s.n_mid + 1] ^= True


def test_flags_on_both_gates_give_no_verdict():
    sets = F.plan((1, 2))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=9)
    _inject_prep_dependent_flips(sets, bits, "direct")
    _inject_prep_dependent_flips(sets, bits, "mediated")
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["flags"] and res.metrics["direct_flags"]
    assert any(line.startswith("NO VERDICT") for line in res.lines)
    assert not any(line.startswith("Not detected") for line in res.lines)
    assert "c_vs_gate_error_upper95" not in res.metrics


def test_run_without_entanglement_check_gets_no_verdict():
    sets = F.plan((1, 2), bell=False)
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 20_000, seed=2), TRIPLE)
    assert any("no bell-mediated circuits" in f for f in res.metrics["flags"])
    assert any("no bell-direct circuits" in f for f in res.metrics["reference_flags"])
    assert any(line.startswith("NO VERDICT") for line in res.lines)
    assert "c_vs_gate_error_upper95" not in res.metrics


def test_direct_gate_that_does_not_entangle_is_not_a_reference():
    sets = F.plan((1, 2))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 40_000, seed=6)
    rng = np.random.default_rng(1)
    for i, s in enumerate(sets):
        if s.variant == "bell-direct":
            bits[i][:, s.n_mid + 1] = rng.random(len(bits[i])) < 0.5
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["bell-direct"]["entangled"] is False
    assert res.metrics["flags"] == [] and res.metrics["reference_flags"]
    assert any(line.startswith("Not detected") for line in res.lines)
    assert "c_vs_gate_error_upper95" not in res.metrics and "c_vs_direct_joint_upper95" not in res.metrics


def test_decayed_cell_leaves_only_the_homogeneity_test():
    """Hardware run 977810-977831: at k=4 only preparation 1- had lost its signal (<zx> = 0.031)."""
    sets = F.plan((1, 2, 4))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 40_000, seed=12)
    rng = np.random.default_rng(2)
    for i, s in enumerate(sets):
        if s.variant == "mediated" and s.rounds == 4 and (s.sa, s.sb) == (1, 1):
            bits[i][:, s.n_mid:s.n_mid + 2] = rng.random((len(bits[i]), 2)) < 0.5
    res = F.analyze(sets, bits, TRIPLE)
    med = res.metrics["mediated"]
    assert [d.split(" (")[0] for d in med["homogeneity_dropped"]] == ["1- k=4"]
    assert set(med["per_preparation"]) == {"0+", "0-", "1+", "1-"}
    assert med["fit"]["dof"] == 1 and "4" in med["groups"]
    assert any("leaves out 1- k=4" in line for line in res.lines)


def test_anticorrelated_flips_are_flagged():
    sets = F.plan((1, 2))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 40_000, seed=4)
    rng = np.random.default_rng(3)
    for i, s in enumerate(sets):
        if s.variant == "mediated":
            u = rng.random(len(bits[i]))
            p = 0.05 * s.rounds  # Z_A or X_B flips, never both
            bits[i][u < p, s.n_mid] ^= True
            bits[i][(u >= p) & (u < 2 * p), s.n_mid + 1] ^= True
    res = F.analyze(sets, bits, TRIPLE)
    assert any("below zero" in f for f in res.metrics["flags"])


def test_upper_bounds_are_rounded_up_and_never_negative():
    assert F._up(0.0037440, 4) == "0.0038" and F._up(0.2239, 2) == "0.23" and F._up(0.25, 2) == "0.25"
    sets = F.plan((1, 2))
    res = F.analyze(sets, F.simulate(sets, TRIPLE, F.Noise(p2=0.0, readout=0.02), 20_000, seed=8), TRIPLE)
    assert res.metrics["w_markov_upper95"] >= 0


def test_lower_bounds_are_rounded_down():
    assert F._down(0.68155, 3) == "0.681" and F._down(0.013452, 4) == "0.0134"
    assert F._down(-0.0430145, 3) == "-0.044" and F._down(0.25, 2) == "0.25" and F._down(0.29, 2) == "0.29"
    assert F._down(-0.0, 3) == "0.000" and F._down(-0.0004, 3) == "-0.001"


def test_sigma_is_cut_toward_zero():
    assert F._sigma(4.954) == "4.9" and F._sigma(4.954, "+") == "+4.9" and F._sigma(5.0) == "5.0"
    assert F._sigma(math.nextafter(5.0, 0)) == "4.9" and F._sigma(math.nextafter(3.0, 0), "+") == "+2.9"
    assert F._sigma(-11.47) == "-11.4" and F._sigma(math.nextafter(-3.0, 0)) == "-2.9" and F._sigma(0.0, "+") == "+0.0"
    assert F._sigma(-0.04, "+") == "+0.0" and F._sigma(float("nan")) == "nan" and F._sigma(float("-inf")) == "-inf"
    near = [t + d for t in (3.0, 5.0) for d in np.linspace(-0.2, 0.2, 401)]
    near += [math.nextafter(t, 0) for t in (3.0, 5.0)] + [math.nextafter(t, 10) for t in (3.0, 5.0)]
    for x in near:
        for t in (3.0, 5.0):
            assert (float(F._sigma(x)) >= t) == (x >= t), (x, t)
        assert (float(F._sigma(-x)) <= -3.0) == (-x <= -3.0), x


RUNS = Path(__file__).resolve().parent.parent / "runs"


@pytest.mark.parametrize("name, printed", [
    ("20261209-195956-fdnc_4-2-5-qi_Tuna-9.json", "HINT (4.9 sigma), not a result"),
    ("20261206-120303-fdnc_6-3-1-qi_Tuna-9.json", "mediated: lam is -11.4 sigma below zero"),
    ("20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", "Not detected (+2.4 sigma)"),
    ("20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", "Not detected (+0.7 sigma)"),  # 0.77: plain rounding prints +0.8
])
def test_saved_runs_print_sigma_cut_toward_zero(name, printed):
    sets, bits, triple, data = F.load_run(RUNS / name)
    assert printed in "\n".join(F.analyze(sets, bits, triple, data["meta"].get("window", 4096)).lines)


@pytest.mark.parametrize("name, rounds, printed", [
    ("20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", [1, 2],
     ["(A,B): <XX>=+0.623 <ZZ>=+0.740  ->  Bell fidelity >= 0.681 +-", "(0.0167, >= 0.0148)"]),
    ("20261206-120303-fdnc_6-3-1-qi_Tuna-9.json", None, ["Bell fidelity >= -0.044 +-"]),
    ("20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", None, ["= 0.817, >= 0.813 (95%)", "(0.0140, >= 0.0134)"]),
])
def test_saved_hardware_runs_print_the_lower_bounds_quoted_in_readme(name, rounds, printed):
    sets, bits, triple, data = F.load_run(RUNS / name)
    if rounds:
        sets, bits = F.select_rounds(sets, bits, rounds)
    out = "\n".join(F.analyze(sets, bits, triple, data["meta"].get("window", 4096)).lines)
    for text in printed:
        assert text in out


def test_phase_robust_bound_is_printed_rounded_down(monkeypatch):
    from qlab.fdnc import checks  # _phase_bell_check looks the name up in its own module

    monkeypatch.setattr(checks, "bell_fidelity_any_phase", lambda e: (0.9, 0.81396, 10.0))
    sets = F.plan((1, 2), preps=A0, phase_bell=True)
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 4096, seed=3), TRIPLE)
    assert sum("= 0.900, >= 0.813 (95%)" in line for line in res.lines) == 2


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


def _rec(name, status="completed", content="ok", batch=1, job=1, raw=("1", "0")):
    from qlab.backends import QIJobRecord

    return QIJobRecord(batch, job, name, status, content, {"1": 1, "0": 1} if raw else None, list(raw) if raw else None)


def test_resume_uses_only_jobs_that_ran_this_exact_file():
    from qlab.backends import TargetError, match_qi_jobs

    exp = X.fdnc(TRIPLE, [1, 2])
    a, b, c, d = (qc.name for qc in exp.circuits[:4])
    expected = {qc.name: "ok" for qc in exp.circuits}
    got = match_qi_jobs([_rec(a), _rec(b, content="other qubits"), _rec(c, status="failed"),
                         _rec(d, status="running"), _rec("bell", job=9)], exp.circuits, expected)
    assert set(got.found) == {a} and got.pending == [d]
    assert len(got.found[a].bitstrings[0]) == exp.circuits[0].num_clbits  # zero-padded to the register
    assert any("different file" in n for n in got.notes) and any("not part of this experiment" in n for n in got.notes)
    with pytest.raises(TargetError, match="again in batch 2"):
        match_qi_jobs([_rec(a), _rec(a, batch=2)], exp.circuits, expected)


def test_only_transient_errors_are_retried(monkeypatch):
    from qlab import backends as B

    class Status(Exception):
        def __init__(self, status):
            self.status = status

    assert B._transient(OSError()) and B._transient(TimeoutError()) and B._transient(Status(503))
    assert B._transient(Status(429)) and not B._transient(Status(401)) and not B._transient(ValueError())

    class Job:
        def __init__(self, errors):
            self.errors = list(errors)

        def result(self, timeout=None):
            if self.errors:
                raise self.errors.pop(0)
            return "done"

    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    t = B.BackendTarget("qi:Tuna-9", type("Backend", (), {"name": "Tuna-9"})(), is_hardware=True, result_timeout=60)
    assert t._wait(Job([OSError("reset"), Status(502)]), "7", ["7"]) == "done"
    with pytest.raises(B.TargetError, match="resume with --qi-batches"):
        t._wait(Job([Status(401)]), "7", ["7"])
    with pytest.raises(B.TargetError):
        t._wait(Job([OSError()] * B.RESULT_RETRIES), "7", ["7"])


class _BrokenJob:
    def __init__(self, broken):
        self.broken = broken

    def result(self, timeout=None):
        if self.broken == "interrupt":
            raise KeyboardInterrupt
        if self.broken == "result":
            raise ValueError("job failed on the platform")
        return self

    def get_counts(self, i):
        raise ValueError("no counts")


class _GoesOffline:
    """A Tuna-9 stand-in that accepts `accept` batches and then goes offline, as in the sixth run.

    broken: the accepted batches fail later instead ("result", "counts") or Ctrl+C comes while waiting ("interrupt").
    """

    name, num_qubits = "Tuna-9", 9

    def __init__(self, accept, broken=None, error=None):
        from qiskit_aer import AerSimulator

        self.sim, self.accept, self.calls, self.broken = AerSimulator(), accept, 0, broken
        self.error = error or RuntimeError("Tuna-9 is offline, jobs can't be submitted")

    def run(self, part, **opts):
        self.calls += 1
        if self.calls > self.accept:
            raise self.error
        job = _BrokenJob(self.broken) if self.broken else self.sim.run(part, **opts)
        job.batch_job_id = 994745 + self.calls
        return job


def test_backend_going_offline_between_batches_gives_the_resume_hint(monkeypatch, capsys):
    from qlab import cli
    from qlab.cli import run as cli_run  # make_target and the QI fetchers are looked up in this module

    monkeypatch.setattr(B, "_transpile", lambda circuits, backend, options=None: list(circuits))
    circuits = X.chsh().circuits
    with pytest.raises(B.TargetError, match=r"batch 2 of 2 to Tuna-9: RuntimeError: Tuna-9 is offline.*"
                                            r"submitted so far: 994746 \(resume with --qi-batches\)"):
        B.BackendTarget("qi:Tuna-9", _GoesOffline(1), is_hardware=True, max_circuits=2).run(circuits, 100)
    with pytest.raises(B.TargetError, match="batch 1 of 2") as first:
        B.BackendTarget("qi:Tuna-9", _GoesOffline(0), is_hardware=True, max_circuits=2).run(circuits, 100)
    assert "submitted so far" not in str(first.value) and "may have been created" not in str(first.value)
    with pytest.raises(B.TargetError, match="may have been created on the platform anyway"):
        B.BackendTarget("qi:Tuna-9", _GoesOffline(1, error=OSError("connection reset")), is_hardware=True,
                        max_circuits=2).run(circuits, 100)

    monkeypatch.setattr(cli_run, "make_target", lambda spec, **kw: B.BackendTarget(
        spec, _GoesOffline(1), is_hardware=True, max_circuits=2))
    assert cli.main(["chsh", "-t", "qi:Tuna-9", "-s", "100"]) == 2
    err = capsys.readouterr().err
    assert "Tuna-9 is offline" in err and "submitted so far: 994746 (resume with --qi-batches)" in err


def test_resume_that_fails_again_lists_the_earlier_batches_too(monkeypatch, capsys):
    from qlab import cli
    from qlab.cli import run as cli_run  # make_target and the QI fetchers are looked up in this module

    monkeypatch.setattr(B, "_transpile", lambda circuits, backend, options=None: list(circuits))
    circuits = X.chsh().circuits
    done = {qc.name: B.RunResult({"00": 100}, None) for qc in circuits[:2]}
    monkeypatch.setattr(cli_run, "qi_circuit_files", lambda *a, **k: {})
    monkeypatch.setattr(cli_run, "fetch_qi_batches", lambda *a, **k: B.QIFetch(done, [], [], dict.fromkeys(done, 994700)))
    monkeypatch.setattr(cli_run, "make_target", lambda spec, **kw: B.BackendTarget(
        spec, _GoesOffline(0), is_hardware=True, max_circuits=2))
    resume = ["chsh", "-t", "qi:Tuna-9", "-s", "100", "--qi-batches", "994700"]
    assert cli.main(resume) == 2
    err = capsys.readouterr().err
    assert "submitting new batch 1 of 1" in err and "submitted so far: 994700 (resume with --qi-batches)" in err

    def target(*args, **kw):
        monkeypatch.setattr(cli_run, "make_target", lambda spec, **_: B.BackendTarget(
            spec, _GoesOffline(*args, **kw), is_hardware=True, max_circuits=1))

    for broken in (None, "result", "counts"):
        target(1, broken)
        assert cli.main(resume) == 2
        assert "submitted so far: 994700,994746 (resume with --qi-batches)" in capsys.readouterr().err, broken
    target(1, "interrupt")
    assert cli.main([*resume[:-1], "994700, 994699"]) == 130
    assert "--qi-batches 994700,994699,994746" in capsys.readouterr().out


def test_run_without_per_shot_data_is_still_saved(tmp_path, monkeypatch):
    import json

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2])
    results = [RunResult({"0" * qc.num_clbits: 2}, ["0" * qc.num_clbits] * 2) for qc in exp.circuits]
    results[3] = RunResult({"000": 2}, None)
    results[5] = RunResult({"0": 2}, ["0", "0"])
    path = cli._save(exp, Execution("qi:Tuna-9", "Tuna-9", True, results, ["1"]), None)
    shots = json.loads(path.read_text())["shots"]
    assert "error" in shots[3] and shots[5]["raw"] == ["0", "0"] and "error" not in shots[0]
    with pytest.raises(ValueError, match=exp.circuits[3].name):
        F.load_run(path)


def test_from_run_reports_bad_input_instead_of_a_traceback(tmp_path, monkeypatch, capsys):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2])
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 5_000, seed=1)]
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,3"]) == 2
    assert "this run has k in [1, 2]" in capsys.readouterr().err
    assert cli.main(["fdnc", "--from-run", str(tmp_path / "missing.json")]) == 2
    data = json.loads(path.read_text())
    data["note"] = "invalid for k >= 2"
    path.write_text(json.dumps(data))
    assert cli.main(["fdnc", "--from-run", str(path), "--write-metrics"]) == 2
    assert "carries a note" in capsys.readouterr().err
    assert json.loads(path.read_text())["metrics"] is None


def test_broken_direct_reference_does_not_block_the_mediated_verdict():
    sets = F.plan((1, 2, 4))
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 40_000, seed=13)
    rng = np.random.default_rng(4)
    for i, s in enumerate(sets):
        if s.variant == "direct" and s.rounds == 4:  # the reference loses its signal entirely at k=4
            bits[i][:, s.n_mid:s.n_mid + 2] = rng.random((len(bits[i]), 2)) < 0.5
    res = F.analyze(sets, bits, TRIPLE)
    assert any("direct, all preparations, k=4" in f for f in res.metrics["reference_flags"])
    assert res.metrics["flags"] == [] and "direct" not in res.metrics
    assert any(line.startswith("Not detected") for line in res.lines)
    assert "c_vs_gate_error_upper95" not in res.metrics


def test_resume_records_sources_and_explains_a_full_rejection():
    from qlab.backends import match_qi_jobs

    exp = X.fdnc(TRIPLE, [1, 2])
    a, b = (qc.name for qc in exp.circuits[:2])
    expected = {qc.name: "ok" for qc in exp.circuits}
    got = match_qi_jobs([_rec(a, batch=5), _rec(b, batch=6)], exp.circuits, expected)
    assert got.source == {a: 5, b: 6} and got.rejected_files == 0
    got = match_qi_jobs([_rec(a, content="old"), _rec(b, content="old")], exp.circuits, expected)
    assert got.found == {} and got.rejected_files == 2
    assert any("Qiskit or the backend's Target changed" in n for n in got.notes)


A0 = ((0, 0), (0, 1))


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


def test_fidelity_with_the_closest_phase():
    th = math.radians(98)
    e = {"ZZ": (0.8, 0.003), "XX": (0.8 * math.cos(th), 0.003), "YY": (-0.8 * math.cos(th), 0.003),
         "XY": (0.8 * math.sin(th), 0.003), "YX": (0.8 * math.sin(th), 0.003)}
    f, f_lo, theta = F.bell_fidelity_any_phase(e)
    assert f == pytest.approx(0.85, abs=1e-6) and theta == pytest.approx(98, abs=0.01)
    assert 0.5 < f_lo < f - 0.003
    assert (e["XX"][0] + e["ZZ"][0]) / 2 < 0.5  # the Phi+ bound alone misses this entangled pair
    mixed = {"ZZ": (1.0, 0.003), **{bs: (0.004, 0.003) for bs in ("XX", "YY", "XY", "YX")}}
    f, f_lo, _ = F.bell_fidelity_any_phase(mixed)  # classical correlation plus noise: never shown entangled
    assert f > 0.5 and f_lo <= 0.5


def test_phase_robust_bound_takes_the_larger_component_error():
    # u = <XX> - <YY> is sharp here, v = <XY> + <YX> is not: the margin must use v's error
    e = {"ZZ": (0.0, 0.001), "XX": (0.95, 0.001), "YY": (-0.95, 0.001), "XY": (0.0, 0.003), "YX": (0.0, 0.003)}
    f, f_lo, _ = F.bell_fidelity_any_phase(e)
    assert f == pytest.approx(0.725)
    assert f_lo == pytest.approx((1 - F.Z95 * 0.001) / 4 + (1.9 - F.RAYLEIGH_975 * math.sqrt(2 * 0.003 ** 2)) / 4)


@pytest.mark.parametrize("zz", [1.0, 0.999, 0.9])
def test_phase_robust_bound_keeps_its_level_on_separable_states(zz):
    """(1 + ZZ)/4 + r/4 with r = 0 is at most 1/2; theta fitted to noise must not push it over in > 2.5%."""
    n, reps = 131_072, 4_000
    rng = np.random.default_rng(1)
    truth = {"ZZ": zz, "XX": 0.0, "YY": 0.0, "XY": 0.0, "YX": 0.0}
    hits = 0
    for _ in range(reps):
        e = {}
        for bs, mean in truth.items():
            m = 1 - 2 * rng.binomial(n, (1 - mean) / 2) / n
            e[bs] = (m, math.sqrt(max(1 - m * m, 1e-12) / n))
        hits += F.bell_fidelity_any_phase(e)[1] > 0.5
    assert hits / reps < 0.025 + 3 * math.sqrt(0.025 * 0.975 / reps)


def test_witness_circuits_never_get_the_phase_bell_barrier():
    a, m, b = TRIPLE
    for s in F.plan((1, 2, 4)) + F.plan((1, 2, 4), preps=((0, 0), (0, 1)), phase_bell=True) + MID_BARRIER_PLAN:
        if s.variant == "mediated":
            ops = F.build_ops(s, TRIPLE)
            assert all(ops[i + 1][0] == "mid" for i, op in enumerate(ops) if op == ("cx", m, b))


MID_BARRIER_PLAN = F.plan((1, 2, 4), variants=("mediated", "mediated-barrier"), preps=((0, 0), (0, 1)),
                          phase_bell=True)


def test_phase_robust_bell_and_preparations_on_ideal_simulator():
    exp = X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True)
    ex = make_target("ideal", seed=3).run(exp.circuits, 1_500, memory=True, transpile_options=exp.transpile)
    report = exp.analyze(ex)
    for name in ("mediated", "direct"):
        bell = report.metrics[f"bellp-{name}"]
        # <XY> and <YX> of the mediated pair need the Z_A^m correction too, or the fidelity falls to ~3/4
        assert bell["fidelity"] == pytest.approx(1, abs=1e-3) and bell["entangled"]
        assert bell["phase_deg"] == pytest.approx(0, abs=3)
        for g in report.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1
    assert report.metrics["preparations"] == ["0+", "0-"]
    assert set(report.metrics["mediated"]["per_preparation"]) == {"0+", "0-"}
    assert exp.meta["preps"] == ["0+", "0-"] and "bell" in exp.meta


def test_phase_robust_plan_on_the_noise_model():
    sets = F.plan((1, 2, 4), preps=A0, phase_bell=True)
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), TRIPLE)
    assert res.metrics["bellp-mediated"]["entangled"] and res.metrics["bellp-direct"]["entangled"]
    assert any(line.startswith("Preparations: 0+, 0- only") for line in res.lines)
    assert any(line.startswith("Not detected") for line in res.lines)
    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(sets, F.simulate(sets, TRIPLE, noise, 60_000, seed=5), TRIPLE)
    med = res.metrics["mediated"]
    assert med["lam"] == pytest.approx(0.03, abs=4 * med["lam_se"])
    assert any(line.startswith("EXCESS") for line in res.lines)


def test_analysis_restricted_to_preparations_and_inconsistent_runs():
    sets = F.plan((1, 2))
    bits = list(F.simulate(sets, TRIPLE, TUNA_LIKE, 20_000, seed=2))
    res = F.analyze(sets, bits, TRIPLE, preps=A0)
    assert res.metrics["preparations"] == ["0+", "0-"]
    assert set(res.metrics["mediated"]["per_preparation"]) == {"0+", "0-"}
    full = F.analyze(sets, bits, TRIPLE)
    assert "preparations" not in full.metrics and len(full.metrics["mediated"]["per_preparation"]) == 4
    i = next(i for i, s in enumerate(sets) if s.variant == "mediated" and s.rounds == 2 and s.sa == 1)
    with pytest.raises(ValueError, match="differ from the no-gate"):
        F.analyze(sets[:i] + sets[i + 1:], bits[:i] + bits[i + 1:], TRIPLE)
    only = F.plan((1, 2), preps=A0)
    only_bits = list(F.simulate(only, TRIPLE, TUNA_LIKE, 4_000, seed=3))
    with pytest.raises(ValueError, match="not in this run"):
        F.analyze(only, only_bits, TRIPLE, preps=A0 + ((1, 1),))


def test_from_run_with_preparations_notes_a_choice_made_at_reanalysis(tmp_path, monkeypatch, capsys):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))

    def saved(exp, seed):
        sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
        strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 8_000, seed=seed)]
        ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
        return cli._save(exp, ex, None)

    path = saved(X.fdnc(TRIPLE, [1, 2]), 6)
    assert cli.main(["fdnc", "--from-run", str(path), "--preps", "0+,0-", "--write-metrics"]) == 0
    out = capsys.readouterr().out
    assert "preparations restricted to 0+, 0-" in out and "Preparations: 0+, 0- only" in out
    data = json.loads(path.read_text())
    assert data["analysis"]["preps"] == ["0+", "0-"] and data["metrics"]["preparations"] == ["0+", "0-"]
    assert "restricted" in data["analysis"]["note"]
    assert cli.main(["fdnc", "--from-run", str(path), "--preps", "0+,2-"]) == 2

    own = saved(X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True), 7)
    assert cli.main(["fdnc", "--from-run", str(own)]) == 0
    out = capsys.readouterr().out
    assert "restricted" not in out and "Preparations: 0+, 0- only" in out and "bellp" not in out
    assert cli.main(["fdnc", "--from-run", str(own), "--preps", "1+,1-"]) == 2
    assert cli.main(["fdnc", "--from-run", str(own), "--phase-robust-bell"]) == 2


@pytest.mark.parametrize("name", ["20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", "20261206-120303-fdnc_6-3-1-qi_Tuna-9.json",
                                  "20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", "20261209-195956-fdnc_4-2-5-qi_Tuna-9.json"])
def test_saved_runs_keep_their_circuit_order(name):
    """The resume and provenance checks rebuild a run's circuits from its options: the plan must not move."""
    import json

    meta = json.loads((RUNS / name).read_text())["meta"]
    sets = [F.setting_from_name(n) for n in meta["settings"]]
    rounds = sorted({s.rounds for s in sets if s.variant in F.WITNESSES})
    preps = F.parse_preps(",".join(meta["preps"])) if "preps" in meta else F.SIGNS
    variants = ("mediated", "mediated-barrier") if "witness" in meta else F.VARIANTS  # the fourth run: --mid-barrier
    assert [s.name for s in F.plan(rounds, variants, preps=preps, phase_bell="bell" in meta)] == meta["settings"]


def test_mid_barrier_plan_and_circuits():
    a, m, b = TRIPLE
    sets = MID_BARRIER_PLAN
    kinds = [s.variant for s in sets]
    assert kinds.count("spam") == 2 and kinds.count("mediated") == 6 and kinds.count("mediated-barrier") == 6
    assert kinds.count("bellp-mediated") == 5 and len(sets) == 19 and "direct" not in kinds
    assert all(F.setting_from_name(s.name) == s for s in sets) and len({s.name for s in sets}) == 19
    assert F.Setting("mediated-barrier", 2, 0, 1).name == "fdnc-mediated-barrier-k2-0-"
    s = F.Setting("mediated-barrier", 2, 0, 1)
    assert s.mediated and s.n_mid == 2 and s.n_clbits == 4 and s.barrier_before_mid
    ops = F.build_ops(s, TRIPLE)
    cx = [i for i, op in enumerate(ops) if op == ("cx", m, b)]
    assert len(cx) == 2 and all(ops[i + 1] == ("barrier", a, m, b) and ops[i + 2][0] == "mid" for i in cx)
    same = F.build_ops(F.Setting("mediated", 2, 0, 1), TRIPLE)
    assert [op for op in ops if op[0] != "barrier"] == [op for op in same if op[0] != "barrier"]
    assert F.plan((1, 2, 4)) == F.plan((1, 2, 4), variants=F.VARIANTS)  # default unchanged
    with pytest.raises(ValueError, match="phase_bell"):
        F.plan((1, 2), variants=("mediated", "mediated-barrier"))
    assert F.plan((1, 2), variants=("mediated-barrier",), bell=False)  # no Bell circuits at all is allowed
    with pytest.raises(ValueError, match="phase-robust"):
        X.fdnc(TRIPLE, [1, 2], mid_barrier=True)
    exp = X.fdnc(TRIPLE, [1, 2, 4], preps=A0, phase_bell=True, mid_barrier=True)
    assert exp.meta["settings"] == [s.name for s in sets] and "witness" in exp.meta


def _extra_b_flips(sets, bits, variant, p_round, seed, both=False):
    """Flip X_B (and with both=True also Z_A) in the B=|-> witness cells of one variant, 1-(1-p)^k of the shots."""
    rng = np.random.default_rng(seed)
    out = [arr.copy() for arr in bits]
    for i, s in enumerate(sets):
        if s.variant == variant and s.sb == 1:
            hit = rng.random(len(out[i])) < 1 - (1 - p_round) ** s.rounds
            out[i][hit, s.n_mid + 1] ^= True
            if both:
                out[i][hit, s.n_mid] ^= True
    return out


def test_mid_barrier_run_on_the_noise_model():
    sets = MID_BARRIER_PLAN
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11)
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["verdict_witness"] == "mediated-barrier" and res.metrics["bellp-mediated"]["entangled"]
    assert any(line.startswith("Not detected") and "lam(mediated-barrier) <" in line for line in res.lines)
    assert res.metrics["lam_upper95"] == pytest.approx(
        max(res.metrics["mediated-barrier"]["lam"], 0) + F.Z95_ONE * res.metrics["mediated-barrier"]["lam_se"])
    assert not any("Direct gate" in line or "direct" in line.split()[:1] for line in res.lines)
    row = res.metrics["barrier_check"]["A=|0>"]
    assert row["outcome"] == "not applicable" and abs(row["asymmetry_sigma"]) < 5  # stim noise is symmetric
    assert any("the ratio is not read" in line for line in res.lines)

    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(sets, F.simulate(sets, TRIPLE, noise, 60_000, seed=5), TRIPLE)
    assert any(line.startswith("EXCESS") for line in res.lines)
    assert res.metrics["mediated"]["lam"] == pytest.approx(0.03, abs=4 * res.metrics["mediated"]["lam_se"])


@pytest.mark.parametrize("p_with, outcome, words", [
    (0.004, "removed", "removes most of the B=|-> excess"),
    (0.07, "kept", "removes less than half"),
])
def test_barrier_check_outcomes(p_with, outcome, words):
    sets = MID_BARRIER_PLAN
    base = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11)

    def flips(v):  # X_B already wrong in this share of the B=|-> shots at k=1: an added flip undoes it there
        i = next(i for i, s in enumerate(sets) if s.variant == v and s.rounds == 1 and s.sb == 1)
        return float(np.mean(F._zx(sets[i], base[i], "B")[1] < 0))

    bits = _extra_b_flips(sets, base, "mediated", 0.07, seed=1)
    bits = _extra_b_flips(sets, bits, "mediated-barrier", p_with, seed=2)
    res = F.analyze(sets, bits, TRIPLE)
    row = res.metrics["barrier_check"]["A=|0>"]
    assert row["outcome"] == outcome and row["k"] == 1 and row["asymmetry_sigma"] > 20
    a_nb, a_b = row["asymmetry"]["mediated"][0], row["asymmetry"]["mediated-barrier"][0]
    assert a_nb == pytest.approx(0.07 * (1 - 2 * flips("mediated")), abs=0.006)
    assert a_b == pytest.approx(p_with * (1 - 2 * flips("mediated-barrier")), abs=0.006)
    assert row["ratio"] == pytest.approx(a_b / a_nb) and 0 < row["ratio_se"] < 0.08
    assert any(words in line for line in res.lines)
    assert any(line.startswith("Not detected") for line in res.lines)  # independent flips: no covariance


def test_control_without_the_barrier_blocks_nothing():
    sets = MID_BARRIER_PLAN
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11)
    bits = _extra_b_flips(sets, bits, "mediated", 0.01, seed=3, both=True)  # correlated, only for B=|->
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["control_flags"] and not res.metrics["flags"]
    assert any(line.startswith("Control without the barrier flagged") and "differs between preparations" in line
               for line in res.lines)
    assert any(line.startswith("Not detected") for line in res.lines)
    lam = res.metrics["barrier_check"]["A=|0>"]["lam_asymmetry"]
    assert lam["mediated"][0] > 4 * lam["mediated"][1] and abs(lam["mediated-barrier"][0]) < 4 * lam["mediated-barrier"][1]
    # the same correlated flips in the verdict's witness do block it
    bits = _extra_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), "mediated-barrier", 0.01,
                          seed=3, both=True)
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["flags"] and any(line.startswith("NO VERDICT") for line in res.lines)


def test_mid_barrier_on_the_command_line(tmp_path, monkeypatch, capsys):
    from qlab import cli

    assert cli.main(["fdnc", "--triple", "0,1,3", "--rounds", "1,2", "--preps", "0+,0-", "--mid-barrier",
                     "--stim", "-s", "4000"]) == 2
    assert "needs --phase-robust-bell" in capsys.readouterr().err
    assert cli.main(["fdnc", "--triple", "0,1,3", "--rounds", "1,2", "--preps", "0+,0-", "--mid-barrier",
                     "--phase-robust-bell", "--stim", "-s", "20000", "--seed", "4"]) == 0
    out = capsys.readouterr().out
    assert "[15 circuits x 20000 shots, simulator]" in out and "mediated-barrier CNOT A->B through M" in out
    assert "Barrier check, A=|0>, k=1" in out
    saved = RUNS / "20261206-135438-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--mid-barrier"]) == 2
    assert "needs --phase-robust-bell" in capsys.readouterr().err
    assert cli.main(["fdnc", "--from-run", str(saved), "--mid-barrier", "--phase-robust-bell"]) == 2
    assert "choose the circuits of a new run" in capsys.readouterr().err


N_DET = 60_000


def _set_b_flips(sets, bits, counts):
    """counts[(variant, sb)] = number of X_B flips, spread evenly over the shots, in that k=1 (or no-gate) cell."""
    out = [arr.copy() for arr in bits]
    for i, s in enumerate(sets):
        key = (s.variant, s.sb)
        if key in counts and (s.variant == "spam" or s.rounds == 1):
            col = 2 if s.variant == "spam" else s.n_mid + 1
            out[i][:, col] = bool(s.sb)
            idx = np.linspace(0, len(out[i]), counts[key], endpoint=False).astype(int)
            out[i][idx, col] = not s.sb
    return out


DET_COUNTS = {("spam", 0): 900, ("spam", 1): 1350, ("mediated", 0): 1000, ("mediated", 1): 5700,
              ("mediated-barrier", 0): 1100, ("mediated-barrier", 1): 1600}


def _det_check(counts):
    sets = MID_BARRIER_PLAN
    bits = _set_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, N_DET, seed=11), counts)
    return F.analyze(sets, bits, TRIPLE)


def test_barrier_check_matches_the_closed_form():
    res = _det_check(DET_COUNTS)
    row = res.metrics["barrier_check"]["A=|0>"]
    p = {key: c / N_DET for key, c in DET_COUNTS.items()}
    var = {key: q * (1 - q) / N_DET for key, q in p.items()}  # evenly spread flips: no spread between windows
    a_nb = (p["mediated", 1] - p["spam", 1]) - (p["mediated", 0] - p["spam", 0])
    a_b = (p["mediated-barrier", 1] - p["spam", 1]) - (p["mediated-barrier", 0] - p["spam", 0])
    v0 = var["spam", 0] + var["spam", 1]
    v_nb = var["mediated", 0] + var["mediated", 1] + v0
    v_b = var["mediated-barrier", 0] + var["mediated-barrier", 1] + v0
    r = a_b / a_nb
    r_se = math.sqrt(v_b - 2 * r * v0 + r * r * v_nb) / a_nb  # the shared no-gate terms: Cov = v0
    assert row["asymmetry"]["mediated"] == pytest.approx((a_nb, math.sqrt(v_nb)), rel=1e-9)
    assert row["asymmetry"]["mediated-barrier"] == pytest.approx((a_b, math.sqrt(v_b)), rel=1e-9)
    assert row["ratio"] == pytest.approx(r, rel=1e-9) and row["ratio_se"] == pytest.approx(r_se, rel=1e-9)
    assert row["asymmetry_sigma"] == pytest.approx(a_nb / math.sqrt(v_nb), rel=1e-9)
    assert row["ratio_upper95"] >= r + F.Z95 * r_se and row["outcome"] == "removed"
    e = row["extra_flips"]["mediated -"]
    assert e == pytest.approx((p["mediated", 1] - p["spam", 1], math.sqrt(var["mediated", 1] + var["spam", 1])))
    assert any(line.startswith("  -> removed: ") for line in res.lines)


def test_barrier_check_subtracts_the_no_gate_circuit():
    """The same extra flips in every B=|-> cell, the no-gate one included, leave the asymmetries unchanged."""
    shifted = {key: c + (600 if key[1] == 1 else 0) for key, c in DET_COUNTS.items()}
    base, more = (_det_check(c).metrics["barrier_check"]["A=|0>"] for c in (DET_COUNTS, shifted))
    for v in ("mediated", "mediated-barrier"):
        assert more["asymmetry"][v][0] == pytest.approx(base["asymmetry"][v][0], abs=1e-12)


def test_barrier_not_applicable_prints_sigma_cut_toward_zero():
    res = _det_check({**DET_COUNTS, ("mediated", 1): 1801})  # 4.996 sigma: plain rounding prints "+5.0 sigma < 5"
    assert "(+4.9 sigma < 5)" in "\n".join(res.lines)


def test_barrier_check_inconclusive_and_the_5_sigma_gate():
    half = {**DET_COUNTS, ("mediated-barrier", 1): 1350 + 200 + 2125}  # a(with) = a(without) / 2 exactly
    res = _det_check(half)
    row = res.metrics["barrier_check"]["A=|0>"]
    assert row["ratio"] == pytest.approx(0.5) and row["outcome"] == "inconclusive"
    assert any(line.startswith("  -> inconclusive: ") for line in res.lines)
    weak, clear = ({**DET_COUNTS, ("mediated", 1): c} for c in (1726, 1870))  # about 4 and 6 sigma
    row = _det_check(weak).metrics["barrier_check"]["A=|0>"]
    assert 3.5 < row["asymmetry_sigma"] < 5 and row["outcome"] == "not applicable" and "ratio" not in row
    row = _det_check(clear).metrics["barrier_check"]["A=|0>"]
    assert 5 < row["asymmetry_sigma"] < 6.5 and row["outcome"] != "not applicable" and "ratio" in row


def test_barrier_check_survives_a_control_without_a_fit():
    sets = MID_BARRIER_PLAN
    bits = _extra_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), "mediated", 0.07, seed=1)
    rng = np.random.default_rng(4)
    for i, s in enumerate(sets):  # the control's B=|-> loses its signal at k >= 2: no per-preparation fit
        if s.variant == "mediated" and s.sb == 1 and s.rounds >= 2:
            bits[i][:, s.n_mid + 1] = rng.random(len(bits[i])) < 0.5
    res = F.analyze(sets, bits, TRIPLE)
    assert "mediated" not in res.metrics and any("no usable fit" in f for f in res.metrics["control_flags"])
    row = res.metrics["barrier_check"]["A=|0>"]
    assert row["outcome"] == "removed" and set(row["lam_asymmetry"]) == {"mediated-barrier"}
    assert any("not available, a witness has no per-preparation fit" in line for line in res.lines)
    assert any(line.startswith("Not detected") for line in res.lines)


def test_barrier_check_on_noiseless_and_one_sign_runs():
    sets = MID_BARRIER_PLAN
    res = F.analyze(sets, F.simulate(sets, TRIPLE, F.Noise(), 2_000, seed=1), TRIPLE)  # was a ZeroDivisionError
    assert res.metrics["barrier_check"]["A=|0>"]["outcome"] == "not applicable"
    full = F.plan((1, 2), variants=("mediated", "mediated-barrier"), phase_bell=True)
    bits = F.simulate(full, TRIPLE, TUNA_LIKE, 8_000, seed=2)
    assert set(F.analyze(full, bits, TRIPLE).metrics["barrier_check"]) == {"A=|0>", "A=|1>"}
    res = F.analyze(full, bits, TRIPLE, preps=((0, 0), (1, 0)))
    assert res.metrics["barrier_check"]["outcome"] == "not applicable"
    assert "Barrier check -> not applicable: no A preparation with both B=|+> and B=|->" in res.lines


def test_barrier_check_variance_follows_drift_inside_a_circuit():
    """Flips bunched into the first half of one cell: its variance is the spread of the window means, not binomial."""
    sets = MID_BARRIER_PLAN
    bits = _set_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, N_DET, seed=11), DET_COUNTS)
    i = next(i for i, s in enumerate(sets) if s.variant == "mediated" and s.rounds == 1 and s.sb == 1)
    col = sets[i].n_mid + 1
    bits[i][:, col] = True  # B=|->: bit 1 is the correct outcome
    bits[i][np.linspace(0, N_DET // 2, DET_COUNTS["mediated", 1], endpoint=False).astype(int), col] = False
    row = F.analyze(sets, bits, TRIPLE).metrics["barrier_check"]["A=|0>"]
    flipped = ~bits[i][:, col]
    means = [w.mean() for w in np.array_split(flipped.astype(float), N_DET // 4096)]
    windowed = np.var(means, ddof=1) / len(means)  # batch means, computed independently of the code
    p = {key: c / N_DET for key, c in DET_COUNTS.items()}
    binom = {key: q * (1 - q) / N_DET for key, q in p.items()}
    assert windowed > 5 * binom["mediated", 1]
    v_nb = windowed + binom["mediated", 0] + binom["spam", 0] + binom["spam", 1]
    assert row["asymmetry"]["mediated"][1] == pytest.approx(math.sqrt(v_nb), rel=2e-3)
    e = row["extra_flips"]["mediated -"][1]
    assert e == pytest.approx(math.sqrt(windowed + binom["spam", 1]), rel=2e-3)


MID_ONLY_PLAN = F.plan((1, 2, 4), variants=("mediated-barrier", "mid-only"), preps=A0, phase_bell=True)


def _drop_gates(ops):
    """The witness without its CX and the simulation-only joint term, consecutive barriers merged into one."""
    out = []
    for op in ops:
        if op[0] in ("cx", "joint") or (op[0] == "barrier" and out and out[-1] == op):
            continue
        out.append(op)
    return out


def test_mid_only_plan_and_circuits():
    a, m, b = TRIPLE
    sets = F.plan((1, 2, 4, 8), variants=("mediated-barrier", "mid-only"), preps=A0, phase_bell=True)
    kinds = [s.variant for s in sets]
    assert kinds.count("spam") == 2 and kinds.count("mediated-barrier") == 8 and kinds.count("mid-only") == 8
    assert kinds.count("bellp-mediated") == 5 and len(sets) == 23 and not any("direct" in k for k in kinds)
    assert all(F.setting_from_name(s.name) == s for s in sets) and len({s.name for s in sets}) == 23
    s = F.Setting("mid-only", 2, 0, 1)
    assert s.name == "fdnc-mid-only-k2-0-" and F.setting_from_name("fdnc-mid-only-k8-0+") == F.Setting("mid-only", 8)
    assert not s.mediated and s.mid_measured and s.n_mid == 2 and s.n_clbits == 4
    for k, sa, sb in itertools.product((1, 2, 4, 8), (0, 1), (0, 1)):
        ops = F.build_ops(F.Setting("mid-only", k, sa, sb), TRIPLE)
        assert not any(op[0] == "cx" for op in ops) and [op for op in ops if op[0] == "mid"] == [
            ("mid", m, i) for i in range(k)]
        # the same circuit as the barrier witness, minus its gates: same preparation, barriers and measurements
        assert ops == _drop_gates(F.build_ops(F.Setting("mediated-barrier", k, sa, sb), TRIPLE))
        assert ops[-2:] == [("mz", a, k), ("mx", b, k + 1)]
    for variants in (("mid-only",), ("direct", "mid-only"), ("mediated", "mid-only")):
        with pytest.raises(ValueError, match="next to it"):
            F.plan((1, 2), variants=variants, preps=A0, phase_bell=True)
    with pytest.raises(ValueError, match=r"A=\|0>"):
        F.plan((1, 2), variants=("mediated-barrier", "mid-only"), phase_bell=True)  # all four preparations
    with pytest.raises(ValueError, match=r"A=\|0>"):
        X.fdnc(TRIPLE, [1, 2], phase_bell=True, mid_only=True)
    with pytest.raises(ValueError, match="needs --phase-robust-bell"):
        X.fdnc(TRIPLE, [1, 2], preps=A0, mid_only=True)
    with pytest.raises(ValueError, match="pick one"):
        X.fdnc(TRIPLE, [1, 2], phase_bell=True, mid_barrier=True, mid_only=True)
    exp = X.fdnc(TRIPLE, [1, 2, 4, 8], preps=A0, phase_bell=True, mid_only=True)
    assert exp.meta["settings"] == [s.name for s in sets] and "mid-only" in exp.meta["witness"]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_no_single_fault_flips_both_outcomes_without_gates(k):
    a, m, b = TRIPLE
    for sa, sb in itertools.product((0, 1), repeat=2):
        assert F.both_flip_mechanisms(F.Setting("mid-only", k, sa, sb), TRIPLE, crosstalk=[(a, m), (m, b)]) == []
    assert F.both_flip_mechanisms(F.Setting("mid-only", k), TRIPLE, crosstalk=[(a, b)])


def test_mid_only_on_ideal_simulator():
    exp = X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True, mid_only=True)
    ex = make_target("ideal", seed=3).run(exp.circuits, 1_500, memory=True, transpile_options=exp.transpile)
    report = exp.analyze(ex)
    assert report.metrics["bellp-mediated"]["entangled"] and "bellp-direct" not in report.metrics
    for name in ("mediated-barrier", "mid-only"):
        for g in report.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1
    assert report.metrics["mid_only_check"]["outcome"] == "not detected"
    assert report.metrics["gate_check"]["outcome"] == "not resolved"


def _joint_flips(sets, bits, variant, p_round, seed):
    """Flip Z_A and X_B together in every witness cell of one variant, 1-(1-p)^k of the shots: a correlated event."""
    rng = np.random.default_rng(seed)
    out = [arr.copy() for arr in bits]
    for i, s in enumerate(sets):
        if s.variant == variant:
            hit = rng.random(len(out[i])) < 1 - (1 - p_round) ** s.rounds
            out[i][hit, s.n_mid] ^= True
            out[i][hit, s.n_mid + 1] ^= True
    return out


def test_mid_only_run_on_the_noise_model():
    sets = MID_ONLY_PLAN
    base = F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11)
    res = F.analyze(sets, base, TRIPLE)
    assert res.metrics["verdict_witness"] == "mediated-barrier" and res.metrics["bellp-mediated"]["entangled"]
    assert any(line.startswith("Not detected") and "lam(mediated-barrier) <" in line for line in res.lines)
    assert "barrier_check" not in res.metrics and not any("direct" in line.split()[:1] for line in res.lines)
    mo = res.metrics["mid_only_check"]
    assert mo["outcome"] == "not detected" and not mo["flags"]
    assert mo["lam_upper95"] == pytest.approx(max(res.metrics["mid-only"]["lam"], 0)
                                              + F.Z95_ONE * res.metrics["mid-only"]["lam_se"])
    assert any(line.startswith("Measurement only (M measured every round, no CX): not detected") for line in res.lines)
    gate = res.metrics["gate_check"]
    med, mid = res.metrics["mediated-barrier"], res.metrics["mid-only"]
    assert gate["outcome"] == "not resolved" and gate["diff"] == pytest.approx(med["lam"] - mid["lam"])
    assert gate["diff_se"] == pytest.approx(math.hypot(med["lam_se"], mid["lam_se"]))
    assert gate["lower95"] <= 0 <= gate["upper95"]

    # a correlated event in the witness only: the verdict sees it, measurement alone does not, the gate adds it
    res = F.analyze(sets, _joint_flips(sets, base, "mediated-barrier", 0.003, seed=4), TRIPLE)
    assert any(line.startswith("EXCESS") for line in res.lines)
    assert res.metrics["mid_only_check"]["outcome"] == "not detected"
    assert res.metrics["gate_check"]["outcome"] == "gate adds" and res.metrics["gate_check"]["lower95"] > 0
    assert ("  -> gate adds: with the gates A and B correlate more than with M's measurement alone (95%); the gates or "
            "the time they take") in res.lines

    # the same event in both: it needs no gate
    both = _joint_flips(sets, _joint_flips(sets, base, "mediated-barrier", 0.003, seed=4), "mid-only", 0.003, seed=5)
    res = F.analyze(sets, both, TRIPLE)
    assert res.metrics["mid_only_check"]["outcome"] == "excess" and res.metrics["mid_only_check"]["lam_sigma"] >= 5
    assert any(line.startswith("Measurement only (M measured every round, no CX): EXCESS") for line in res.lines)
    assert res.metrics["gate_check"]["outcome"] == "not resolved"

    # only without the gates: unexpected, and said so
    res = F.analyze(sets, _joint_flips(sets, base, "mid-only", 0.003, seed=5), TRIPLE)
    assert res.metrics["gate_check"]["outcome"] == "measurement alone more"
    assert any(line.startswith("Not detected") for line in res.lines)


def test_flagged_mid_only_blocks_its_reading_and_the_gate_check_not_the_verdict():
    sets = MID_ONLY_PLAN
    bits = _extra_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), "mid-only", 0.01, seed=3,
                          both=True)  # correlated, only for B=|->
    res = F.analyze(sets, bits, TRIPLE)
    assert not res.metrics["flags"] and any(line.startswith("Not detected") for line in res.lines)
    mo = res.metrics["mid_only_check"]
    assert mo["outcome"] == "no reading" and any("differs between preparations" in f for f in mo["flags"])
    assert any(line.startswith("Measurement only (M measured every round, no CX), NO READING: mid-only: lam differs")
               for line in res.lines)
    assert res.metrics["gate_check"] == {"outcome": "not applicable", "why": "mid-only is flagged"}
    assert "Gate check -> not applicable: mid-only is flagged" in res.lines

    # a flagged verdict blocks the gate check too, the measurement-only line still reads
    bits = _extra_b_flips(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), "mediated-barrier", 0.01,
                          seed=3, both=True)
    res = F.analyze(sets, bits, TRIPLE)
    assert res.metrics["flags"] and any(line.startswith("NO VERDICT") for line in res.lines)
    assert res.metrics["mid_only_check"]["outcome"] == "not detected"
    assert res.metrics["gate_check"] == {"outcome": "not applicable", "why": "the verdict is flagged"}

    # no usable mid-only fit at all
    bits = [arr.copy() for arr in F.simulate(sets, TRIPLE, TUNA_LIKE, 8_000, seed=2)]
    rng = np.random.default_rng(0)
    for i, s in enumerate(sets):
        if s.variant == "mid-only":
            bits[i][:, s.n_mid + 1] = rng.random(len(bits[i])) < 0.5
    res = F.analyze(sets, bits, TRIPLE)
    assert "mid-only" not in res.metrics and res.metrics["mid_only_check"]["outcome"] == "not applicable"
    assert any(line.startswith("Measurement only (M measured every round, no CX) -> not applicable: no usable fit")
               for line in res.lines)
    assert res.metrics["gate_check"] == {"outcome": "not applicable", "why": "no fit of mid-only"}

    # no-gate circuits that do not match their preparations (e.g. swapped bits) block the reading too
    bits = [arr.copy() for arr in F.simulate(sets, TRIPLE, TUNA_LIKE, 8_000, seed=2)]
    for i, s in enumerate(sets):
        if s.variant == "spam":
            bits[i][:, 2] ^= True
    res = F.analyze(sets, bits, TRIPLE)
    mo = res.metrics["mid_only_check"]
    assert mo["outcome"] == "no reading" and any(f.startswith("no-gate outcomes barely match") for f in mo["flags"])
    assert any(line.startswith("NO VERDICT: no-gate outcomes") for line in res.lines)


def test_mid_only_on_the_command_line(capsys):
    from qlab import cli

    base = ["fdnc", "--triple", "0,1,3", "--rounds", "1,2", "--preps", "0+,0-", "--mid-only", "--stim"]
    assert cli.main(base + ["-s", "4000"]) == 2
    assert "--mid-only needs --phase-robust-bell" in capsys.readouterr().err
    assert cli.main(base + ["--mid-barrier", "--phase-robust-bell", "-s", "4000"]) == 2
    assert "pick one" in capsys.readouterr().err
    assert cli.main(base + ["--phase-robust-bell", "-s", "20000", "--seed", "4"]) == 0
    out = capsys.readouterr().out
    assert "[15 circuits x 20000 shots, simulator]" in out and "mid-only M measured, no CX" in out
    assert "Measurement only (M measured every round, no CX)" in out and "Gate check: lam(mediated-barrier)" in out
    saved = RUNS / "20261209-195956-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--mid-only"]) == 2
    assert "needs --phase-robust-bell" in capsys.readouterr().err
    assert cli.main(["fdnc", "--from-run", str(saved), "--mid-only", "--phase-robust-bell"]) == 2
    assert "needs A=|0> preparations" in capsys.readouterr().err
    assert cli.main(["fdnc", "--from-run", str(saved), "--mid-only", "--phase-robust-bell", "--preps", "0+,0-"]) == 2
    assert "choose the circuits of a new run" in capsys.readouterr().err


def _mid_only_lines(lam, se, med=(0.0, 1.0), flags=()):
    """_mid_only_check on bare numbers (binary-exact, so sigma lands exactly on a threshold)."""
    from types import SimpleNamespace as NS

    variants = {"mid-only": NS(lam=lam, lam_se=se), "mediated-barrier": NS(lam=med[0], lam_se=med[1])}
    lines, metrics = [], {}
    F._mid_only_check(variants, "mediated-barrier", list(flags), [], lines, metrics)
    return lines, metrics


@pytest.mark.parametrize("lam, outcome", [
    (0.7499, "not detected"), (0.75, "hint"), (1.2499, "hint"), (1.25, "excess"),  # se 0.25: 3 and 5 sigma
    (-0.75, "not detected"), (-0.7501, "no reading"),  # below zero by more than 3 sigma is a flag
])
def test_mid_only_reading_thresholds(lam, outcome):
    lines, metrics = _mid_only_lines(lam, 0.25)
    assert metrics["mid_only_check"]["outcome"] == outcome
    if outcome == "no reading":
        assert metrics["mid_only_check"]["flags"] == ["mid-only: lam is -3.0 sigma below zero, which independent "
                                                      "faults cannot do"]
        assert metrics["gate_check"] == {"outcome": "not applicable", "why": "mid-only is flagged"}
    if outcome == "hint":
        assert lines[0].endswith(f"HINT ({F._sigma(lam / 0.25)} sigma), not a result")


def test_gate_check_interval_is_two_sided_95():
    # d = 0.9, se = hypot(0.3, 0.4) = 0.5: outside a one-sided 95% interval (1.645 se = 0.82) but inside 1.96 se
    lines, metrics = _mid_only_lines(0.0, 0.4, med=(0.9, 0.3))
    gate = metrics["gate_check"]
    assert gate["outcome"] == "not resolved" and gate["lower95"] == -0.07999 and gate["upper95"] == 1.87999
    assert "Gate check: lam(mediated-barrier) - lam(mid-only) = +0.90000, 95% [-0.07999, 1.87999]" in lines
    assert _mid_only_lines(0.0, 0.4, med=(1.0, 0.3))[1]["gate_check"]["outcome"] == "gate adds"
    assert _mid_only_lines(1.0, 0.4, med=(0.0, 0.3))[1]["gate_check"]["outcome"] == "measurement alone more"
    assert _mid_only_lines(0.0, 0.4, med=(1.0, 0.3), flags=["x"])[1]["gate_check"]["why"] == "the verdict is flagged"


def test_gate_check_decides_on_five_decimals():
    """A lower bound of +0.000086 must read as gate adds: four decimals would print 0.0000 and lose it."""
    se = 0.0001 / F.Z95  # d - 1.96 se = d - 0.0001
    lines, metrics = _mid_only_lines(0.0, se / math.sqrt(2), med=(0.000186, se / math.sqrt(2)))
    gate = metrics["gate_check"]
    assert gate["outcome"] == "gate adds" and gate["lower95"] == 0.00008
    lines, metrics = _mid_only_lines(0.0, se / math.sqrt(2), med=(0.000105, se / math.sqrt(2)))
    assert metrics["gate_check"]["outcome"] == "not resolved" and metrics["gate_check"]["lower95"] == 0.0


# ---------------------------------------------------------------- sign theorem and growth shape

@pytest.mark.parametrize("variant,preps", [("mediated", F.SIGNS), ("mediated-barrier", F.SIGNS),
                                           ("mid-only", ((0, 0), (0, 1)))])
def test_no_one_sided_fault_reaches_the_other_outcome(variant, preps):
    for k in (1, 2):
        for sa, sb in preps:
            assert F.one_sided_faults(F.Setting(variant, k, sa, sb), (4, 2, 5)) == []


@pytest.mark.parametrize("block,who,obs", [
    ([("h", 5), ("cx", 4, 5), ("h", 5)], 4, 1),  # CZ(A,B): X_B becomes Z_A X_B, a fault on A flips x_B
    ([("h", 5), ("cx", 5, 4), ("h", 5)], 5, 0),  # Z_A becomes X_B Z_A, a fault on B flips z_A
    ([("h", 5), ("cx", 2, 5), ("h", 5)], 2, 1),  # CZ(M,B) with M in |0>: X_B becomes Z_M X_B
])
def test_one_sided_faults_catch_a_coupling(block, who, obs):
    import ast

    a, m, b = T = (4, 2, 5)
    s = F.Setting("mediated-barrier", 1, 0, 0)
    ops = F.build_ops(s, T)
    i = ops.index(("barrier", a, m, b))
    bad = F.one_sided_faults(s, T, ops=[*ops[: i + 1], *block, *ops[i + 1:]])
    assert bad and all(f" on {who} before" in v and obs in ast.literal_eval(v.split("flips ")[1]) for v in bad), bad
    if who == m:  # the prep's H on B and the inserted one are merged by stim; the point between them is tried too
        assert "X on 2 before H 5 flips [1]" in bad


def test_one_sided_faults_need_target_b():
    with pytest.raises(ValueError, match="target is B"):
        F.one_sided_faults(F.Setting("direct", 1), (4, 2, 5))


@pytest.mark.parametrize("p10,p01,p11", [(0.1, 0, 0), (0, 0.1, 0), (0.05, 0.05, 0), (0.02, 0.03, 0.006),
                                         (0, 0, 0.01), (0.1, 0.2, 0.02), (0.3, 0.1, 0.0)])
def test_location_term_is_the_exact_log_ratio_with_the_sign_of_the_covariance(p10, p01, p11):
    p00 = 1 - p10 - p01 - p11
    zx, z, x = p00 + p11 - p10 - p01, p00 + p01 - p10 - p11, p00 + p10 - p01 - p11
    term = F.location_term(p10, p01, p11)
    assert term == pytest.approx(math.log(zx / (z * x)), abs=1e-15)
    c = p11 - (p10 + p11) * (p01 + p11)
    assert np.sign(term) == np.sign(c) or abs(term) < 1e-15 and c == 0


def test_location_term_rejects_impossible_inputs():
    for args in ((-0.01, 0, 0), (0.3, 0.2, 0), (0, 0, 0.5)):
        with pytest.raises(ValueError):
            F.location_term(*args)


def _sign_model(s, seed, extra=None):
    """Random Pauli channels on A, M, B, A-M and M-B (never on A and B together), random readout and preparation;
    `extra(circuit)` after every CX(M,B), i.e. once per round."""
    import stim

    a, m, b = T = (4, 2, 5)
    r = np.random.default_rng(seed)
    c = stim.Circuit()
    c.append("X_ERROR", list(T), 0.01)
    for inst in F.to_stim(F.build_ops(s, T), F.Noise(), T):
        for group in inst.target_groups():
            q = [t.value for t in group]
            if inst.name == "M":
                c.append("M", group, float(r.uniform(0, 0.03)))
            else:
                c.append(stim.CircuitInstruction(inst.name, group, inst.gate_args_copy()))
            if inst.name == "CX":
                c.append("PAULI_CHANNEL_2", q, list(r.dirichlet(np.ones(16))[1:] * r.uniform(0, 0.06)))
                if extra and q == [m, b]:
                    extra(c)
            if inst.name in ("H", "X", "CX", "M"):
                for t in T:
                    c.append("PAULI_CHANNEL_1", [t], list(r.dirichlet(np.ones(4))[1:] * r.uniform(0, 0.02)))
    return c


def _sign_ys(extra=None, shots=1 << 18, ks=(1, 2, 4)):
    out = {}
    for k in ks:
        parts = []
        for j, (sa, sb) in enumerate(F.SIGNS):
            s = F.Setting("mediated-barrier", k, sa, sb)
            c = _sign_model(s, 100 * k + j, extra)
            parts.append(F._zx(s, c.compile_sampler(seed=100 * k + j).sample(shots // 4), "B"))
        g = F._stats(parts, 4096)
        out[k] = (-math.log1p(-g.lam), g.lam_se / (1 - g.lam))
    return out


def test_sign_theorem_on_random_local_pauli_noise():
    for k, (y, se) in _sign_ys().items():
        assert abs(y) < 4 * se, (k, y, se)  # exactly 0 in expectation, however strong


@pytest.mark.parametrize("kind", ["exclusive", "joint"])
def test_a_location_on_a_and_b_adds_its_term_every_round(kind):
    import stim

    a, b = 4, 5
    if kind == "joint":
        def extra(c):
            c.append("CORRELATED_ERROR", [stim.target_x(a), stim.target_z(b)], 0.004)
        term = F.location_term(0, 0, 0.004)
    else:
        def extra(c):
            c.append("CORRELATED_ERROR", [stim.target_x(a)], 0.05)
            c.append("ELSE_CORRELATED_ERROR", [stim.target_z(b)], 0.05)
        term = F.location_term(0.05, 0.95 * 0.05, 0)
    assert (term > 0) == (kind == "joint")
    for k, (y, se) in _sign_ys(extra).items():
        assert abs(y - k * term) < 4 * se, (k, y, k * term, se)


def _mixed_run(noise_a, noise_b, shots, ks=(1, 2, 4, 8), seed=0):
    """Every circuit gets half its shots from noise_a and half from noise_b, shuffled together."""
    sets = [F.Setting("spam", 0, sa, sb) for sa, sb in F.SIGNS]
    sets += [F.Setting("mediated-barrier", k, sa, sb) for k in ks for sa, sb in F.SIGNS]
    one = F.simulate(sets, TRIPLE, noise_a, shots // 2, seed=seed)
    two = F.simulate(sets, TRIPLE, noise_b, shots // 2, seed=seed + 1000)
    r = np.random.default_rng(seed)
    return sets, [np.concatenate([x, y])[r.permutation(shots)] for x, y in zip(one, two, strict=True)]


def test_growth_shape_tells_a_joint_term_from_rates_that_drift_together():
    sets, bits = _mixed_run(F.Noise(), F.Noise(p2=0.06), 1 << 16)  # no joint term: half quiet, half noisy
    drift = F.growth_shape(sets, bits, "mediated-barrier").metrics
    assert drift["k"] == [0, 1, 2, 4, 8]
    for k, y, se in zip(drift["k"], drift["y"], drift["se"], strict=True):
        z = (1 - 16 * 0.06 / 15) ** k  # <z> = <x> on the noisy half
        assert abs(y - math.log((1 + z * z) / 2 / ((1 + z) / 2) ** 2)) < 4 * se + 1e-4, (k, y, se)
    assert drift["fits"]["c + lam*k"]["p"] < 1e-3
    assert drift["fits"]["c + beta*k^2"]["chi2"] < drift["fits"]["c + lam*k"]["chi2"] / 10
    full = drift["fits"]["c + lam*k + beta*k^2"]
    assert full["params"]["beta"] > 5 * full["se"]["beta"]
    assert abs(drift["slope_next_shot"]) < 4 * drift["slope_next_shot_se"]  # shuffled: nothing outlasts a shot

    sets, bits = _mixed_run(F.Noise(p2=0.02, joint=0.01), F.Noise(p2=0.02, joint=0.01), 1 << 16, seed=5)
    joint = F.growth_shape(sets, bits, "mediated-barrier").metrics
    assert joint["fits"]["c + lam*k"]["p"] > 1e-3
    full = joint["fits"]["c + lam*k + beta*k^2"]
    assert abs(full["params"]["beta"]) < 4 * full["se"]["beta"] and full["params"]["lam"] > 0


def test_growth_shape_needs_k0_and_a_b_target():
    sets, bits = _mixed_run(F.Noise(), F.Noise(), 4096, ks=(1, 2))
    with pytest.raises(ValueError, match="target is B"):
        F.growth_shape(sets, bits, "direct")
    with pytest.raises(ValueError, match="spam circuits"):
        F.growth_shape(sets[4:], bits[4:], "mediated-barrier")


def test_shape_on_the_command_line(capsys):
    from qlab import cli

    saved = RUNS / "20261210-142859-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--shape"]) == 0
    out = capsys.readouterr().out
    assert "Growth with k (mediated-barrier; exploratory" in out and "Growth with k (mid-only;" in out
    assert "k=8: <z x> = 0.007, the signal decayed; left out" in out
    for line in ("  k=0: y = +0.00003 +- 0.00008\n  k=1: y = +0.00093 +- 0.00022",
                 "lam = +0.00076 +- 0.00007; chi2 1.82 / 3, p 0.612",
                 "beta = +0.00012 +- 0.00001; chi2 19.68 / 3, p 0.000",
                 "beta = +0.00002 +- 0.00003; chi2 1.28 / 2, p 0.527",
                 "next shot's x)/<zx> = -0.00002 +- 0.00010, of y = +0.00076 +- 0.00011"):
        assert line in out, line
    settings, bits, _, _ = F.load_run(saved)
    mid = F.growth_shape(settings, bits, "mid-only").metrics
    spam = [F._zx(s, x, "B") for s, x in zip(settings, bits, strict=True) if s.variant == "spam" and s.sa == 0]
    g = F._stats(spam, 4096)
    assert mid["y"][0] == pytest.approx(-math.log1p(-g.lam))  # k=0 from A=|0> only, as mid-only's preparations
    assert cli.main(["fdnc", "--stim", "--shape", "-s", "1000"]) == 2
    assert "use it with --from-run" in capsys.readouterr().err


def test_growth_shape_takes_k0_from_the_variants_own_preparations():
    sets = [F.Setting("spam", 0, sa, sb) for sa, sb in F.SIGNS]
    sets += [F.Setting("mid-only", k, 0, sb) for k in (1, 2) for sb in (0, 1)]
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 8192, seed=3)
    y0 = F.growth_shape(sets, bits, "mid-only").metrics["y"][0]
    g = F._stats([F._zx(s, x, "B") for s, x in zip(sets, bits, strict=True) if s.variant == "spam" and s.sa == 0], 4096)
    assert y0 == pytest.approx(-math.log1p(-g.lam))
    assert F.growth_shape(sets, bits, "mid-only", preps=[(0, 1)]).metrics["y"][0] == pytest.approx(
        -math.log1p(-F._stats([F._zx(sets[1], bits[1], "B")], 4096).lam))


def _blocked_run(block, shots=1 << 16, ks=(1, 2, 4, 8), p=0.06, seed=7):
    """Every circuit alternates blocks of `block` shots from a noiseless chip and from DEPOLARIZE2(p): drift that
    outlasts a shot."""
    sets = [F.Setting("spam", 0, sa, sb) for sa, sb in F.SIGNS]
    sets += [F.Setting("mediated-barrier", k, sa, sb) for k in ks for sa, sb in F.SIGNS]
    one = F.simulate(sets, TRIPLE, F.Noise(), shots // 2, seed=seed)
    two = F.simulate(sets, TRIPLE, F.Noise(p2=p), shots // 2, seed=seed + 1000)
    out = []
    for x, y in zip(one, two, strict=True):
        n = x.shape[1]
        out.append(np.stack([x.reshape(-1, block, n), y.reshape(-1, block, n)], axis=1).reshape(-1, n))
    return sets, out


def test_next_shot_covariance_sees_drift_that_outlasts_a_shot():
    sets, bits = _blocked_run(512)
    wide = F.growth_shape(sets, bits, "mediated-barrier", window=4096).metrics
    assert wide["slope_y"] > 5 * wide["slope_y_se"]
    both = math.hypot(wide["slope_y_se"], wide["slope_next_shot_se"])
    assert abs(wide["slope_next_shot"] - wide["slope_y"]) < 4 * both
    narrow = F.growth_shape(sets, bits, "mediated-barrier", window=256).metrics  # windows inside the blocks
    assert abs(narrow["slope_y"]) < 4 * narrow["slope_y_se"]


def test_growth_shape_says_when_too_few_points_are_left():
    sets = [F.Setting("spam", 0, 0, sb) for sb in (0, 1)]
    sets += [F.Setting("mediated-barrier", k, 0, sb) for k in (1, 40) for sb in (0, 1)]
    bits = F.simulate(sets, TRIPLE, TUNA_LIKE, 8192, seed=2)
    res = F.growth_shape(sets, bits, "mediated-barrier")
    assert res.metrics["fits"] == {} and res.lines[-1] == "  only k = [0, 1] left: too few points for a fit"


# ---------------------------------------------------------------- Pauli twirl

TWIRL_PLAN = F.plan_twirl((1, 2, 4), 8, 4, preps=A0)


def test_t_distribution_matches_scipy():
    from scipy import stats

    for nu in (1, 3, 7.5, 31, 200, 1500):
        for t in (-2.0, 0.0, 0.7, 3.0, 9.0, 30.0):
            assert F.t_sf(t, nu) == pytest.approx(stats.t.sf(t, nu), rel=1e-9)
        for p in (0.25, 0.025, 1e-7):
            assert F.t_quantile(p, nu) == pytest.approx(stats.t.isf(p, nu), rel=1e-9)
    # a jackknife error from 32 instances: t = 5 is only 4.2 normal sigma
    assert F.t_sigma(5.0, 31) == pytest.approx(stats.norm.isf(stats.t.sf(5.0, 31)), rel=1e-9)
    assert F.t_sigma(5.0, 31) < 4.3
    assert F.t_sigma(-5.0, 31) == -F.t_sigma(5.0, 31)
    # above T_DOF_MAX the tail of T_DOF_MAX: never lighter than the normal one
    assert F.t_sigma(5.0, math.inf) == F.t_sigma(5.0, F.T_DOF_MAX) == pytest.approx(4.984, abs=1e-3)
    assert F.satterthwaite([(1.0, 10), (1.0, 10)]) == pytest.approx(20) and F.satterthwaite([(0.0, 3)]) == math.inf
    assert math.isnan(F.t_sigma(math.nan, 10))  # not +inf, which would read as an EXCESS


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
