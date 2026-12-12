"""Run 9 (docs/kalai/run-9.md): the families that vary the window between the barriers, their circuits, the sign
theorem's premise and the analysis on the stim model."""

import math
import re
from collections import Counter

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F

ROUNDS = (2, 4)
COPIES = 8  # a multiple of 2^(k-1) for k = 4
Q = 4  # a qubit outside TRIPLE = (0, 1, 3)
PLAN = F.plan_readout(ROUNDS, COPIES, (Q,))
FAMILIES = (*F.READOUT_BASE, f"rx-zq{Q}")


def test_plan_counts_names_and_order():
    kinds = Counter(s.variant for s in PLAN)
    assert kinds == {"spam": 2 * COPIES, **{v: len(ROUNDS) * 2 * COPIES for v in FAMILIES}}
    assert {s.rounds for s in PLAN if s.readout} == set(ROUNDS)
    assert all((s.sa, s.sb) in A0 for s in PLAN)
    assert [s.name for s in PLAN] == [s.name for s in F.plan_readout(ROUNDS, COPIES, (Q,))]  # seeded
    assert [s.variant for s in PLAN[:2 * COPIES]] != ["spam"] * (2 * COPIES)  # shuffled
    assert F.Setting(f"rx-zq{Q}", 2, 0, 1, instance=3).name == f"fdnc-rx-zq{Q}-k2-0--t3"


@pytest.mark.parametrize("kwargs, match", [
    ({"rounds": (1, 2)}, "even round counts"),
    ({"rounds": (2, 3)}, "even round counts"),
    ({"rounds": (2,)}, "even round counts"),
    ({"copies": 4}, "multiple of 2"),
    ({"copies": 2, "rounds": (2,  4)}, "at least"),
    ({"preps": ((0, 0), (1, 0))}, r"A=\|0>"),
    ({"qubits": (-1,)}, ">= 0"),
])
def test_plan_rejects(kwargs, match):
    args = {"rounds": ROUNDS, "copies": COPIES, "qubits": (Q,), **kwargs}
    with pytest.raises(ValueError, match=match):
        F.plan_readout(**args)


def test_names():
    for s in PLAN:
        assert F.setting_from_name(s.name) == s
    for bad in ("rx-zq", "rx-foo", "rx-zqx"):
        with pytest.raises(ValueError, match="run 9's families"):
            F.Setting(bad, 2, instance=0)
    assert F.Setting("rx-zq12", 2, instance=0).readout_qubit == 12
    assert F.Setting("rx-zm", 2, instance=0).readout_qubit == -1
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-rx-hm-k2-0+")  # always one of its copies


def test_patterns_and_records():
    for t in range(COPIES):
        same = {F.Setting(v, 4, 0, 1, instance=t).m_pattern for v in ("rx-idle", "rx-zm", f"rx-zq{Q}")}
        assert len(same) == 1 and len(next(iter(same))) == 4  # paired across the families: copy t, one pattern
    assert F.Setting("rx-hm", 4, instance=0).m_pattern == ()
    for v in FAMILIES:
        s = F.Setting(v, 4, instance=0)
        assert s.e_pattern == (0, 1, 0, 1)
        assert s.n_mid == (0 if v == "rx-idle" else 4) and s.n_clbits == s.n_mid + 2
        assert s.mid_measured == (v == "rx-hm") and s.mid_record == (v != "rx-idle")


def test_round_ops():
    a, m, b = TRIPLE
    ops = {v: F.build_ops(F.Setting(v, 2, 0, 0, instance=1), TRIPLE) for v in FAMILIES}
    for v, o in ops.items():
        assert not any(op[0] in ("cx", "pauli") for op in o), v
        assert o.count(("x", b)) == 1  # B's echo in round 2
        fill = ("wait", F.GATE_FILL, a, m, b, Q) if v.startswith("rx-zq") else ("wait", F.GATE_FILL, a, m, b)
        assert sum(op == fill for op in o) == 2  # Q waits too: its readings are never back to back
        fences = [op for op in o if op[0] == "barrier"]
        assert all(op == (("barrier", a, m, b, Q) if v.startswith("rx-zq") else ("barrier", a, m, b)) for op in fences)
    assert [op for op in ops["rx-idle"] if op[0] == "wait" and op[1] == F.MEAS_CYCLES] == [
        ("wait", F.MEAS_CYCLES, a, m, b)] * 2
    assert [op for op in ops["rx-hm"] if op[0] in ("mid", "midz")] == [("mid", m, 0), ("mid", m, 1)]
    assert [op for op in ops["rx-zm"] if op[0] in ("mid", "midz")] == [("midz", m, 0), ("midz", m, 1)]
    assert [op for op in ops[f"rx-zq{Q}"] if op[0] in ("mid", "midz")] == [("midz", Q, 0), ("midz", Q, 1)]
    s = F.Setting("rx-zm", 2, 0, 0, instance=1)
    assert ops["rx-zm"].count(("x", m)) == sum(s.m_pattern)  # M's state by its pattern (|0> in round 1)


def test_circuit_width():
    s = F.Setting(f"rx-zq{Q}", 2, 0, 0, instance=0)
    assert F.width(TRIPLE, PLAN) == Q + 1 and F.width(TRIPLE) == max(TRIPLE) + 1
    assert F.circuit(s, TRIPLE).num_qubits == Q + 1
    assert F.circuit(F.Setting("rx-hm", 2, instance=0), TRIPLE).num_qubits == max(TRIPLE) + 1
    assert F.circuit(F.Setting("rx-hm", 2, instance=0), TRIPLE, 9).num_qubits == 9
    with pytest.raises(ValueError, match="needs 5 qubits"):
        F.circuit(s, TRIPLE, 4)
    assert F.transpile_options(TRIPLE, 9)["initial_layout"] == list(range(9))
    assert F.transpile_options(TRIPLE)["initial_layout"] == list(range(max(TRIPLE) + 1))
    qc = F.circuit(F.Setting("rx-zm", 2, instance=0), TRIPLE)
    assert Counter(i.operation.name for i in qc.data)["h"] == 2  # B's preparation and its X measurement, none on M


def test_noiseless_outcomes_and_records():
    sets = [s for s in PLAN if s.readout and s.instance < 3]
    for s, arr in zip(sets, F.simulate(sets, TRIPLE, F.Noise(), 200), strict=True):
        z, x = F._zx(s, arr, "B")
        assert (z == 1).all() and (x == 1).all(), s.name
        mm = arr[:, :s.n_mid]
        if s.variant == "rx-zm":
            assert (mm == np.array(s.m_pattern, dtype=bool)).all(), s.name
        if s.readout_qubit >= 0:
            assert not mm.any(), s.name


def test_sign_theorem_premise_holds():
    """No single Pauli on M or on the qubit read flips an outcome, none on A flips X_B, none on B flips Z_A."""
    for v in FAMILIES:
        for sa, sb in A0:
            for t in range(3):
                assert F.one_sided_faults(F.Setting(v, 4, sa, sb, instance=t), TRIPLE) == [], v


def _run(noise, shots=6000, seed=11):
    bits = F.simulate(PLAN, TRIPLE, noise, shots, seed=seed)
    return F.analyze(PLAN, bits, TRIPLE, window=2048)


def _joint_only_in(families, monkeypatch):
    import qlab.fdnc.noise as N

    real = N.build_ops

    def ops(s, triple):
        out = real(s, triple)
        return out if s.variant in families else [op for op in out if op[0] != "joint"]

    monkeypatch.setattr(N, "build_ops", ops)


def test_independent_noise_gives_no_lam():
    res = _run(TUNA_LIKE)
    for v in FAMILIES:
        lam, se = res.metrics[v]["lam"], res.metrics[v]["lam_se"]
        assert abs(lam) < 4 * se + 0.002, (v, lam, se)
    assert res.metrics["run"] == "readout"
    assert res.metrics["verdict"].startswith("NOT REPLICATED"), res.metrics["verdict"]
    assert set(res.metrics["between"]) == {"pulse", f"q{Q}"}
    assert all(b["reading"].startswith("the rule is not applied") for b in res.metrics["between"].values())
    rec = res.metrics["record"]
    assert set(rec) == {"rx-hm", "rx-zm", f"rx-zq{Q}"}
    assert rec["rx-hm"]["memory_kmax"] and not rec["rx-zm"]["memory_kmax"] and not rec[f"rx-zq{Q}"]["memory_kmax"]
    assert rec["rx-zm"]["stuck"] == {}
    pat = res.metrics["pattern"]
    assert pat["k"] == max(ROUNDS) and 0.02 < pat["read_1_given_0"] < 0.2
    assert 0 < pat["first_1_given_0"] <= pat["read_1_given_0"] + 0.01 and 0 < pat["first_0_given_1"] < 0.2
    assert res.metrics["run8"]["reading"]
    p1 = res.metrics["p1"]
    assert all(abs(p - 0.5) < 0.02 for p in p1["rx-hm"])
    assert all(0.03 < p < 0.08 for p in p1[f"rx-zq{Q}"])  # the model's readout flip, 0.05


def test_joint_part_cancels_in_the_differences():
    """The model's joint part acts after every round whatever the window holds: every family carries it, and every
    difference cancels it."""
    joint = 0.02
    res = _run(F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=joint), shots=8000)
    for v in FAMILIES:
        assert abs(res.metrics[v]["lam"] - joint) < 0.25 * joint, v
    for key, p in res.metrics["parts"].items():
        assert abs(p["sigma"]) < 3.5, (key, p)
    assert re.fullmatch(r"NOT REPLICATED: 'readout' is [+-]\d\.\d sigma \(needs >= 3\); no other difference reaches 3 "
                        r"sigma", res.metrics["verdict"]), res.metrics["verdict"]


@pytest.mark.parametrize("families, verdict", [
    (("rx-hm",), r"REPLICATED: reading M in X adds a joint part \('readout' \d+\.\d sigma, needs >= 3\); also at "
                 r"least 3 sigma: projection"),
    (("rx-hm", "rx-zm"), r"REPLICATED: .*; also at least 3 sigma: pulse"),
    ((f"rx-zq{Q}",), rf"NOT REPLICATED: 'readout' is [+-]\d\.\d sigma \(needs >= 3\); also at least 3 sigma: q{Q}"),
    (("rx-idle",), r"NOT REPLICATED: 'readout' is -\d+\.\d sigma \(needs >= 3\); no other difference reaches 3 sigma; "
                   rf"below zero at 3 sigma: readout, pulse, q{Q}"),
], ids=["read-in-x", "any-reading-of-m", "other-qubit", "only-waiting"])
def test_verdict_names_the_reading(families, verdict, monkeypatch):
    _joint_only_in(families, monkeypatch)
    res = _run(F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.02), shots=8000)
    assert re.fullmatch(verdict, res.metrics["verdict"]), res.metrics["verdict"]


def test_verdict_branches():
    ok = {"value": 0.001, "se": 0.0002, "dof": 50, "sigma": 5.0}
    small = {"value": 0.0, "se": 0.0002, "dof": 50, "sigma": 0.1}
    assert F._verdict_readout({"readout": ok}, ["drift"]) == "NO VERDICT: drift"
    assert F._verdict_readout({"readout": {"withheld": ["x"]}, "pulse": ok}, []) == \
        "NO VERDICT: 'readout' withheld (above)"
    assert F._verdict_readout({"readout": {**ok, "sigma": math.nan}}, []) == \
        "NO VERDICT: 'readout' has no finite sigma"
    assert F._verdict_readout({"readout": ok, "pulse": small, "q7": {"withheld": ["y"]}}, []) == (
        "REPLICATED: reading M in X adds a joint part ('readout' 5.0 sigma, needs >= 3); no other difference reaches "
        "3 sigma; withheld or without a finite sigma: q7")
    assert F._verdict_readout({"readout": small, "pulse": {**ok, "sigma": -4.0}}, []) == (
        "NOT REPLICATED: 'readout' is +0.1 sigma (needs >= 3); no other difference reaches 3 sigma; below zero at 3 "
        "sigma: pulse")


@pytest.mark.parametrize("spread, sigma, verdict, reading", [
    (0.0002, 6.0, "REPLICATED: x", "not separated from a common cause through M's state"),
    (0.0, 6.0, "REPLICATED: x", "stays at least 3 sigma without the spread between copies"),
    (0.0002, 2.0, "REPLICATED: x", "the rule is not applied: the verdict does not name it at >= 3 sigma"),
    (0.0, 6.0, "NO VERDICT: x", "the rule is not applied: the verdict does not name it at >= 3 sigma"),
])
def test_spread_between_copies_rule(spread, sigma, verdict, reading):
    """A common cause through M's state lives in the spread between copies of the families with M's pattern: pulse
    (and q<Q>) less the difference of that spread, and the rule on it."""
    parts = {"pulse": {"value": 0.0003, "se": 0.00005, "dof": 100, "sigma": sigma}, "q7": {"withheld": ["x"]}}
    metrics = {"verdict": verdict, "flags": [], "rx-zm": {"drift": {"slope": spread, "slope_se": 0.00001}},
               "rx-idle": {"drift": {"slope": 0.0, "slope_se": 0.00001}}}
    lines: list[str] = []
    F._between_lines(parts, metrics, ["rx-zq7"], lines)
    got = metrics["between"]
    assert got["pulse"]["reading"] == reading
    assert abs(got["pulse"]["value"] - (0.0003 - spread)) < 1e-12
    assert got["q7"]["reading"].startswith("not computed")
    assert len(lines) == 2


@pytest.mark.parametrize("lo, hi, reading", [
    (0.00002, 0.00015, "below it"), (0.0001, 0.0003, "contains it"), (0.0002, 0.0004, "above it")])
def test_run8_line(lo, hi, reading):
    metrics: dict = {}
    lines: list[str] = []
    F._run8_line({"readout": {"value": (lo + hi) / 2, "lower95": lo, "upper95": hi}}, lines, metrics)
    assert metrics["run8"]["reading"].startswith(reading) and len(lines) == 1
    F._run8_line({"readout": {"withheld": ["x"]}}, lines, metrics)
    assert metrics["run8"]["reading"].startswith("not computed")


def test_analysis_rejects_incomplete_runs():
    bits = F.simulate(PLAN, TRIPLE, F.Noise(), 50)
    keep = [(s, b) for s, b in zip(PLAN, bits, strict=True) if s.variant != "rx-zm"]
    with pytest.raises(ValueError, match="missing rx-zm"):
        F.analyze([s for s, _ in keep], [b for _, b in keep], TRIPLE)
    with pytest.raises(ValueError, match="must not be A, M or B"):
        F.analyze(PLAN, bits, (0, 1, Q))


def test_experiment():
    from qlab import experiments as X

    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, reading=COPIES, reading_qubits=(Q,))
    assert len(exp.circuits) == len(PLAN) and exp.meta["settings"] == [s.name for s in PLAN]
    assert {qc.num_qubits for qc in exp.circuits} == {Q + 1}  # one width: one layout pins every circuit
    assert exp.transpile["initial_layout"] == list(range(Q + 1))
    assert exp.meta["reading"]["qubits"] == [Q] and exp.meta["reading"]["copies"] == COPIES
    assert "rx-zq4" in exp.meta["witness"] and "bell" not in exp.meta
    for kwargs, match in (({"phase_bell": True}, "drop --phase-robust-bell"),
                          ({"reading_qubits": (1,)}, "must not be A, M or B"),
                          ({"factorial": 8}, "different runs"),
                          ({"rounds": [1, 2]}, "even round counts")):
        args = {"triple": TRIPLE, "rounds": list(ROUNDS), "preps": A0, "reading": COPIES, "reading_qubits": (Q,),
                **kwargs}
        with pytest.raises(ValueError, match=match):
            X.fdnc(**args)
    with pytest.raises(ValueError, match="--reading-qubits goes with --reading"):
        X.fdnc(TRIPLE, list(ROUNDS), preps=A0, reading_qubits=(Q,))


def test_cli_stim_and_from_run(tmp_path, monkeypatch, capsys):
    from qlab import cli
    from qlab import experiments as X
    from qlab.backends import Execution, RunResult

    args = ["fdnc", "--triple", ",".join(map(str, TRIPLE)), "--rounds", "2,4", "--preps", "0+,0-", "--reading", "8",
            "--reading-qubits", str(Q), "--stim", "-s", "2000"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Differences of lam" in out and f"q{Q} read in Z (rx-zq{Q})" in out

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, reading=COPIES, reading_qubits=(Q,))
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = []
    for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 2000, seed=2):
        raw = (b[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
        strings.append([raw[i:i + b.shape[1]] for i in range(0, len(raw), b.shape[1])])
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path)]) == 0
    assert "REPLICATED" in capsys.readouterr().out
    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "2"]) == 2  # one k: no slope
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path), "--reading", "8"]) == 2
    assert "--reading" in capsys.readouterr().err
