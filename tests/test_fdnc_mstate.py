"""Run 10 (docs/kalai/run-10.md): M in one state in every round, waiting or read in Z; the circuits, the sign
theorem's premise and the analysis on the stim model."""

import math
import re
from collections import Counter

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F

ROUNDS = (2, 4)
COPIES = 8
PLAN = F.plan_mstate(ROUNDS, COPIES)


def test_plan_counts_names_and_order():
    kinds = Counter(s.variant for s in PLAN)
    assert kinds == {"spam": 2 * COPIES, **{v: len(ROUNDS) * 2 * COPIES for v in F.MSTATE}}
    assert all((s.sa, s.sb) in A0 for s in PLAN)
    assert [s.name for s in PLAN] == [s.name for s in F.plan_mstate(ROUNDS, COPIES)]  # seeded
    assert [s.variant for s in PLAN[:2 * COPIES]] != ["spam"] * (2 * COPIES)  # shuffled
    for s in PLAN:
        assert F.setting_from_name(s.name) == s
    assert F.Setting("rs-z1", 2, 0, 1, instance=3).name == "fdnc-rs-z1-k2-0--t3"


@pytest.mark.parametrize("kwargs, match", [
    ({"rounds": (1, 2)}, "even round counts"),
    ({"rounds": (2,)}, "even round counts"),
    ({"copies": 2}, "at least"),
    ({"preps": ((0, 0), (1, 0))}, r"A=\|0>"),
])
def test_plan_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        F.plan_mstate(**{"rounds": ROUNDS, "copies": COPIES, **kwargs})


def test_names_reject_other_rs_families():
    with pytest.raises(ValueError, match="run 10's families"):
        F.Setting("rs-z2", 2, instance=0)
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-rs-z0-k2-0+")  # always one of its copies


def test_states_records_and_ops():
    a, m, b = TRIPLE
    for v in F.MSTATE:
        s = F.Setting(v, 4, 0, 1, instance=5)
        state = int(v[-1])
        assert s.m_pattern == (state,) * 4 and s.e_pattern == (0, 1, 0, 1)
        assert s.mstate and s.readout and not s.mid_measured
        assert s.n_mid == (4 if v.startswith("rs-z") else 0) and s.n_clbits == s.n_mid + 2
        ops = F.build_ops(s, TRIPLE)
        assert not any(op[0] in ("cx", "pauli", "mid") for op in ops)
        assert ops.count(("x", m)) == state  # one X on M before round 1 for |1>, none for |0>
        if state:
            assert ops.index(("x", m)) < ops.index(("wait", F.GATE_FILL, a, m, b))
        assert ops.count(("x", b)) == 2 + s.sb  # B's echo in rounds 2 and 4 (and |-> prepared with an X)
        midz = [op for op in ops if op[0] == "midz"]
        waits = [op for op in ops if op == ("wait", F.MEAS_CYCLES, a, m, b)]
        assert (len(midz), len(waits)) == ((4, 0) if v.startswith("rs-z") else (0, 4))
        assert all(op[1] == m for op in midz)
    # rs-z0 is run 9's rx-zm and rs-w0 its rx-idle, op for op, where their pattern is all |0>
    for new, old in (("rs-z0", "rx-zm"), ("rs-w0", "rx-idle")):
        t = next(t for t in range(8) if F.Setting(old, 4, 0, 0, instance=t).m_pattern == (0, 0, 0, 0))
        assert F.build_ops(F.Setting(new, 4, 0, 0, instance=0), TRIPLE) == \
            F.build_ops(F.Setting(old, 4, 0, 0, instance=t), TRIPLE)


def test_noiseless_outcomes_and_records():
    sets = [s for s in PLAN if s.rounds == 4 and s.instance == 0]
    for s, arr in zip(sets, F.simulate(sets, TRIPLE, F.Noise(), 200), strict=True):
        z, x = F._zx(s, arr, "B")
        assert np.all(z == 1) and np.all(x == 1), s.name
        if s.variant.startswith("rs-z"):
            assert np.all(arr[:, :s.n_mid] == int(s.variant[-1])), s.name  # M's record is its state


def test_sign_theorem_premise_holds():
    for v in F.MSTATE:
        for sa, sb in A0:
            assert F.one_sided_faults(F.Setting(v, 4, sa, sb, instance=0), TRIPLE) == [], v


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


JOINT = F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.02)


def test_independent_noise_gives_no_lam():
    res = _run(TUNA_LIKE)
    for v in F.MSTATE:
        lam, se = res.metrics[v]["lam"], res.metrics[v]["lam_se"]
        assert abs(lam) < 4 * se + 0.002, (v, lam, se)
    assert res.metrics["run"] == "mstate"
    assert re.fullmatch(r"NOT STATE-DEPENDENT: 'state' is [+-]\d\.\d sigma \(needs <= -3\); no other difference "
                        r"reaches 3 sigma", res.metrics["verdict"]), res.metrics["verdict"]
    assert set(res.metrics["x_b"]) == {*F.MSTATE, "read 1-0", "wait 1-0", "read less wait"}


def test_joint_part_in_every_family_cancels():
    res = _run(JOINT, shots=8000)
    for v in F.MSTATE:
        assert abs(res.metrics[v]["lam"] - 0.02) < 0.25 * 0.02, v
    for key, p in res.metrics["parts"].items():
        assert abs(p["sigma"]) < 3.5, (key, p)
    assert res.metrics["verdict"].startswith("NOT STATE-DEPENDENT"), res.metrics["verdict"]


@pytest.mark.parametrize("families, verdict", [
    (("rs-z0",), r"STATE-DEPENDENT: reading M in \|0> adds more joint part than reading it in \|1> \('state' -\d+\.\d "
                 r"sigma, needs <= -3\); at least 3 sigma: read0"),
    (("rs-z0", "rs-z1"), r"NOT STATE-DEPENDENT: 'state' is [+-]\d\.\d sigma \(needs <= -3\); at least 3 sigma: read0, "
                         r"read1"),
    (("rs-z1",), r"STATE-DEPENDENT, THE OTHER WAY: reading M in \|1> adds more joint part than reading it in \|0> "
                 r"\('state' \+\d+\.\d sigma\); at least 3 sigma: read1"),
    (("rs-w1",), r"STATE-DEPENDENT: .*; at least 3 sigma: wait1; below zero at 3 sigma: read1"),
], ids=["read-in-0", "any-reading", "read-in-1", "waiting-in-1"])
def test_verdict_names_the_state(families, verdict, monkeypatch):
    _joint_only_in(families, monkeypatch)
    res = _run(JOINT, shots=8000)
    assert re.fullmatch(verdict, res.metrics["verdict"]), res.metrics["verdict"]


def test_verdict_branches():
    neg = {"value": -0.001, "se": 0.0002, "dof": 50, "sigma": -5.0}
    small = {"value": 0.0, "se": 0.0002, "dof": 50, "sigma": 0.1}
    assert F._verdict_mstate({"state": neg}, ["drift"]) == "NO VERDICT: drift"
    assert F._verdict_mstate({"state": {"withheld": ["x"]}}, []) == "NO VERDICT: 'state' withheld (above)"
    assert F._verdict_mstate({"state": {**neg, "sigma": math.nan}}, []) == "NO VERDICT: 'state' has no finite sigma"
    assert F._verdict_mstate({"state": neg, "read0": small, "read1": {"withheld": ["y"]}}, []) == (
        "STATE-DEPENDENT: reading M in |0> adds more joint part than reading it in |1> ('state' -5.0 sigma, needs <= "
        "-3); no other difference reaches 3 sigma; withheld or without a finite sigma: read1")
    assert F._verdict_mstate({"state": small, "wait1": {**neg, "sigma": -4.0}}, []) == (
        "NOT STATE-DEPENDENT: 'state' is +0.1 sigma (needs <= -3); no other difference reaches 3 sigma; below zero "
        "at 3 sigma: wait1")


def test_analysis_rejects_incomplete_runs():
    bits = F.simulate(PLAN, TRIPLE, F.Noise(), 50)
    keep = [(s, b) for s, b in zip(PLAN, bits, strict=True) if s.variant != "rs-z1"]
    with pytest.raises(ValueError, match="missing rs-z1"):
        F.analyze([s for s, _ in keep], [b for _, b in keep], TRIPLE)


def test_experiment():
    from qlab import experiments as X

    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES)
    assert len(exp.circuits) == len(PLAN) and exp.meta["settings"] == [s.name for s in PLAN]
    assert exp.meta["m_state"]["copies"] == COPIES and "bell" not in exp.meta
    assert exp.meta["m_state"]["m_patterns"]["fdnc-rs-z1-k4-0+-t0"] == "1111"
    for kwargs, match in (({"phase_bell": True}, "drop --phase-robust-bell"),
                          ({"reading": 8}, "different runs"),
                          ({"rounds": [1, 2]}, "even round counts")):
        with pytest.raises(ValueError, match=match):
            X.fdnc(**{"triple": TRIPLE, "rounds": list(ROUNDS), "preps": A0, "m_state": COPIES, **kwargs})


def test_cli_stim_and_from_run(tmp_path, monkeypatch, capsys):
    from qlab import cli
    from qlab import experiments as X
    from qlab.backends import Execution, RunResult

    args = ["fdnc", "--triple", ",".join(map(str, TRIPLE)), "--rounds", "2,4", "--preps", "0+,0-", "--m-state", "8",
            "--stim", "-s", "2000"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Differences of lam" in out and "M read in Z in |1> (rs-z1)" in out

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = []
    for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 2000, seed=2):
        raw = (b[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
        strings.append([raw[i:i + b.shape[1]] for i in range(0, len(raw), b.shape[1])])
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path)]) == 0
    assert "STATE-DEPENDENT" in capsys.readouterr().out
    assert cli.main(["fdnc", "--from-run", str(path), "--m-state", "8"]) == 2
    assert "--m-state" in capsys.readouterr().err


def test_decayed_family_gives_no_verdict_not_an_error():
    bits = F.simulate(PLAN, TRIPLE, F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005), 400, seed=3)
    rng = np.random.default_rng(0)
    for s, b in zip(PLAN, bits, strict=True):
        if s.variant == "rs-w1" and s.rounds == 4:
            b[:, s.n_mid + 1] = rng.random(len(b)) < (0.52 if s.sb == 0 else 0.48)
    res = F.analyze(PLAN, bits, TRIPLE, window=2048)
    assert res.metrics["verdict"].startswith("NO VERDICT")
    assert math.isnan(res.metrics["x_b"]["rs-w1"]["slope"])  # the secondary line gives nan, not an error
