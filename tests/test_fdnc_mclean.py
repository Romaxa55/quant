"""Run 11 (docs/kalai/run-11.md): run 10's circuits named rc-*, the verdict on the shots whose record of M equals its
state at every reading; the next-shot check on the slope over k; the analysis on the stim model."""

import math
import re
from collections import Counter

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F

ROUNDS = (2, 4)
COPIES = 8
PLAN = F.plan_mstate(ROUNDS, COPIES, clean=True)
JOINT = F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.02)


def test_plan_names_and_the_same_circuits_as_run_10():
    kinds = Counter(s.variant for s in PLAN)
    assert kinds == {"spam": 2 * COPIES, **{v: len(ROUNDS) * 2 * COPIES for v in F.MSTATE_CLEAN}}
    for s in PLAN:
        assert F.setting_from_name(s.name) == s
    assert F.Setting("rc-z1", 2, 0, 1, instance=3).name == "fdnc-rc-z1-k2-0--t3"
    with pytest.raises(ValueError, match="run 11's families"):
        F.Setting("rc-z2", 2, instance=0)
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-rc-z0-k2-0+")  # always one of its copies
    for v in F.MSTATE_CLEAN:  # rc-* is rs-*, op for op, record and echo alike
        for k in ROUNDS:
            for sa, sb in A0:
                new, old = F.Setting(v, k, sa, sb, instance=1), F.Setting("rs-" + v[3:], k, sa, sb, instance=1)
                assert F.build_ops(new, TRIPLE) == F.build_ops(old, TRIPLE)
                assert (new.m_pattern, new.e_pattern, new.n_mid, new.n_clbits, new.m_read) == \
                    (old.m_pattern, old.e_pattern, old.n_mid, old.n_clbits, old.m_read)
                assert new.mstate and new.readout and not new.mid_measured
                assert F.one_sided_faults(new, TRIPLE) == []  # the sign theorem's premise holds, as in run 10


def test_clean_shots():
    z1 = F.Setting("rc-z1", 4, 0, 0, instance=0)  # 4 readings of M, then A's and B's bits
    arr = np.array([[1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1]], dtype=bool)
    assert F.clean_shots(z1, arr).tolist() == [True, False, False]
    z0 = F.Setting("rc-z0", 4, 0, 0, instance=0)
    assert F.clean_shots(z0, arr).tolist() == [False, False, False]
    assert F.clean_shots(z0, np.array([[0, 0, 0, 0, 1, 1]], dtype=bool)).tolist() == [True]  # A's, B's bits not looked at
    w1 = F.Setting("rc-w1", 4, 0, 0, instance=0)
    assert F.clean_shots(w1, np.zeros((5, 2), dtype=bool)).all()  # no record: every shot


def test_lag_slope():
    from qlab.fdnc.twirl import _lag_slope

    rng = np.random.default_rng(1)
    flat = {k: [(np.ones(4000), np.ones(4000))] for k in (2, 4)}
    assert math.isnan(_lag_slope(flat, 1000)[0])  # no spread in the outcomes: nothing to fit
    raw: dict[int, list] = {k: [] for k in (2, 4, 6)}
    for k in raw:
        for _ in range(4):
            n = 20000
            z = np.where(rng.random(n) < 0.97, 1.0, -1.0)
            x = np.where(rng.random(n) < 0.9, 1.0, -1.0)
            if k == 6:  # the next shot's x follows this shot's z in a fifth of the shots
                x[1:] = np.where(rng.random(n - 1) < 0.2, z[:-1], x[1:])
            raw[k].append((z, x))
    s, se = _lag_slope(raw, 2000)
    assert s > 3 * se > 0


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


def _event_after_each_reading(p, monkeypatch):
    """A joint flip of A and B that comes with a flip of M, after each reading of M: M's record shows it (except after
    the last reading, the same at every k, so not in lam)."""
    import stim

    import qlab.fdnc.noise as N

    a, m, b = TRIPLE
    real = N.to_stim

    def to_stim(ops, noise, active):
        c = real(ops, noise, active)
        if not any(op[0] == "midz" for op in ops):
            return c
        out = stim.Circuit()
        for inst in c:
            out.append(inst)
            if inst.name == "M" and [t.value for t in inst.targets_copy()] == [m]:
                out.append("CORRELATED_ERROR", [stim.target_x(m), stim.target_x(a), stim.target_z(b)], p)
        return out

    monkeypatch.setattr(N, "to_stim", to_stim)


def _event_seen_only_in_1(p, monkeypatch):
    """The plan's alternative: after each reading of M an event flips A and B and drops an excited M to |0>; with M in
    |0> it leaves no mark in M's record (X_A Z_B in rc-z0), with M in |1> it does (X_M X_A Z_B in rc-z1)."""
    import stim

    import qlab.fdnc.noise as N

    a, m, b = TRIPLE
    real = N.to_stim

    def to_stim(ops, noise, active):
        c = real(ops, noise, active)
        if not any(op[0] == "midz" for op in ops):
            return c
        flip_m = ("x", m) in ops  # rc-z1: an X on M before round 1
        out = stim.Circuit()
        for inst in c:
            out.append(inst)
            if inst.name == "M" and [t.value for t in inst.targets_copy()] == [m]:
                targets = [stim.target_x(a), stim.target_z(b)]
                out.append("CORRELATED_ERROR", ([stim.target_x(m)] if flip_m else []) + targets, p)
        return out

    monkeypatch.setattr(N, "to_stim", to_stim)


def test_independent_noise_gives_no_lam():
    res = _run(TUNA_LIKE)
    for v in F.MSTATE_CLEAN:
        lam, se = res.metrics[v]["lam"], res.metrics[v]["lam_se"]
        assert abs(lam) < 4 * se + 0.002, (v, lam, se)
        assert "lag_slope" in res.metrics[v]
    assert res.metrics["run"] == "mclean"
    assert re.fullmatch(r"NOT STATE-DEPENDENT: 'state' is [+-]\d\.\d sigma \(needs <= -3\); no other difference "
                        r"reaches 3 sigma", res.metrics["verdict"]), res.metrics["verdict"]
    share = res.metrics["clean_share"]
    assert 0.7 < share["rc-z1"][4] < share["rc-z1"][2] < 1  # readout errors of M take shots out, more at larger k
    assert set(res.metrics["every_shot"]) >= {"rc-z0", "rc-z1", "parts", "run10"}
    assert set(res.metrics["x_b"]) == {*F.MSTATE_CLEAN, "read 1-0", "wait 1-0", "read less wait"}
    for v in ("rc-z0", "rc-z1"):
        assert set(res.metrics["between"][v]) == set(ROUNDS)


@pytest.mark.parametrize("families, verdict", [
    (("rc-z0",), r"STATE-DEPENDENT: reading M in \|0> adds more joint part than reading it in \|1> \('state' -\d+\.\d "
                 r"sigma, needs <= -3\); at least 3 sigma: read0"),
    (("rc-z0", "rc-z1"), r"NOT STATE-DEPENDENT: 'state' is [+-]\d\.\d sigma \(needs <= -3\); at least 3 sigma: read0, "
                         r"read1"),
], ids=["read-in-0", "any-reading"])
def test_verdict_names_the_state(families, verdict, monkeypatch):
    _joint_only_in(families, monkeypatch)
    res = _run(JOINT, shots=8000)
    assert re.fullmatch(verdict, res.metrics["verdict"]), res.metrics["verdict"]


def test_a_joint_flip_with_a_flip_of_m_is_not_in_the_clean_shots(monkeypatch):
    _event_after_each_reading(0.02, monkeypatch)
    res = _run(TUNA_LIKE, shots=8000)
    for v in ("rc-z0", "rc-z1"):  # on the clean shots: nothing; on every shot: the events
        clean, every = res.metrics[v], res.metrics["every_shot"][v]
        assert abs(clean["lam"]) < 4 * clean["lam_se"] + 0.002, (v, clean["lam"], clean["lam_se"])
        assert every["lam"] > 5 * every["lam_se"], (v, every["lam"], every["lam_se"])
    assert res.metrics["verdict"].startswith("NOT STATE-DEPENDENT"), res.metrics["verdict"]
    assert "read0" not in res.metrics["verdict"] and "read1" not in res.metrics["verdict"]


def test_an_event_seen_only_in_1_passes_the_clean_reading_but_not_the_event_check(monkeypatch):
    _event_seen_only_in_1(0.02, monkeypatch)
    res = _run(TUNA_LIKE, shots=8000)
    assert re.fullmatch(r"STATE-DEPENDENT: .*; at least 3 sigma: read0", res.metrics["verdict"]), res.metrics["verdict"]
    check = res.metrics["every_shot"]["event_check"]
    assert "could explain" in check, check
    models = res.metrics["every_shot"]["models"]
    assert abs(models["observed"] - models["event"]) < abs(models["observed"] - models["only_in_0"])


def test_event_check_branches():
    from qlab.fdnc.mclean import _event_check

    assert "does not explain" in _event_check({"state": {"value": -1e-4, "sigma": -3.4, "lower95": -2e-4,
                                                         "upper95": -4e-5}})
    assert "could explain" in _event_check({"state": {"value": -1e-5, "sigma": -0.3, "lower95": -8e-5,
                                                      "upper95": 6e-5}})
    assert "in between" in _event_check({"state": {"value": -8e-5, "sigma": -2.5, "lower95": -1.5e-4,
                                                   "upper95": -1e-5}})
    assert _event_check({"state": {"withheld": ["x"]}}).startswith("not read")


def test_too_few_clean_shots_give_no_verdict_not_an_error():
    bits = F.simulate(PLAN, TRIPLE, TUNA_LIKE, 1500, seed=4)
    for s, b in zip(PLAN, bits, strict=True):
        if s.variant == "rc-z1" and s.rounds == 4 and s.instance == 0:
            b[:, 0] = False  # M's first reading off its state in every shot: no clean shot
    res = F.analyze(PLAN, bits, TRIPLE, window=512)
    assert res.metrics["verdict"].startswith("NO VERDICT"), res.metrics["verdict"]
    assert "rc-z1" not in res.metrics  # not analysed


def test_analysis_rejects_incomplete_or_mixed_runs():
    bits = F.simulate(PLAN, TRIPLE, F.Noise(), 50)
    keep = [(s, b) for s, b in zip(PLAN, bits, strict=True) if s.variant != "rc-z1"]
    with pytest.raises(ValueError, match="missing rc-z1"):
        F.analyze([s for s, _ in keep], [b for _, b in keep], TRIPLE)
    run10 = F.plan_mstate(ROUNDS, COPIES)
    mixed = PLAN + [s for s in run10 if s.variant == "rs-z0"]
    with pytest.raises(ValueError, match="run 11 has no rs-z0"):
        F.analyze(mixed, F.simulate(mixed, TRIPLE, F.Noise(), 50), TRIPLE)


def test_experiment():
    from qlab import experiments as X

    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_record=True)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    assert Counter(s.variant for s in sets) == Counter(s.variant for s in PLAN)
    assert exp.meta["m_state"]["clean_record"] is True
    assert exp.meta["witness"].startswith("run 11:") and "record of M equals its state" in exp.meta["witness"]
    run10 = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES)
    assert "clean_record" not in run10.meta["m_state"] and run10.meta["witness"].startswith("run 10:")
    order = [n.replace("-rc-", "-rs-") for n in exp.meta["settings"]]
    assert order != run10.meta["settings"]  # its own shuffle
    with pytest.raises(ValueError, match="--clean-record goes with --m-state"):
        X.fdnc(TRIPLE, list(ROUNDS), preps=A0, clean_record=True)


def test_cli_stim_and_from_run(tmp_path, monkeypatch, capsys):
    from qlab import cli
    from qlab import experiments as X
    from qlab.backends import Execution, RunResult

    args = ["fdnc", "--triple", ",".join(map(str, TRIPLE)), "--rounds", "2,4", "--preps", "0+,0-", "--m-state", "8",
            "--clean-record", "--stim", "-s", "2000"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Differences of lam on the clean shots" in out and "M read in Z in |1>, clean shots (rc-z1)" in out

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_record=True)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = []
    for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 2000, seed=2):
        raw = (b[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
        strings.append([raw[i:i + b.shape[1]] for i in range(0, len(raw), b.shape[1])])
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path)]) == 0
    assert "Differences of lam on the clean shots" in capsys.readouterr().out
    assert cli.main(["fdnc", "--from-run", str(path), "--clean-record"]) == 2
    assert "--clean-record" in capsys.readouterr().err
