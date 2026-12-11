"""Run 8 (docs/kalai/run-8.md): the four families, their circuits, the sign theorem's premise and the analysis on the
stim model."""

import math

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F

ROUNDS = (1, 2, 4)
PLAN = F.plan_factorial(ROUNDS, 4)


def test_plan_counts_names_and_order():
    kinds = [s.variant for s in PLAN]
    assert kinds.count("spam") == 8 and kinds.count("bellp-mediated") == 5
    for v in F.FACTORIAL:
        assert kinds.count(v) == 4 * len(ROUNDS) * 2
    assert len(PLAN) == 8 + 5 + 4 * 4 * len(ROUNDS) * 2
    assert all(F.setting_from_name(s.name) == s for s in PLAN)
    assert [s.name for s in F.plan_factorial(ROUNDS, 4)] == [s.name for s in PLAN]  # seeded
    assert [s.name for s in PLAN] != [s.name for s in F.plan_factorial(ROUNDS, 4, seed=None)]


@pytest.mark.parametrize("kwargs, match", [
    ({"preps": ((0, 0), (1, 0))}, "A=|0>"),
    ({"preps": ((0, 0),)}, "A=|0>"),
    ({"copies": 3}, "copies"),
    ({"rounds": (2,)}, "round counts"),
])
def test_plan_rejects(kwargs, match):
    args = {"rounds": ROUNDS, "copies": 4, **kwargs}
    with pytest.raises(ValueError, match=match):
        F.plan_factorial(**args)


def test_name_needs_a_copy_number():
    with pytest.raises(ValueError):
        F.setting_from_name("fdnc-fx-gate-k2-0+")


def test_m_pattern():
    for v in ("fx-gate-mid", "fx-mid"):
        assert F.Setting(v, 8, 0, 0, instance=3).m_flips == (0,) * 8  # measured: M's state comes from its outcome
    pats = [F.Setting("fx-idle", 8, 0, 0, instance=t).m_flips for t in range(8)]
    assert all(p[0] == 0 and len(p) == 8 for p in pats)  # M starts in |0>, as when it is measured
    assert len(set(pats)) > 1  # fixed per copy, different between copies
    assert pats == [F.Setting("fx-idle", 8, 0, 0, instance=t).m_flips for t in range(8)]
    # over many copies M is in |1> about half of rounds 2..8
    states = []
    for t in range(400):
        flips = F.Setting("fx-gate", 8, 0, 1, instance=t).m_flips
        states += list(np.cumsum(flips)[1:] % 2)
    assert abs(np.mean(states) - 0.5) < 0.03


def test_round_ops():
    a, m, b = TRIPLE
    for v in F.FACTORIAL:
        s = F.Setting(v, 3, 0, 1, instance=2)
        ops = F.build_ops(s, TRIPLE)
        assert ops.count(("x", b)) == 3 + 1  # the echo every round, and B's preparation in |->
        assert sum(op[0] == "cx" for op in ops) == (6 if s.gates else 0)
        assert sum(op[0] == "mid" for op in ops) == (3 if s.mid_measured else 0)
        waits = [op for op in ops if op[0] == "wait"]
        assert all(op[1] == m for op in waits)
        assert sorted(op[2] for op in waits) == sorted(([] if s.gates else [F.GATE_FILL] * 3)
                                                       + ([] if s.mid_measured else [F.MEAS_CYCLES] * 3))
        assert sum(op == ("x", m) for op in ops) == sum(s.m_flips)
        assert ops[-2:] == [("mz", a, s.n_mid), ("mx", b, s.n_mid + 1)]
        assert s.n_clbits == s.n_mid + 2
        qc = F.circuit(s, TRIPLE)
        assert qc.count_ops().get("delay", 0) == len(waits)


def test_noiseless_outcomes_are_the_prepared_ones():
    for v in F.FACTORIAL:
        sets = [F.Setting(v, k, sa, sb, instance=t) for k in (1, 2, 5) for sa, sb in A0 for t in range(3)]
        for s, arr in zip(sets, F.simulate(sets, TRIPLE, F.Noise(), 200), strict=True):
            z, x = F._zx(s, arr, "B")
            assert (z == 1).all() and (x == 1).all(), s.name


def test_sign_theorem_premise_holds():
    """No single Pauli on M flips an outcome, none on A flips X_B, none on B flips Z_A: only an event on A and B at
    once can correlate them, with or without the CX and the measurement."""
    for v in F.FACTORIAL:
        for sa, sb in A0:
            for t in range(3):
                assert F.one_sided_faults(F.Setting(v, 3, sa, sb, instance=t), TRIPLE) == [], v


def _run(noise, shots=6000, seed=11):
    bits = F.simulate(PLAN, TRIPLE, noise, shots, seed=seed)
    return F.analyze(PLAN, bits, TRIPLE, window=2048)


def test_independent_noise_gives_no_lam():
    res = _run(TUNA_LIKE)
    for v in F.FACTORIAL:
        lam, se = res.metrics[v]["lam"], res.metrics[v]["lam_se"]
        assert abs(lam) < 4 * se + 0.002, (v, lam, se)
    assert res.metrics["verdict"].startswith(("NOT REPLICATED", "NO VERDICT"))
    for v in ("fx-gate-mid", "fx-mid"):
        rec = res.metrics["record"][v]
        assert abs(rec["diff"]) < 4 * rec["diff_se"] + 1e-4, (v, rec)


def test_joint_part_lands_in_idle():
    """The model's joint part acts after every round whatever the round does: lam of every family carries it, and
    the decomposition puts it in 'idle' alone."""
    joint = 0.02
    res = _run(F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=joint), shots=8000)
    for v in F.FACTORIAL:
        lam = res.metrics[v]["lam"]
        assert abs(lam - joint) < 0.25 * joint, (v, lam)
    parts = res.metrics["parts"]
    assert parts["idle"]["sigma"] >= 3
    for key in ("measurement", "gates", "together"):
        assert abs(parts[key]["sigma"]) < 3.5, (key, parts[key])
    assert res.metrics["verdict"].startswith("SOURCE: idle"), res.metrics["verdict"]
    for v in ("fx-gate-mid", "fx-mid"):  # the model's joint part leaves no trace in M's record
        assert "less than" in res.metrics["record"][v]["reading"], res.metrics["record"][v]


def test_record_regression():
    rng = np.random.default_rng(3)
    n = 40000
    mm = rng.integers(0, 2, (n, 4)).astype(float)
    hit = mm[:, 1] == 1
    # M as a common cause: A and B flip independently of each other, each more often when M read 1 in round 2
    z = np.where(hit & (rng.random(n) < 0.2), -1.0, 1.0)
    x = np.where(hit & (rng.random(n) < 0.2), -1.0, 1.0)
    raw, given = F._given_record(z, x, mm)
    assert raw > 0.01 and abs(given) < 0.2 * raw
    # a joint event that happens only when M read 1: still joint given the record, not removed
    common = hit & (rng.random(n) < 0.1)
    zj, xj = np.where(common, -1.0, 1.0), np.where(common, -1.0, 1.0)
    rawj, givenj = F._given_record(zj, xj, mm)
    assert rawj > 0.05 and givenj > 0.8 * rawj
    # unrelated to the record: nothing removed
    z2 = np.where(rng.random(n) < 0.1, -1.0, 1.0)
    raw2, given2 = F._given_record(z2, z2 * np.where(rng.random(n) < 0.1, -1.0, 1.0), mm)
    assert math.isclose(raw2, given2, rel_tol=0.05)
    mem = F._record_memory([rng.integers(0, 2, (50000, 6))])
    assert abs(mem["first"][0]) < 4 * mem["first"][1] and abs(mem["second"][0]) < 4 * mem["second"][1]
    stuck = rng.integers(0, 2, (50000, 6))
    stuck[:2000] = 1  # 4% of shots read 1 throughout: a leaked M
    mem = F._record_memory([stuck])
    assert mem["first"][0] > 5 * mem["first"][1] and mem["second"][0] > 5 * mem["second"][1]


def test_stuck_split():
    rng = np.random.default_rng(5)
    n = 60000
    mm = rng.integers(0, 2, (n, 8))
    leak = rng.random(n) < 0.01
    mm[leak] = 1
    joint = leak & (rng.random(n) < 0.3)  # joint flips only in leaked shots
    z, x = np.where(joint, -1.0, 1.0), np.where(joint, -1.0, 1.0)
    share, iid, cov_stuck, cov_rest = F._stuck_split(z, x, mm)
    assert share > iid + 0.005 and cov_stuck > 10 * max(cov_rest, 1e-4)
    assert abs(F._longest_run_iid(8, 0.5, 6) - 0.0322) < 0.001  # P(longest run of 1s >= 6 of 8 fair bits)
