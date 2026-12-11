"""Run 8 (docs/kalai/run-8.md): the four families, their circuits, the sign theorem's premise and the analysis on the
stim model."""

import math
import re

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F

ROUNDS = (1, 2, 4)
COPIES = 8  # a multiple of 2^(k-1): the copies run through every pattern of every k
PLAN = F.plan_factorial(ROUNDS, COPIES)


def test_plan_counts_names_and_order():
    kinds = [s.variant for s in PLAN]
    assert kinds.count("spam") == 2 * COPIES and kinds.count("bellp-mediated") == 5
    for v in F.FACTORIAL:
        assert kinds.count(v) == COPIES * len(ROUNDS) * 2
    assert len(PLAN) == 2 * COPIES + 5 + 4 * COPIES * len(ROUNDS) * 2
    assert all(F.setting_from_name(s.name) == s for s in PLAN)
    assert [s.name for s in F.plan_factorial(ROUNDS, COPIES)] == [s.name for s in PLAN]  # seeded
    assert [s.name for s in PLAN] != [s.name for s in F.plan_factorial(ROUNDS, COPIES, seed=None)]


@pytest.mark.parametrize("kwargs, match", [
    ({"preps": ((0, 0), (1, 0))}, "A=|0>"),
    ({"preps": ((0, 0),)}, "A=|0>"),
    ({"copies": 3}, "copies"),
    ({"copies": 12}, "multiple"),
    ({"rounds": (2,)}, "round counts"),
])
def test_plan_rejects(kwargs, match):
    args = {"rounds": ROUNDS, "copies": COPIES, **kwargs}
    with pytest.raises(ValueError, match=match):
        F.plan_factorial(**args)


def test_name_needs_a_copy_number():
    with pytest.raises(ValueError):
        F.setting_from_name("fdnc-fx-gate-k2-0+")


def test_patterns():
    for v, has_m, has_e in (("fx-gate-mid", 0, 0), ("fx-mid", 0, 1), ("fx-gate", 1, 0), ("fx-idle", 1, 1)):
        s = F.Setting(v, 6, 0, 0, instance=3)
        assert len(s.m_pattern) == 6 * has_m and len(s.e_pattern) == 6 * has_e, v
    for k in (1, 2, 4, 6):
        n = 2 ** (k - 1)
        every = sorted((0, *((v >> j) & 1 for j in range(k - 1))) for v in range(n))
        for sa, sb in A0:
            idle = [F.Setting("fx-idle", k, sa, sb, instance=t) for t in range(2 * n)]
            pats = [s.m_pattern for s in idle]
            # the copies run through every pattern of M's state equally often (M starts in |0>): the covariance
            # between copies is that of independent fair bits, not of a sample of them
            assert sorted(pats[:n]) == sorted(pats[n:]) == every
            for t, s in enumerate(idle):  # M's state shared by fx-gate and fx-idle
                assert F.Setting("fx-gate", k, sa, sb, instance=t).m_pattern == s.m_pattern
                # without the CX B's echo is fixed, the same in every copy: not tied to M's state
                assert s.e_pattern == F.Setting("fx-mid", k, sa, sb, instance=t).e_pattern == \
                    tuple(i % 2 for i in range(k))


def test_round_ops():
    a, m, b = TRIPLE
    base = F.build_ops(F.Setting("mediated-barrier", 3, 0, 1), TRIPLE)
    assert F.build_ops(F.Setting("fx-gate-mid", 3, 0, 1, instance=2), TRIPLE) == base  # the 7c copies themselves
    for v in F.FACTORIAL:
        s = F.Setting(v, 3, 0, 1, instance=2)
        ops = F.build_ops(s, TRIPLE)
        mp, ep = s.m_pattern, s.e_pattern
        assert sum(op[0] == "cx" for op in ops) == (6 if s.gates else 0)
        assert sum(op[0] == "mid" for op in ops) == (3 if s.mid_measured else 0)
        waits = [op for op in ops if op[0] == "wait"]
        assert all(op[2:] == (a, m, b) for op in waits)  # all three wait, not M alone behind barriers
        assert sorted(op[1] for op in waits) == sorted(([] if s.gates else [F.GATE_FILL] * 3)
                                                       + ([] if s.mid_measured else [F.MEAS_CYCLES] * 3))
        m_x = [i for i, op in enumerate(ops) if op == ("x", m)]
        assert len(m_x) == (0 if s.mid_measured else sum(mp[i] != (mp[i - 1] if i else 0) for i in range(3)))
        assert all(ops[i + 1] == ("barrier", a, m, b) for i in m_x)  # a pulse of its own, not merged into the CX
        b_x = [i for i, op in enumerate(ops) if op == ("x", b)][1:]  # B's preparation in |-> is one X
        assert len(b_x) == (0 if s.gates else sum(ep))  # without CX: B's fixed echo, rounds 2, 4, ...
        assert all(ops[i - 1] == ("wait", F.GATE_FILL, a, m, b) for i in b_x)  # after its wait, as CZ(M,B) would
        assert ops[-2:] == [("mz", a, s.n_mid), ("mx", b, s.n_mid + 1)]
        assert s.n_clbits == s.n_mid + 2
        assert F.circuit(s, TRIPLE).count_ops().get("delay", 0) == 3 * len(waits)


def test_echo_count():
    mm = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    # echoes come in rounds 2.. from the previous outcome; window i's sign flips with every later echo
    # [0,0,0]: no echo -> +3; [1,0,0]: echo in round 2 -> windows: -1, +1, +1 -> +1; [0,1,0]: echo in round 3 -> -1,-1,+1
    # [1,1,1]: echoes in rounds 2, 3 -> window 1: +1 (two), window 2: -1, window 3: +1 -> +1
    assert F._echo_count(mm).tolist() == [3, 1, -1, 1]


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
    assert res.metrics["verdict"] == "SOURCE: idle (each at least 3 sigma)", res.metrics["verdict"]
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
    assert abs(F._longest_run_iid(8, 0.5, 6) - 8 / 256) < 1e-12  # 8 of the 256 records of 8 fair bits


def _joint_only_in(families, monkeypatch):
    """The model's joint part only in the given families (build_ops patched where noise.simulate uses it)."""
    import qlab.fdnc.noise as N

    real = N.build_ops

    def ops(s, triple):
        out = real(s, triple)
        return out if s.variant in families else [op for op in out if op[0] != "joint"]

    monkeypatch.setattr(N, "build_ops", ops)


@pytest.mark.parametrize("families, source", [
    (("fx-gate-mid", "fx-gate"), "gates"),
    (("fx-gate-mid",), "together"),
    (("fx-gate-mid", "fx-mid"), "measurement"),
])
def test_decomposition_names_the_part(families, source, monkeypatch):
    _joint_only_in(families, monkeypatch)
    res = _run(F.Noise(p2=0.01, p1=0.001, readout=0.02, prep=0.005, idle=0.005, joint=0.02), shots=8000)
    assert res.metrics["verdict"] == f"SOURCE: {source} (each at least 3 sigma)", res.metrics["verdict"]


def _net(echo: np.ndarray) -> np.ndarray:
    after = np.cumsum(echo[:, ::-1], axis=1)[:, ::-1] - echo
    return (1 - 2 * (after % 2)).sum(axis=1)


def _synthetic(plan, shots, seed, eps=0.0, phi_deg=0.0, psi_deg=0.0, joint=None, drift=0.0, burst=(), pa=0.004,
               pb=0.01, phi_wait_deg=None):
    """Outcomes of a run 8 plan drawn from a model, not from stim (stim has no faults that depend on a state):
    - A and B flip apart every round (pa, pb);
    - eps: A flips in every round in which M is in |0>; B's phase turns by phi per window, and by +-psi with M's
      state (as a ZZ coupling would), each window's turn reversed by every later echo of B. With phi: a common cause
      through B's echo, which is M's state where CX(M,B) ties them (fx-gate-mid per shot, fx-gate by m_pattern) and
      fixed where there is no CX; with psi: a common cause through M's state itself, in every family. No joint
      event. phi_wait: B's turn per window where M waits instead of being measured (default phi);
    - joint: family -> probability per round that A and B flip together; burst: families whose joint flips come in
      runs of consecutive shots;
    - drift: half of the fx-gate-mid circuits get an error rate (A and B apart) growing with k."""
    rng = np.random.default_rng(seed)
    joint = joint or {}
    psi = np.radians(psi_deg)
    out = []
    for s in plan:
        n = shots
        if s.variant == "spam":
            b = np.tile(np.array([0, s.sb, s.sb], np.uint8), (n, 1))
            out.append(b ^ (rng.random((n, 3)) < 0.02).astype(np.uint8))
            continue
        if s.variant.startswith("bell"):
            out.append(rng.integers(0, 2, (n, s.n_clbits)).astype(np.uint8))
            continue
        k = s.rounds
        rec = rng.integers(0, 2, (n, k))
        meas = np.zeros((n, k), int)
        meas[:, 1:] = rec[:, :-1]
        mstate = meas if s.mid_measured else np.tile(np.array(s.m_pattern), (n, 1))
        echo = mstate if s.gates else np.tile(np.array(s.e_pattern), (n, 1))
        phi = np.radians(phi_deg if s.mid_measured or phi_wait_deg is None else phi_wait_deg)
        flip_a = rng.random(n) < 1 - (1 - eps) ** (1 - mstate).sum(axis=1)
        sign = 1 - 2 * ((np.cumsum(echo[:, ::-1], axis=1)[:, ::-1] - echo) % 2)
        flip_b = rng.random(n) >= (1 + np.cos((sign * (phi + psi * (1 - 2 * mstate))).sum(axis=1))) / 2
        flip_a ^= rng.random(n) < (1 - (1 - 2 * pa) ** k) / 2
        flip_b ^= rng.random(n) < (1 - (1 - 2 * pb) ** k) / 2
        j = joint.get(s.variant, 0.0)
        if s.variant in burst:
            on = np.repeat(rng.random(n // 64 + 1) < 0.02, 64)[:n]
            both = on & (rng.random(n) < 1 - (1 - 25 * j) ** k)
        else:
            both = rng.random(n) < 1 - (1 - j) ** k
        if drift and s.variant == "fx-gate-mid":
            r = drift * k * (rng.random() < 0.5)
            flip_a ^= rng.random(n) < r
            flip_b ^= rng.random(n) < r
        a_bit = (flip_a ^ both).astype(np.uint8)
        b_bit = (flip_b ^ both).astype(np.uint8) ^ np.uint8(s.sb)
        out.append(np.hstack(([rec.astype(np.uint8)] if s.mid_measured else []) + [a_bit[:, None], b_bit[:, None]]))
    return out


@pytest.mark.parametrize("path", [{"phi_deg": 30}, {"psi_deg": 20}], ids=["through-b-echo", "through-m-state"])
def test_common_cause_is_not_together(path):
    """A depends on M's state, B's phase on its echo (the review's toy) or on M's state itself; no joint event. The
    echo goes with M's state only where CX(M,B) ties them, and the copies run through every pattern of M's state:
    M measured (per shot) and M waiting (per copy) see the same covariance, and nothing lands in 'together'."""
    plan = F.plan_factorial((1, 2, 4), 8)
    res = F.analyze(plan, _synthetic(plan, 16384, 1, eps=0.01, **path), (4, 2, 5), window=4096)
    m = res.metrics
    for full, waits in (("fx-gate-mid", "fx-gate"), ("fx-mid", "fx-idle")):
        assert abs(m[full]["lam"] - m[waits]["lam"]) < 3 * math.hypot(m[full]["lam_se"], m[waits]["lam_se"])
    assert abs(m["fx-gate-mid"]["lam"]) > 3 * m["fx-gate-mid"]["lam_se"]  # the common cause is there
    assert abs(m["parts"]["together"]["sigma"]) < 2
    assert "together" not in m["verdict"], m["verdict"]


@pytest.mark.parametrize("phi_wait", [None, 24.0, 15.0], ids=["same-turn", "waiting-turns-less", "fake-together"])
def test_b_turn_and_the_echo_path_into_together(phi_wait):
    """B's turn per round is read off x_B against B's net count of unrefocused windows, in the full round (per shot,
    from M's record) and with M waiting (per copy, from its pattern). The echo common cause grows with that turn: if
    it differs with M measured and waiting, the common cause does not cancel in 'together', and the printed estimate
    c (1 - ratio^2) accounts for what lands there. At 30 against 15 degrees the verdict names 'together' with no joint
    event in the model, and the plan's rule says it is not separated from the echo path."""
    plan = F.plan_factorial((1, 2, 4), 8)
    res = F.analyze(plan, _synthetic(plan, 16384, 3, eps=0.01, phi_deg=30, phi_wait_deg=phi_wait), (4, 2, 5),
                    window=4096)
    turn, together = res.metrics["b_turn"], res.metrics["parts"]["together"]
    assert abs(turn["measured"] - 30) < 0.2 and abs(turn["waiting"] - (phi_wait or 30)) < 0.2, turn
    assert any(line.startswith("  B's turn per round: CX + M measured 30.") for line in res.lines)
    if phi_wait is None:
        assert abs(turn["leak"]) < 3 * turn["leak_se"] + 1e-5
        assert abs(together["sigma"]) < 2
    else:
        assert together["value"] > 0 and turn["leak"] > 10 * turn["leak_se"], (together, turn)
        assert abs(turn["together_less_leak_sigma"]) < 2, turn
    if phi_wait == 15.0:
        assert res.metrics["verdict"].startswith("SOURCE: together"), res.metrics["verdict"]
        assert turn["reading"] == "'together' is not separated from the echo common cause at different B turns"
    else:
        assert turn["reading"] == "the rule is not applied: the verdict does not name 'together' as a source", turn


ALL = dict.fromkeys(F.FACTORIAL, 0.003)


@pytest.mark.parametrize("copies, shots, kwargs, verdict", [
    (8, 16384, {}, r"NOT REPLICATED: lam of the full round is [+-]\d\.\d sigma \(needs >= 3\): there is nothing to "
                   r"decompose"),
    (8, 16384, {"joint": {"fx-gate-mid": 0.004, "fx-mid": 0.004, "fx-gate": 0.004}},
     r"SOURCE: measurement \+ gates \(each at least 3 sigma\); below zero at 3 sigma: together"),
    (8, 16384, {"joint": {"fx-gate-mid": 0.00015, "fx-mid": 0.000075, "fx-gate": 0.000075, "fx-idle": 0.0000375}},
     r"NOT LOCALISED: no part of lam reaches 3 sigma"),
    (16, 8192, {"joint": ALL, "drift": 0.01},
     r"NO VERDICT: identical copies \(CX \+ M measured\) drift together between circuits .*"),
    (8, 16384, {"joint": ALL, "burst": ("fx-idle",)},
     r"NO VERDICT on the decomposition: idle, measurement, gates, together withheld \(above\)"),
    (8, 16384, {"joint": ALL, "burst": ("fx-gate-mid",)},
     r"NO VERDICT: the full round \(CX \+ M measured\) is blocked or has no fit: outcomes correlate across "
     r"consecutive shots .*"),
], ids=["none", "negative-part", "spread-thin", "drift", "burst-idle", "burst-full-round"])
def test_verdict_branches(copies, shots, kwargs, verdict):
    plan = F.plan_factorial((1, 2, 4), copies)
    res = F.analyze(plan, _synthetic(plan, shots, 1, **kwargs), (4, 2, 5), window=4096)
    assert re.fullmatch(verdict, res.metrics["verdict"]), res.metrics["verdict"]


def test_record_model_echo_columns_only_where_the_record_is_the_echo():
    mm = np.random.default_rng(1).integers(0, 2, (500, 4)).astype(float)
    assert F._record_design(mm, echo=False).shape[1] == 1 + 4 + 3
    assert F._record_design(mm).shape[1] > 1 + 4 + 3


def test_from_run_use_rounds_on_a_factorial_run(tmp_path, monkeypatch, capsys):
    """Rule 4 of the plan: if a family decays at the longest k, --from-run ... --use-rounds drops it."""
    from collections import Counter

    from qlab import cli
    from qlab import experiments as X
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2, 3], preps=((0, 0), (0, 1)), phase_bell=True, factorial=4)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = []
    for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 3000, seed=2):
        raw = (b[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
        strings.append([raw[i:i + b.shape[1]] for i in range(0, len(raw), b.shape[1])])
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,2"]) == 0
    out = capsys.readouterr().out
    assert "k=2:" in out and "k=3" not in out
    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,4"]) == 2
    assert "this run has k in [1, 2, 3]" in capsys.readouterr().err
