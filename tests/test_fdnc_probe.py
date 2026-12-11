import math

import numpy as np
import pytest
from fdnc_support import A0, RUNS, TRIPLE

import qlab.fdnc.schemas as S
from qlab import fdnc as F
from qlab.fdnc import twirl as T

PROBE_PLAN = F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ", probe=8, probe_rounds=(4,))


def test_a_probe_differs_from_its_instance_only_in_a_s_window_pauli(monkeypatch):
    monkeypatch.setattr(S, "_paulis", lambda on: [("pauli", q, p) for q, p in on.items()])  # keep I: align by place
    for k in (1, 2, 4, 8):
        for sa, sb in A0:
            for t in range(40):  # 320 pairs
                probe = S.build_ops(F.Setting("probe", k, sa, sb, instance=t), (4, 2, 5))
                twin = S.build_ops(F.Setting("twirled", k, sa, sb, instance=t, window_a="IZ"), (4, 2, 5))
                diff = [(p, q) for p, q in zip(probe, twin, strict=True) if p != q]
                assert len(diff) == 2 * k  # before and after each of M's measurement windows
                assert all(p[1] == q[1] == 4 and p[2] == {"I": "X", "Z": "Y"}[q[2]] for p, q in diff)


def test_probe_plan_names_and_refusals():
    probes = [s for s in PROBE_PLAN if s.variant == "probe"]
    assert len(probes) == 8 * 2 and {s.rounds for s in probes} == {4}
    assert all(F.setting_from_name(s.name) == s for s in PROBE_PLAN)
    assert F.Setting("probe", 4, 0, 1, instance=3).name == "fdnc-probe-k4-0--t3"
    assert F.Setting("probe", 4, 0, 1, instance=3).twirl_seed == "fdnc-twirl:fdnc-twirled-k4-0--t3-iz"
    assert len(PROBE_PLAN) == len(F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ")) + 16
    assert F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ", probe=0) == \
        F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ")  # no probes: the same plan, same order
    with pytest.raises(ValueError, match="window_a='IZ'"):
        F.plan_twirl((1, 2, 4), 8, 4, preps=A0, probe=8, probe_rounds=(4,))
    with pytest.raises(ValueError, match="A=|0>"):
        F.plan_twirl((1, 2, 4), 8, 4, preps=((1, 0), (0, 0)), window_a="IZ", probe=8, probe_rounds=(4,))
    with pytest.raises(ValueError, match="must be among"):
        F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ", probe=8, probe_rounds=(8,))
    with pytest.raises(ValueError, match="from 2 to"):
        F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ", probe=9, probe_rounds=(4,))
    with pytest.raises(ValueError, match="without probes"):
        F.plan_twirl((1, 2, 4), 8, 4, preps=A0, window_a="IZ", probe_rounds=(4,))
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-probe-k4-0+")


def test_probe_circuits_are_the_ideal_witness():
    for s, arr in zip(PROBE_PLAN, F.simulate(PROBE_PLAN, TRIPLE, F.Noise(), 64, seed=1), strict=True):
        if s.variant == "probe":
            z, x = F.witness._zx(s, arr, "B")
            assert (z == 1).all() and (x == 1).all()


def test_chain_limits_and_monte_carlo():
    assert F.excess_windows(0, 0, 4) == pytest.approx(4)
    assert F.ratio_slope(0, 0.1, 4) == pytest.approx(0)
    assert F.ratio_slope(0.02, 0, 1) == pytest.approx(4 * 0.02 * 0.98 / (1 - 2 * 0.02))
    rng = np.random.default_rng(7)
    q, g, n = 0.02, 0.12, 400_000
    for k in (2, 4):
        s = np.zeros(n, bool)
        sp, ones = np.zeros(n, bool), np.zeros(n)
        for _ in range(k):
            f = rng.random(n) < q
            s ^= f
            sp ^= f
            ones += (~sp).astype(float) - s.astype(float)
            dec = rng.random(n) < g
            sp |= ~sp & dec
            s &= ~(s & dec)
        assert ones.mean() == pytest.approx(F.excess_windows(q, g, k), abs=0.01)
        assert s.mean() == pytest.approx(F.flipped(q, g, k)[1], abs=0.002)


def _synthetic(plan, q, g, dp, shots, seed, pb=0.012, ro=0.01):
    """Bits whose z_A and x_B follow the chain of A's flips, B flipping dp more in each window A spends in |1>;
    the Bell circuits from stim. Only the columns the analysis reads are filled in."""
    rng = np.random.default_rng(seed)
    bell = F.simulate(plan, TRIPLE, F.Noise(), shots, seed=seed)
    out = []
    for s, arr in zip(plan, bell, strict=True):
        if s.variant.startswith("bell"):
            out.append(arr)
            continue
        flip, xf = np.zeros(shots, bool), np.zeros(shots, bool)
        for _ in range(s.rounds):
            flip ^= rng.random(shots) < q
            one = ~flip if s.variant == "probe" else flip  # A in |1> during M's measurement
            xf ^= rng.random(shots) < pb + dp * one
            dec = one & (rng.random(shots) < g)
            flip = flip ^ dec
        bits = np.zeros((shots, s.n_clbits), bool)
        za, xb = (0, 2) if s.variant == "spam" else (s.n_mid, s.n_mid + 1)
        bits[:, za] = (flip ^ (rng.random(shots) < ro)) ^ bool(s.sa)
        bits[:, xb] = (xf ^ (rng.random(shots) < ro)) ^ bool(s.sb)
        if s.variant == "spam":
            bits[:, 1] = (rng.random(shots) < ro) ^ bool(s.sb)
        out.append(bits)
    return out


def test_probe_reading_recovers_dp_and_the_corrected_lam_is_zero():
    plan = F.plan_twirl((1, 2, 4, 8), 16, 4, preps=A0, window_a="IZ", probe=16, probe_rounds=(4,))
    q, g, dp = 0.017, 0.11, 0.005  # the size the form 2 plan worried about; at 20 000 shots it stands out
    res = F.analyze(plan, _synthetic(plan, q, g, dp, 20_000, seed=11), TRIPLE)
    pr = res.metrics["probe"]
    assert pr["q"] == pytest.approx(q, abs=0.003) and pr["g"] == pytest.approx(g, abs=0.03)
    assert pr["dp"] == pytest.approx(dp, abs=3 * pr["dp_se"])
    lam = res.metrics["twirled"]["lam"]
    assert lam > 5 * res.metrics["twirled"]["lam_se"]  # uncorrected: the A-dependent B error looks like lam > 0
    assert abs(pr["lam_corrected"]) < 3 * pr["lam_corrected_se"]  # corrected: back to zero
    assert pr["move"] == pytest.approx(lam, rel=0.25)
    assert any("B's error depends on A's state enough to move lam" in f for f in res.metrics["flags"])
    assert any(line.startswith("NO VERDICT: B's error depends") for line in res.lines)


def test_probe_reading_without_dp_reads_zero_and_blocks_nothing():
    plan = F.plan_twirl((1, 2, 4, 8), 16, 4, preps=A0, window_a="IZ", probe=16, probe_rounds=(4,))
    res = F.analyze(plan, _synthetic(plan, 0.017, 0.11, 0.0, 20_000, seed=12), TRIPLE)
    pr = res.metrics["probe"]
    assert abs(pr["dp"]) < 3 * pr["dp_se"] and pr["dp_se"] < 0.002
    assert not [f for f in res.metrics["flags"] if "B's" in f]
    assert any("lam corrected for dp" in line for line in res.lines)
    assert any("lam(twirled) - G dp" in line or "HINT" in line or "EXCESS" in line for line in res.lines)


def test_a_run_whose_probes_lost_their_instances_gives_no_verdict():
    plan = [s for s in PROBE_PLAN if not (s.variant == "twirled" and s.rounds == 4 and s.instance == 0)]
    plan += [F.Setting("twirled", 4, 0, 0, instance=8, window_a="IZ"), F.Setting("twirled", 4, 0, 1, instance=8,
                                                                              window_a="IZ")]
    res = F.analyze(plan, F.simulate(plan, TRIPLE, F.Noise(), 2000, seed=2), TRIPLE)
    assert any("B's dependence on A's state is not measured" in f for f in res.metrics["flags"])


def test_probes_on_the_command_line(capsys):
    from qlab import cli

    base = ["fdnc", "--triple", "0,1,3", "--rounds", "1,2,4", "--preps", "0+,0-", "--stim", "--phase-robust-bell"]
    assert cli.main(base + ["--probe", "8", "--probe-rounds", "4"]) == 2
    assert "--probe goes with --twirl" in capsys.readouterr().err
    assert cli.main(base + ["--twirl", "8", "--copies", "4", "--twirl-window-a", "IZ", "--probe", "8",
                            "--probe-rounds", "4", "-s", "3000", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "B's error and A's state in M's window" in out and "dp = " in out
    saved = RUNS / "20261211-183209-fdnc_4-2-5-qi_Tuna-9.json"
    assert cli.main(["fdnc", "--from-run", str(saved), "--probe", "8"]) == 2
    assert "--probe and --probe-rounds choose the circuits of a new run" in capsys.readouterr().err


def test_runs_without_probes_read_as_before():
    saved = RUNS / "20261211-183209-fdnc_4-2-5-qi_Tuna-9.json"
    settings, bits, triple, _ = F.load_run(saved)
    res = F.analyze(settings, bits, triple, 4096)
    assert "probe" not in res.metrics and not any("dp" in line for line in res.lines)
    assert math.isfinite(res.metrics["lam_sigma"])
    assert T.MOVE_MAX == 2.0


def test_transpiled_probes_keep_every_pauli_between_their_barriers():
    from fdnc_support import tuna9
    from qiskit.transpiler import generate_preset_pass_manager
    from test_fdnc_twirl import _segment_operator, _segments

    pm = generate_preset_pass_manager(backend=tuna9(), seed_transpiler=7, **F.transpile_options(TRIPLE))
    probes = [F.Setting("probe", k, sa, sb, instance=t) for k in (1, 2) for sa, sb in A0 for t in range(3)]
    for s in probes:
        qc = F.circuit(s, TRIPLE)
        isa = pm.run(qc)
        mine, theirs = _segments(qc), _segments(isa)
        assert len(mine) == len(theirs), s.name
        for x, y in zip(mine, theirs, strict=True):
            if any(i.operation.name == "measure" for i in x + y):
                continue
            assert _segment_operator(qc, x, list(TRIPLE)).equiv(_segment_operator(isa, y, list(TRIPLE))), s.name
