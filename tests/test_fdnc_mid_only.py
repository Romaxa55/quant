import itertools
import math

import numpy as np
import pytest
from fdnc_support import A0, RUNS, TRIPLE, TUNA_LIKE, _extra_b_flips

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import make_target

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
