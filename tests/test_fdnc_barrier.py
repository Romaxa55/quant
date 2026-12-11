import math

import numpy as np
import pytest
from fdnc_support import A0, MID_BARRIER_PLAN, RUNS, TRIPLE, TUNA_LIKE, _extra_b_flips

from qlab import experiments as X
from qlab import fdnc as F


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
