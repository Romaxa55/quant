import math

import numpy as np
import pytest
from fdnc_support import RUNS, TRIPLE, TUNA_LIKE

from qlab import fdnc as F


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
