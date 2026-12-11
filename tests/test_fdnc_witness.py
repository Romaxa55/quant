import itertools
import math

import numpy as np
import pytest
from fdnc_support import TRIPLE, TUNA_LIKE

from qlab import fdnc as F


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
