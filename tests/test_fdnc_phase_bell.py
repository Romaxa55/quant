import math

import numpy as np
import pytest
from fdnc_support import A0, MID_BARRIER_PLAN, TRIPLE, TUNA_LIKE

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import make_target


def test_phase_robust_bound_is_printed_rounded_down(monkeypatch):
    from qlab.fdnc import (
        checks,  # _phase_bell_check looks the name up in its own module
    )

    monkeypatch.setattr(checks, "bell_fidelity_any_phase", lambda e: (0.9, 0.81396, 10.0))
    sets = F.plan((1, 2), preps=A0, phase_bell=True)
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 4096, seed=3), TRIPLE)
    assert sum("= 0.900, >= 0.813 (95%)" in line for line in res.lines) == 2


def test_fidelity_with_the_closest_phase():
    th = math.radians(98)
    e = {"ZZ": (0.8, 0.003), "XX": (0.8 * math.cos(th), 0.003), "YY": (-0.8 * math.cos(th), 0.003),
         "XY": (0.8 * math.sin(th), 0.003), "YX": (0.8 * math.sin(th), 0.003)}
    f, f_lo, theta = F.bell_fidelity_any_phase(e)
    assert f == pytest.approx(0.85, abs=1e-6) and theta == pytest.approx(98, abs=0.01)
    assert 0.5 < f_lo < f - 0.003
    assert (e["XX"][0] + e["ZZ"][0]) / 2 < 0.5  # the Phi+ bound alone misses this entangled pair
    mixed = {"ZZ": (1.0, 0.003), **{bs: (0.004, 0.003) for bs in ("XX", "YY", "XY", "YX")}}
    f, f_lo, _ = F.bell_fidelity_any_phase(mixed)  # classical correlation plus noise: never shown entangled
    assert f > 0.5 and f_lo <= 0.5


def test_phase_robust_bound_takes_the_larger_component_error():
    # u = <XX> - <YY> is sharp here, v = <XY> + <YX> is not: the margin must use v's error
    e = {"ZZ": (0.0, 0.001), "XX": (0.95, 0.001), "YY": (-0.95, 0.001), "XY": (0.0, 0.003), "YX": (0.0, 0.003)}
    f, f_lo, _ = F.bell_fidelity_any_phase(e)
    assert f == pytest.approx(0.725)
    assert f_lo == pytest.approx((1 - F.Z95 * 0.001) / 4 + (1.9 - F.RAYLEIGH_975 * math.sqrt(2 * 0.003 ** 2)) / 4)


@pytest.mark.parametrize("zz", [1.0, 0.999, 0.9])
def test_phase_robust_bound_keeps_its_level_on_separable_states(zz):
    """(1 + ZZ)/4 + r/4 with r = 0 is at most 1/2; theta fitted to noise must not push it over in > 2.5%."""
    n, reps = 131_072, 4_000
    rng = np.random.default_rng(1)
    truth = {"ZZ": zz, "XX": 0.0, "YY": 0.0, "XY": 0.0, "YX": 0.0}
    hits = 0
    for _ in range(reps):
        e = {}
        for bs, mean in truth.items():
            m = 1 - 2 * rng.binomial(n, (1 - mean) / 2) / n
            e[bs] = (m, math.sqrt(max(1 - m * m, 1e-12) / n))
        hits += F.bell_fidelity_any_phase(e)[1] > 0.5
    assert hits / reps < 0.025 + 3 * math.sqrt(0.025 * 0.975 / reps)


def test_witness_circuits_never_get_the_phase_bell_barrier():
    a, m, b = TRIPLE
    for s in F.plan((1, 2, 4)) + F.plan((1, 2, 4), preps=((0, 0), (0, 1)), phase_bell=True) + MID_BARRIER_PLAN:
        if s.variant == "mediated":
            ops = F.build_ops(s, TRIPLE)
            assert all(ops[i + 1][0] == "mid" for i, op in enumerate(ops) if op == ("cx", m, b))


def test_phase_robust_bell_and_preparations_on_ideal_simulator():
    exp = X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True)
    ex = make_target("ideal", seed=3).run(exp.circuits, 1_500, memory=True, transpile_options=exp.transpile)
    report = exp.analyze(ex)
    for name in ("mediated", "direct"):
        bell = report.metrics[f"bellp-{name}"]
        # <XY> and <YX> of the mediated pair need the Z_A^m correction too, or the fidelity falls to ~3/4
        assert bell["fidelity"] == pytest.approx(1, abs=1e-3) and bell["entangled"]
        assert bell["phase_deg"] == pytest.approx(0, abs=3)
        for g in report.metrics[name]["groups"].values():
            assert g["z"] == 1 and g["x"] == 1
    assert report.metrics["preparations"] == ["0+", "0-"]
    assert set(report.metrics["mediated"]["per_preparation"]) == {"0+", "0-"}
    assert exp.meta["preps"] == ["0+", "0-"] and "bell" in exp.meta


def test_phase_robust_plan_on_the_noise_model():
    sets = F.plan((1, 2, 4), preps=A0, phase_bell=True)
    res = F.analyze(sets, F.simulate(sets, TRIPLE, TUNA_LIKE, 60_000, seed=11), TRIPLE)
    assert res.metrics["bellp-mediated"]["entangled"] and res.metrics["bellp-direct"]["entangled"]
    assert any(line.startswith("Preparations: 0+, 0- only") for line in res.lines)
    assert any(line.startswith("Not detected") for line in res.lines)
    noise = F.Noise(**{**TUNA_LIKE.__dict__, "joint": 0.03})
    res = F.analyze(sets, F.simulate(sets, TRIPLE, noise, 60_000, seed=5), TRIPLE)
    med = res.metrics["mediated"]
    assert med["lam"] == pytest.approx(0.03, abs=4 * med["lam_se"])
    assert any(line.startswith("EXCESS") for line in res.lines)
