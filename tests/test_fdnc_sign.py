import math

import numpy as np
import pytest

from qlab import fdnc as F

# ---------------------------------------------------------------- sign theorem and growth shape

@pytest.mark.parametrize("variant,preps", [("mediated", F.SIGNS), ("mediated-barrier", F.SIGNS),
                                           ("mid-only", ((0, 0), (0, 1)))])
def test_no_one_sided_fault_reaches_the_other_outcome(variant, preps):
    for k in (1, 2):
        for sa, sb in preps:
            assert F.one_sided_faults(F.Setting(variant, k, sa, sb), (4, 2, 5)) == []


@pytest.mark.parametrize("block,who,obs", [
    ([("h", 5), ("cx", 4, 5), ("h", 5)], 4, 1),  # CZ(A,B): X_B becomes Z_A X_B, a fault on A flips x_B
    ([("h", 5), ("cx", 5, 4), ("h", 5)], 5, 0),  # Z_A becomes X_B Z_A, a fault on B flips z_A
    ([("h", 5), ("cx", 2, 5), ("h", 5)], 2, 1),  # CZ(M,B) with M in |0>: X_B becomes Z_M X_B
])
def test_one_sided_faults_catch_a_coupling(block, who, obs):
    import ast

    a, m, b = T = (4, 2, 5)
    s = F.Setting("mediated-barrier", 1, 0, 0)
    ops = F.build_ops(s, T)
    i = ops.index(("barrier", a, m, b))
    bad = F.one_sided_faults(s, T, ops=[*ops[: i + 1], *block, *ops[i + 1:]])
    assert bad and all(f" on {who} before" in v and obs in ast.literal_eval(v.split("flips ")[1]) for v in bad), bad
    if who == m:  # the prep's H on B and the inserted one are merged by stim; the point between them is tried too
        assert "X on 2 before H 5 flips [1]" in bad


def test_one_sided_faults_need_target_b():
    with pytest.raises(ValueError, match="target is B"):
        F.one_sided_faults(F.Setting("direct", 1), (4, 2, 5))


@pytest.mark.parametrize("p10,p01,p11", [(0.1, 0, 0), (0, 0.1, 0), (0.05, 0.05, 0), (0.02, 0.03, 0.006),
                                         (0, 0, 0.01), (0.1, 0.2, 0.02), (0.3, 0.1, 0.0)])
def test_location_term_is_the_exact_log_ratio_with_the_sign_of_the_covariance(p10, p01, p11):
    p00 = 1 - p10 - p01 - p11
    zx, z, x = p00 + p11 - p10 - p01, p00 + p01 - p10 - p11, p00 + p10 - p01 - p11
    term = F.location_term(p10, p01, p11)
    assert term == pytest.approx(math.log(zx / (z * x)), abs=1e-15)
    c = p11 - (p10 + p11) * (p01 + p11)
    assert np.sign(term) == np.sign(c) or abs(term) < 1e-15 and c == 0


def test_location_term_rejects_impossible_inputs():
    for args in ((-0.01, 0, 0), (0.3, 0.2, 0), (0, 0, 0.5)):
        with pytest.raises(ValueError):
            F.location_term(*args)


def _sign_model(s, seed, extra=None):
    """Random Pauli channels on A, M, B, A-M and M-B (never on A and B together), random readout and preparation;
    `extra(circuit)` after every CX(M,B), i.e. once per round."""
    import stim

    a, m, b = T = (4, 2, 5)
    r = np.random.default_rng(seed)
    c = stim.Circuit()
    c.append("X_ERROR", list(T), 0.01)
    for inst in F.to_stim(F.build_ops(s, T), F.Noise(), T):
        for group in inst.target_groups():
            q = [t.value for t in group]
            if inst.name == "M":
                c.append("M", group, float(r.uniform(0, 0.03)))
            else:
                c.append(stim.CircuitInstruction(inst.name, group, inst.gate_args_copy()))
            if inst.name == "CX":
                c.append("PAULI_CHANNEL_2", q, list(r.dirichlet(np.ones(16))[1:] * r.uniform(0, 0.06)))
                if extra and q == [m, b]:
                    extra(c)
            if inst.name in ("H", "X", "CX", "M"):
                for t in T:
                    c.append("PAULI_CHANNEL_1", [t], list(r.dirichlet(np.ones(4))[1:] * r.uniform(0, 0.02)))
    return c


def _sign_ys(extra=None, shots=1 << 18, ks=(1, 2, 4)):
    out = {}
    for k in ks:
        parts = []
        for j, (sa, sb) in enumerate(F.SIGNS):
            s = F.Setting("mediated-barrier", k, sa, sb)
            c = _sign_model(s, 100 * k + j, extra)
            parts.append(F._zx(s, c.compile_sampler(seed=100 * k + j).sample(shots // 4), "B"))
        g = F._stats(parts, 4096)
        out[k] = (-math.log1p(-g.lam), g.lam_se / (1 - g.lam))
    return out


def test_sign_theorem_on_random_local_pauli_noise():
    for k, (y, se) in _sign_ys().items():
        assert abs(y) < 4 * se, (k, y, se)  # exactly 0 in expectation, however strong


@pytest.mark.parametrize("kind", ["exclusive", "joint"])
def test_a_location_on_a_and_b_adds_its_term_every_round(kind):
    import stim

    a, b = 4, 5
    if kind == "joint":
        def extra(c):
            c.append("CORRELATED_ERROR", [stim.target_x(a), stim.target_z(b)], 0.004)
        term = F.location_term(0, 0, 0.004)
    else:
        def extra(c):
            c.append("CORRELATED_ERROR", [stim.target_x(a)], 0.05)
            c.append("ELSE_CORRELATED_ERROR", [stim.target_z(b)], 0.05)
        term = F.location_term(0.05, 0.95 * 0.05, 0)
    assert (term > 0) == (kind == "joint")
    for k, (y, se) in _sign_ys(extra).items():
        assert abs(y - k * term) < 4 * se, (k, y, k * term, se)
