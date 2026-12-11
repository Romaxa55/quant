"""Numerical check of the sign theorem for the mediated FDNC witness (docs/kalai/sign-theorem.md, "Теорема о знаке").

uv run python scripts/fdnc_sign_check.py

Seeds are fixed; stim's random stream depends on the machine's SIMD width, so another machine gives other
numbers within the errors.
"""

import math

import numpy as np
import stim

from qlab import fdnc as F

T = A, M, B = (4, 2, 5)
KS = (1, 2, 4, 8)
SHOTS = 1 << 20


def noisy(s, seed, extra=None):
    """Random Pauli channels on A, M, B, A-M and M-B (never on A and B together), random readout and preparation;
    `extra(circuit)` after every CX(M,B), i.e. once per round."""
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
                if extra and q == [M, B]:
                    extra(c)
            if inst.name in ("H", "X", "CX", "M"):
                for t in T:
                    c.append("PAULI_CHANNEL_1", [t], list(r.dirichlet(np.ones(4))[1:] * r.uniform(0, 0.02)))
    return c


def y_of(parts):
    g = F._stats(parts, 4096)
    if F._decayed(g):
        return float("nan"), float("nan"), g.zx
    return -math.log1p(-g.lam), g.lam_se / (1 - g.lam), g.zx


def witness_ys(extra=None):
    out = {}
    for k in KS:
        parts = []
        for j, (sa, sb) in enumerate(F.SIGNS):
            s = F.Setting("mediated-barrier", k, sa, sb)
            bits = noisy(s, 100 * k + j, extra).compile_sampler(seed=100 * k + j).sample(SHOTS // 4)
            parts.append(F._zx(s, bits, "B"))
        out[k] = y_of(parts)
    return out


def mixed_ys(p=0.06):
    """Half the shots from a noiseless chip, half with DEPOLARIZE2(p) after every CX; shuffled together."""
    r = np.random.default_rng(0)
    out = {}
    for k in KS:
        parts = []
        for j, (sa, sb) in enumerate(F.SIGNS):
            s = F.Setting("mediated-barrier", k, sa, sb)
            ops = F.build_ops(s, T)
            n = SHOTS // 8
            quiet = F.to_stim(ops, F.Noise(), T).compile_sampler(seed=100 * k + j).sample(n)
            loud = F.to_stim(ops, F.Noise(p2=p), T).compile_sampler(seed=100 * k + j + 50).sample(n)
            parts.append(F._zx(s, np.concatenate([quiet, loud])[r.permutation(2 * n)], "B"))
        out[k] = y_of(parts)
    return out


def mixed_prediction(k, p=0.06):
    z = (1 - 16 * p / 15) ** k  # <z> = <x> on the noisy half: 8 of the 15 Paulis flip each outcome
    return math.log((1 + z * z) / 2 / ((1 + z) / 2) ** 2)


def show(title, out, predict=None):
    print(title)
    for k, (y, se, zx) in out.items():
        pred = f"   predicted {predict(k):+.4f}" if predict else ""
        print(f"  k={k}: y = {y:+.4f} +- {se:.4f}   <zx> = {zx:.3f}{pred}")
    live = {k: v for k, v in out.items() if math.isfinite(v[0])}
    f = F._wls(list(live), [v[0] for v in live.values()], [v[1] for v in live.values()])
    print(f"  straight line over k = {list(live)}: slope {f.slope:+.5f} +- {f.slope_se:.5f}, chi2 {f.chi2:.1f} / {f.dof}")


def main():
    tried = broken = 0
    for variant, preps in (("mediated", F.SIGNS), ("mediated-barrier", F.SIGNS), ("mid-only", ((0, 0), (0, 1)))):
        for k in KS:
            for sa, sb in preps:
                s = F.Setting(variant, k, sa, sb)
                tried += 9 * sum(len(i.target_groups()) for i in F.to_stim(F.build_ops(s, T), F.Noise(), T))
                broken += len(F.one_sided_faults(s, T))
    print(f"premise: {tried} single-qubit Paulis tried before every operation, {broken} break it\n")

    show("random Pauli channels everywhere except on A and B together (predicted 0)", witness_ys())

    pe = pf = 0.05

    def exclusive(c):
        c.append("CORRELATED_ERROR", [stim.target_x(A)], pe)
        c.append("ELSE_CORRELATED_ERROR", [stim.target_z(B)], pf)

    term = F.location_term(pe, (1 - pe) * pf, 0)
    show("plus X_A or Z_B (never both) every round", witness_ys(exclusive), lambda k: k * term)

    pj = 0.004

    def joint(c):
        c.append("CORRELATED_ERROR", [stim.target_x(A), stim.target_z(B)], pj)

    term_j = F.location_term(0, 0, pj)
    show("plus X_A and Z_B together every round", witness_ys(joint), lambda k: k * term_j)

    show("half the shots noiseless, half with p2 = 0.06, shuffled (no joint term)", mixed_ys(), mixed_prediction)


if __name__ == "__main__":
    main()
