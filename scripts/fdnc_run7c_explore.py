"""Exploratory analysis of the seventh FDNC run (docs/kalai/run-7c.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run7c_explore.py [runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json]

The twirl leaves A in |1> in some rounds' CX(A,M) and CX(M,B) (the untwirled copies keep A in |0>). For each twirled
instance: n_am, n_mb = the number of CX(A,M), CX(M,B) slots where the twirl's frame has A in |1>, n = n_am + n_mb, the
rounds where A is in |1> in at least one CX slot, and the single-qubit pulses (sx, x) on A after transpiling to a model
of Tuna-9 (not QI's own compiler). Within each (k, preparation) cell, regress on them (a free mean per cell); errors:
ordinary (one residual variance), HC1 (robust to the cells' different spread), and weighted by each cell's residual
variance (two steps).
1. ln<x_B>: B's error as a function of A's state in the CX parts, dp' = -slope / 2 per slot (the probes' units, per
   slot of the frame: A's own flips are not counted); <z_A> on the same slots;
2. the within-circuit covariance of z_A and x_B (windows of the plan's size), raw and over <z_A><x_B>: does it grow
   with those slots, which kind, and is it told apart from the pulses on A; the same at other window sizes.
"""

import sys
from collections import defaultdict

import numpy as np

from qlab import fdnc as F

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261211-225259-fdnc_4-2-5-qi_Tuna-9.json"
COLS = ("n_am", "n_mb", "n", "rounds", "pulses", "z", "x", "cov")
WINDOWS = (256, 1024, 2048, 8192)


def pulses_on_a(settings, triple):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import generate_preset_pass_manager

    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=edges, seed=1)
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, **F.transpile_options(triple))
    out = {}
    for s in settings:
        if s.variant == "twirled":
            isa = pm.run(F.circuit(s, triple))
            out[s.name] = sum(1 for i in isa.data if i.operation.name in ("sx", "x")
                              and isa.find_bit(i.qubits[0]).index == triple[0])
    return out


def covariance(z, x, window):
    parts = [(z[i:i + window], x[i:i + window]) for i in range(0, len(z) - window + 1, window)]
    return float(np.mean([np.cov(a, b)[0, 1] for a, b in parts]))


def instances(settings, bits, triple, window, pulses):
    a, m, b = triple
    cells, extra = defaultdict(list), defaultdict(list)
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != "twirled":
            continue
        state, n_am, n_mb, rounds, this_round = s.sa, 0, 0, 0, 0
        for op in F.build_ops(s, triple):
            if op[0] == "pauli" and op[1] == a and op[2] in "XY":
                state ^= 1
            elif op[0] == "cx" and op[1:] == (a, m):
                n_am += state
                this_round = state
            elif op[0] == "cx" and op[1:] == (m, b):
                n_mb += state
                rounds += this_round or state
            elif op[0] == "cx":
                raise ValueError(f"{s.name}: unexpected CX {op}")
        z, x = F._zx(s, arr, "B")
        key = (s.rounds, s.sa, s.sb)
        cells[key].append((n_am, n_mb, n_am + n_mb, rounds, pulses[s.name], z.mean(), x.mean(),
                           covariance(z, x, window)))
        extra[key].append([covariance(z, x, w) / (z.mean() * x.mean()) for w in WINDOWS])
    return ({k: np.array(v, float) for k, v in cells.items()}, {k: np.array(v, float) for k, v in extra.items()})


def fit(cells, regressors, response, ks=None):
    """Slopes with a free mean per cell; (beta, ordinary se, HC1 se, weighted beta, weighted se, dof)."""
    keys = [k for k in cells if not ks or k[0] in ks]
    xs = [np.column_stack([f(cells[k]) for f in regressors]) for k in keys]
    ys = [response(cells[k]) for k in keys]
    xs = [x - x.mean(0) for x in xs]
    ys = [y - y.mean() for y in ys]
    x, y = np.vstack(xs), np.concatenate(ys)
    p, dof = x.shape[1], len(y) - x.shape[1] - len(keys)
    inv = np.linalg.inv(x.T @ x)
    beta = inv @ x.T @ y
    res = y - x @ beta
    se = np.sqrt(np.diag(res @ res / dof * inv))
    meat = (x * res[:, None]).T @ (x * res[:, None])
    se_hc1 = np.sqrt(np.diag(inv @ meat @ inv) * len(y) / dof)
    w = np.concatenate([np.full(len(yc), 1 / np.var(yc - xc @ beta, ddof=1)) for xc, yc in zip(xs, ys)])
    inv_w = np.linalg.inv((x * w[:, None]).T @ x)
    beta_w = inv_w @ (x * w[:, None]).T @ y
    res_w = y - x @ beta_w
    se_w = np.sqrt(np.diag(inv_w) * ((res_w * w) @ res_w / dof))
    return beta, se, se_hc1, beta_w, se_w, dof, p


def line(label, result, names):
    beta, se, se_hc1, beta_w, se_w, dof, _p = result
    parts = [f"{nm} {b:+.5f} +- {s:.5f} ({b / s:+.1f} sigma; HC1 +- {h:.5f}, {b / h:+.1f}; weighted {bw:+.5f} +- "
             f"{sw:.5f}, {bw / sw:+.1f})" for nm, b, s, h, bw, sw in zip(names, beta, se, se_hc1, beta_w, se_w)]
    return f"  {label} [dof {dof}]: " + "; ".join(parts)


if __name__ == "__main__":
    settings, bits, triple, run = F.load_run(PATH)
    window = run["meta"]["window"]
    cells, extra = instances(settings, bits, triple, window, pulses_on_a(settings, triple))
    col = {name: (lambda r, i=i: r[:, i]) for i, name in enumerate(COLS)}
    lnx = lambda r: np.log(r[:, 6])  # noqa: E731
    norm = lambda r: r[:, 7] / (r[:, 5] * r[:, 6])  # noqa: E731
    print("CX slots with A in |1> per instance, mean (sd) per cell; pulses on A after transpiling:")
    for key in sorted(cells):
        r = cells[key]
        print(f"  k={key[0]} {F._prep_key(key[1], key[2])}: {len(r)} instances, CX(A,M) {r[:, 0].mean():.2f} "
              f"({r[:, 0].std():.2f}), CX(M,B) {r[:, 1].mean():.2f} ({r[:, 1].std():.2f}), per round "
              f"{r[:, 2].mean() / key[0]:.2f}; pulses {r[:, 4].mean():.1f}, corr(pulses, n) "
              f"{np.corrcoef(r[:, 4], r[:, 2])[0, 1]:+.2f}")
    print(f"1. B's error and A's own flips per CX slot with A in |1> (1 sigma; window {window}):")
    res = fit(cells, [col["n"]], lnx)
    print(line("ln<x_B> on n", res, ["n"]))
    print(f"     dp' = -slope/2 per slot: ordinary {-res[0][0] / 2:+.5f} +- {res[1][0] / 2:.5f}, HC1 +- {res[2][0] / 2:.5f}, "
          f"weighted {-res[3][0] / 2:+.5f} +- {res[4][0] / 2:.5f}")
    print(line("ln<x_B> by kind", fit(cells, [col["n_am"], col["n_mb"]], lnx), ["CX(A,M)", "CX(M,B)"]))
    print(line("<z_A> by kind", fit(cells, [col["n_am"], col["n_mb"]], col["z"]), ["CX(A,M)", "CX(M,B)"]))
    print("2. within-circuit covariance of z_A and x_B (1 sigma):")
    print(line("raw cov on n", fit(cells, [col["n"]], col["cov"]), ["n"]))
    print(line("cov/<z_A><x_B> on n", fit(cells, [col["n"]], norm), ["n"]))
    print(line("cov/<z_A><x_B> on n and <z_A>", fit(cells, [col["n"], col["z"]], norm), ["n", "<z_A>"]))
    print(line("raw cov by kind", fit(cells, [col["n_am"], col["n_mb"]], col["cov"]), ["CX(A,M)", "CX(M,B)"]))
    print(line("cov/<z_A><x_B> by kind", fit(cells, [col["n_am"], col["n_mb"]], norm), ["CX(A,M)", "CX(M,B)"]))
    print(line("cov/<z_A><x_B> on pulses", fit(cells, [col["pulses"]], norm), ["pulses"]))
    print(line("cov/<z_A><x_B> on n and pulses", fit(cells, [col["n"], col["pulses"]], norm), ["n", "pulses"]))
    for k in (1, 2, 4, 8):
        print(line(f"cov/<z_A><x_B> on n, k={k}", fit(cells, [col["n"]], norm, ks=(k,)), ["n"]))
    for j, w in enumerate(WINDOWS):
        sub = {key: np.column_stack([cells[key][:, :7], extra[key][:, j] * cells[key][:, 5] * cells[key][:, 6]])
               for key in cells}
        print(line(f"cov/<z_A><x_B> on n, window {w}", fit(sub, [col["n"]], norm), ["n"]))
