"""Probes of the twirled witness with A's window Pauli flipped: how B's error in M's measurement window depends on A.

With the window twirled on A by Z only (window_a="IZ"), A waits for M's measurement in its prepared |0>. If B's
error in that window is more likely by dp when A is in |1>, A's own flips make a covariance of z_A and x_B that the
twirl no longer averages away (docs/kalai/run-7b-iz.md). A probe is a twirled "-iz" instance with A's window Pauli
I -> X, Z -> Y and nothing else changed, so A waits for each of M's measurements in |1>: the pair measures dp.

A's flips relative to where the twirl frame says A is ("frame flips") follow a chain with two numbers per round:
q, a flip in the CX part of the round (the probe and its instance share those Paulis), and g, the decay of |1> in
M's window. In the instance an unflipped A waits in |0> and a flipped one in |1> (and may decay back); in the probe
the other way round. Both are fitted to the mean z_A of the twirled instances at every k and of the probes, with
the readout and preparation factor from the no-gate circuits. The same chain gives

  D(k)  how many more windows the probe's A spends in |1> than its instance's: ln<x_B> differs by -2 dp D;
  G     how much dp moves lam: the instances' own flips at window j and at the end, through the fit's coefficients.

dp is per window and to first order. B's own flips p_B in the window put a factor 1/(1 - 2 p_B) into both the probe's
ln<x_B> and the instances' covariance; it cancels in G dp, so it is left out of both (the printed dp is in units of
1/(1 - 2 p_B)). Being first order, G dp overshoots at large dp: by about 8% at dp = 0.02 (exact chain; 9% with
p_B = 0.05), far beyond where MOVE_MAX already blocks the verdict. The correction is G dp = -(G / 2D) dln<x_B>, so it
rests on the ratio G/D, which hardly depends on the fitted q and g (docs/kalai/run-7c.md).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PROBE_MIN = 8  # pairs: the error of dp comes from their spread
MOVE_MAX = 2.0  # dp may move lam by at most this many of lam's errors: so strong a dependence of B's error on A is
# likely outside M's window too (the CX parts, the readout), where the probes do not measure it
EDGE = (0.099, 0.595)  # q, g at or beyond these: the fit sits on the search grid's edge (printed, blocks nothing)


def _steps(q: float, g: float, probe: bool) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrices (row = from, column = to; state 1 = frame-flipped) of a round's CX part and M's window."""
    cx = np.array([[1 - q, q], [q, 1 - q]])
    win = np.array([[1 - g, g], [0.0, 1.0]]) if probe else np.array([[1.0, 0.0], [g, 1 - g]])
    return cx, win


def flipped(q: float, g: float, k: int, probe: bool = False) -> tuple[list[float], float]:
    """P(frame-flipped) at the start of each of the k windows, and after the last one (at the readout)."""
    cx, win = _steps(q, g, probe)
    pi, at = np.array([1.0, 0.0]), []
    for _ in range(k):
        pi = pi @ cx
        at.append(float(pi[1]))
        pi = pi @ win
    return at, float(pi[1])


def excess_windows(q: float, g: float, k: int) -> float:
    """D(k): windows in which the probe's A is in |1>, minus those of its instance."""
    at_p, _ = flipped(q, g, k, probe=True)
    at_i, _ = flipped(q, g, k, probe=False)
    return sum((1 - a) - b for a, b in zip(at_p, at_i, strict=True))


def ratio_slope(q: float, g: float, k: int) -> float:
    """d(cov(z_A, x_B) / <z_A x_B>)/d(dp) of a twirled instance at k: B flips with dp more in each window A spends in
    |1>, and z_A reads the flip A ends with."""
    cx, win = _steps(q, g, probe=False)
    at, end = flipped(q, g, k)
    tot = 0.0
    for j in range(1, k + 1):
        pi = np.array([0.0, 1.0]) @ win  # flipped at window j's start, through window j and the rounds after it
        for _ in range(k - j):
            pi = pi @ cx @ win
        tot += at[j - 1] * (pi[1] - end)  # cov(F, a_j)
    return 4 * tot / (1 - 2 * end)


def fit_chain(z_inst: dict[int, tuple[float, float]], z_probe: dict[int, tuple[float, float]], z0: float
              ) -> tuple[float, float, float, int]:
    """(q, g, chi2, dof): the chain fitted to mean z_A (value, error) of the instances and of the probes by k; z0 =
    mean z_A of the no-gate circuits (readout and preparation). Grid search, then a finer grid around the best."""
    obs = [(k, False, v, e) for k, (v, e) in z_inst.items()] + [(k, True, v, e) for k, (v, e) in z_probe.items()]

    def chi2(q: float, g: float) -> float:
        return sum(((v - z0 * (1 - 2 * flipped(q, g, k, p)[1])) / max(e, 1e-9)) ** 2 for k, p, v, e in obs)

    best = (math.inf, 0.0, 0.0)
    qs, gs = np.linspace(0, 0.1, 101), np.linspace(0, 0.6, 121)
    for _ in range(3):
        for q in qs:
            for g in gs:
                c = chi2(float(q), float(g))
                if c < best[0]:
                    best = (c, float(q), float(g))
        dq, dg = qs[1] - qs[0], gs[1] - gs[0]
        qs = np.linspace(max(best[1] - 2 * dq, 0), best[1] + 2 * dq, 21)
        gs = np.linspace(max(best[2] - 2 * dg, 0), min(best[2] + 2 * dg, 1), 21)
    return best[1], best[2], best[0], len(obs) - 2


@dataclass
class ProbeReading:
    pairs: dict[int, int]  # k -> pairs
    dlnx: dict[int, tuple[float, float]]  # k -> ln<x_B> probe minus instance: mean over pairs, its error
    q: float
    g: float
    chi2: float
    chi2_dof: int
    windows: dict[int, float]  # k -> D(k)
    dp: float
    dp_se: float
    dp_dof: float
    gain: float  # G: lam moves by gain * dp
    at_edge: bool = False  # the chain's fit sits on the search grid's edge


def probe_reading(pairs: dict[int, list[tuple[float, float, float, float]]], z_inst: dict[int, tuple[float, float]],
                  z0: float, coeffs: dict[int, float], y: dict[int, float], slope: float) -> ProbeReading:
    """pairs: k -> per pair (<z_A>, <x_B>) of the probe, then of its instance; z_inst: k -> mean z_A of all twirled
    instances and its error; coeffs, y, slope: the twirled fit (lam = 1 - exp(-slope), slope = sum c_k y_k)."""
    if sum(len(v) for v in pairs.values()) < PROBE_MIN:
        raise ValueError(f"fewer than {PROBE_MIN} probe pairs")
    dlnx: dict[int, tuple[float, float]] = {}
    z_probe: dict[int, tuple[float, float]] = {}
    for k, rows in sorted(pairs.items()):
        if len(rows) < 2:
            raise ValueError(f"k={k}: fewer than two probe pairs")
        a = np.array(rows)
        if (a[:, 1] <= 0).any() or (a[:, 3] <= 0).any():
            raise ValueError(f"k={k}: <x_B> <= 0 in a probe pair, the signal decayed")
        d = np.log(a[:, 1]) - np.log(a[:, 3])
        dlnx[k] = (float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))))
        z_probe[k] = (float(a[:, 0].mean()), float(a[:, 0].std(ddof=1) / math.sqrt(len(a))))
    q, g, c2, c2_dof = fit_chain(z_inst, z_probe, z0)
    windows = {k: excess_windows(q, g, k) for k in pairs}
    if any(d <= 0 for d in windows.values()):
        raise ValueError(f"the chain gives no extra windows for the probes (D = {windows}): q = {q:.3f}, g = {g:.3f}")
    parts = [(-dlnx[k][0] / (2 * windows[k]), dlnx[k][1] / (2 * windows[k]), len(pairs[k]) - 1) for k in pairs]
    w = [1 / se ** 2 if se > 0 else math.inf for _, se, _ in parts]
    if any(math.isinf(x) for x in w):  # noiseless (a simulation): plain mean
        dp, dp_se, dp_dof = float(np.mean([v for v, _, _ in parts])), 0.0, math.inf
    else:
        dp = sum(wi * v for wi, (v, _, _) in zip(w, parts, strict=True)) / sum(w)
        dp_se = 1 / math.sqrt(sum(w))
        dp_dof = sum(n for _, _, n in parts)
    gain = math.exp(-slope) * sum(c * math.exp(y[k]) * ratio_slope(q, g, k) for k, c in coeffs.items())
    return ProbeReading({k: len(v) for k, v in pairs.items()}, dlnx, q, g, c2, c2_dof, windows, dp, dp_se, dp_dof,
                        gain, q >= EDGE[0] or g >= EDGE[1])


def pairs_of(settings: Sequence, zx: Sequence[tuple[float, float]]) -> dict[int, list[tuple[float, float, float, float]]]:
    """k -> (<z_A>, <x_B>) of each probe and of its twirled "-iz" instance; zx[i] = means of settings[i]."""
    from qlab.fdnc.schemas import Setting

    index = {s.name: i for i, s in enumerate(settings)}
    out: dict[int, list[tuple[float, float, float, float]]] = {}
    for i, s in enumerate(settings):
        if s.variant != "probe":
            continue
        twin = Setting("twirled", s.rounds, s.sa, s.sb, instance=s.instance, window_a="IZ").name
        if twin not in index:
            raise ValueError(f"{s.name}: its twirled instance {twin} is not in the run")
        j = index[twin]
        out.setdefault(s.rounds, []).append((*zx[i], *zx[j]))
    return out
