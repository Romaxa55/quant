"""Quantum microphone, record 2: exploratory checks after the data (not rules of the plan).

uv run python scripts/mic2_explore.py

1. The qubits against each other in the raw bits of both generators, and the pair q2-q4 per copy: the raw phi, what
   the rule's chain part saves on q4, and phi after von Neumann per copy and over all copies pooled.
2. Where the raw bits remember. The lag-1 correlation of the von Neumann output, against synthetic streams of the same
   raw strength (12 seeds each): memory of the outcome itself (a Markov chain) turns negative after von Neumann; a
   probability that wanders from shot to shot, with outcomes independent given it, leaves the output nearly white
   once it holds for more than a few shots. And how long it holds: the raw bits' autocorrelation over the lags.
3. The note: record 2's step per 100 ns of wait and record 1's step per pair of X pulses (both copies). If the note is
   frac(F x T), F x 20 ns (mod 1) is one of five values fixed by the wait step; each guess of how many 20 ns cycles a
   pair of X adds predicts record 1's step. How close the best guess comes, and how often record 1's step would land
   that close to one of the distinct predictions by chance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from qlab import decompile as D
from qlab import fdnc as F
from qlab import listen as L
from qlab import mic2 as M

RUNS = Path(__file__).resolve().parents[1] / "runs"
RNG = RUNS / "20261211-141955-listen-rng-qi_Tuna-9.json"
REPEAT = RUNS / "20261211-143529-listen-repeat-qi_Tuna-9.json"
RECORD1 = RUNS / "20261211-063847-listen-replay-qi_Tuna-9.json"
SEEDS = 12
# QI batches 997552 and 997557 ran 311.1 s and 188.4 s (reserved_at to finished_at, read from QI; not in the run file)
# for 8 x 131072 shots, overhead included; a rng-wait shot is 20 us longer than a rng-h shot, so 10 us above the
# average: an upper bound on one rng-wait shot
SHOT_MS = (311.1 + 188.4) / (8 * M.SHOTS) * 1e3 + M.RNG_WAIT * M.CYCLE_NS / 2 / 1e6
ACF_LAGS = (1, 2, 4, 8, 16, 32, 64, 128)


def load(path: Path) -> tuple[list[str], list[np.ndarray]]:
    data = json.loads(path.read_text())
    return data["meta"]["circuits"], [F.unpack(s) for s in data["shots"]]


def streams(names: list[str], shots: list[np.ndarray], key: str) -> list[np.ndarray]:
    return [s for n, s in zip(names, shots, strict=True) if M._key(n) == key]


def vn_lag1(x: np.ndarray) -> float:
    bits, _ = D.von_neumann(x)
    return D.decompile(bits[:, None], targets=[0])["bits"][0]["mem"]


def raw_lag1(x: np.ndarray) -> float:
    return D.decompile(x[:, None], targets=[0])["bits"][0]["mem"]


def vn_pair(s: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Von Neumann output of qubits a and b on the shot pairs where both give a bit (as the rule pairs them)."""
    xa, ia = D.von_neumann(s[:, a])
    xb, ib = D.von_neumann(s[:, b])
    _, ka, kb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
    return xa[ka].astype(float), xb[kb].astype(float)


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Plain autocorrelation of x (mean removed) at lags 0..max_lag."""
    y = x.astype(float) - x.mean()
    f = np.fft.rfft(y, 2 * y.size)
    r = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return r / (y.size - np.arange(max_lag + 1)) / (r[0] / y.size)


def flips(rng: np.random.Generator, n: int, chance: float) -> np.ndarray:
    """A two-state sequence that switches state with this chance per shot."""
    f = rng.random(n) < chance
    f[0] = False
    return np.cumsum(f) % 2 == 1


def strongest_line(x: np.ndarray) -> int:
    """The strongest spectral line above the drift band (1-based bin), as the notes' rule finds it. No significance
    test here: both records' rules already found a line in every stream used below."""
    n = x.size
    sp = L.spectrum(x)[: n // 2 - 1]
    lo = max(1, int(L.DRIFT_BAND * n))
    return lo + int(np.argmax(sp[lo:])) + 1


def pairs() -> None:
    names, shots = load(RNG)
    print("1. qubits against each other in the raw bits; the pair q2-q4 per copy")
    for kind in M.RNG_KINDS:
        S = streams(names, shots, kind)
        pooled = np.concatenate(S).astype(float)
        C = np.corrcoef(pooled.T)
        top = sorted(((abs(C[a, b]), a, b) for a in range(M.WIDTH) for b in range(a + 1, M.WIDTH)), reverse=True)[:4]
        print(f"  {kind}, all copies pooled: " + ", ".join(
            f"q{a}-q{b} phi {C[a, b]:+.4f} (z {C[a, b] * math.sqrt(len(pooled)):+.1f})" for _, a, b in top))
        va, vb = [], []
        for c, s in enumerate(S, start=1):
            raw = float(np.corrcoef(s[:, 2].astype(float), s[:, 4].astype(float))[0, 1])
            gain = D.gains(D.decompile(s, targets=range(M.WIDTH))["bits"][4])["chain"]
            a, b = vn_pair(s, 2, 4)
            phi = float(np.corrcoef(a, b)[0, 1])
            va.append(a)
            vb.append(b)
            print(f"    copy {c}: raw phi {raw:+.4f}; the chain part saves {gain:+.1f} bits on q4 (rule: "
                  f"{D.RULE_BITS}); after von Neumann phi {phi:+.4f}, z {phi * math.sqrt(a.size):.2f} (rule: "
                  f"{M.CROSS_Z:g})")
        a, b = np.concatenate(va), np.concatenate(vb)
        phi = float(np.corrcoef(a, b)[0, 1])
        rho = C[2, 4]
        print(f"    after von Neumann, all copies pooled: phi {phi:+.4f}, z {phi * math.sqrt(a.size):.1f} over "
              f"{a.size} pairs; 2 rho / (1 + rho^2) from the raw phi gives {2 * rho / (1 + rho * rho):+.4f}")


def memory() -> None:
    print("2. memory: lag-1 correlation beyond the running mean, raw and after von Neumann, per copy")
    names, shots = load(RNG)
    wait = streams(names, shots, "rng-wait")
    for j in (2, 5, 8, 4):
        print(f"  rng-wait q{j}: raw " + ", ".join(f"{raw_lag1(s[:, j]):+.3f}" for s in wait)
              + "; von Neumann " + ", ".join(f"{vn_lag1(s[:, j]):+.3f}" for s in wait))
    rnames, rshots = load(REPEAT)
    mid = streams(rnames, rshots, "fdnc-mid-only-k8-0-")
    print("  mid-only-k8-0- q5 (bit 9): raw " + ", ".join(f"{raw_lag1(s[:, 9]):+.3f}" for s in mid)
          + "; von Neumann " + ", ".join(f"{vn_lag1(s[:, 9]):+.3f}" for s in mid))
    vn = [vn_lag1(s[:, j]) for j in (2, 5, 8) for s in wait]
    print(f"  rng-wait q2, q5, q8 after von Neumann, all 12 copies: mean {np.mean(vn):+.4f}, standard error "
          f"{np.std(vn, ddof=1) / math.sqrt(len(vn)):.4f}")

    print(f"  synthetic, {M.SHOTS} shots, mean over {SEEDS} seeds (sd of one stream):")
    n = M.SHOTS

    def show(label: str, make) -> None:
        raw, out = [], []
        for seed in range(SEEDS):
            x = make(np.random.default_rng(100 + seed))
            raw.append(raw_lag1(x))
            out.append(vn_lag1(x))
        print(f"    {label}: raw {np.mean(raw):+.3f}; von Neumann {np.mean(out):+.3f} (sd {np.std(out, ddof=1):.3f})")

    show("the outcome remembers (Markov, stays with p 0.585)", lambda rng: flips(rng, n, 1 - 0.585))
    for switch, a in ((0.35, 0.4), (0.2, 0.3), (0.1, 0.25)):
        show(f"the probability jumps between 0.5 +- {a}, on average every {1 / switch:.0f} shots",
             lambda rng, switch=switch, a=a: rng.random(n) < np.where(flips(rng, n, switch), 0.5 + a, 0.5 - a))

    print(f"  how long it holds: plain autocorrelation of the raw bits, mean over the copies (one rng-wait shot is at most "
          f"{SHOT_MS:.2f} ms)")
    for j in (2, 5, 8):
        r = np.mean([acf(s[:, j], 256) for s in wait], axis=0)
        half = next((k for k in range(2, r.size) if r[k] < r[1] / 2), None)
        print(f"    rng-wait q{j}: " + ", ".join(f"lag {k} {r[k]:+.3f}" for k in ACF_LAGS)
              + (f"; half of lag 1 by lag {half} (at most {half * SHOT_MS:.0f} ms)" if half else "; not halved by 256"))


def note() -> None:
    print("3. the note: record 2's wait against record 1's X pulses")
    n = M.SHOTS
    names, shots = load(REPEAT)
    found = {w: strongest_line(streams(names, shots, M.NOTE_BASE + (f"-wait{w}" if w else ""))[0][:, M.NOTE_BIT])
             for w in (0, *M.WAITS)}
    base = found.pop(0)
    wait_step = L.pad_step(base, found, n, steps=M.WAITS)[2]
    rnames, rshots = load(RECORD1)
    pad_steps = []
    for copy in (1, 2):
        rfound = {}
        for p in (0, *L.PADS):
            key = f"listen-replay-{copy}-fdnc-bellp-direct-ZZ" + (f"-pad{p}" if p else "")
            rfound[p] = strongest_line(next(s for nm, s in zip(rnames, rshots, strict=True) if nm == key)[:, 0])
        rbase = rfound.pop(0)
        pad_steps.append(L.pad_step(rbase, rfound, n)[2])
        print(f"  record 1, copy {copy}: base {rbase}, step per pair of X {pad_steps[-1]:+d} bins")
    pad_step = pad_steps[0]
    print(f"  record 2: base {base}, step per {M.WAITS[0]} cycles {wait_step:+d} bins")
    per_cycle = [(wait_step + k * n) / M.WAITS[0] for k in range(M.WAITS[0])]  # F x 20 ns in bins, five candidates

    def predictions(cycles: range) -> set[int]:
        return {L.wrap(round(m * x), n) for m in cycles for x in per_cycle}

    cycles = range(1, 7)  # a pair of X adds m cycles of 20 ns
    best = sorted((abs(L.wrap(round(m * x) - pad_step, n)), m, x) for m in cycles for x in per_cycle)
    for miss, m, x in best[:3]:
        print(f"  if a pair of X adds {m} cycles ({m * M.CYCLE_NS} ns): F x 20 ns = {x:.1f} bins ({x / n:.6f} cycles), "
              f"predicted step {L.wrap(round(m * x), n):+d}, seen {pad_step:+d}: off by {miss} bins")
    miss, m, x = best[0]
    tol = max(miss, L.NOTE_BINS)  # record 1's own steps agree only to a bin or two
    for span in (cycles, range(1, 21)):
        k = len(predictions(span))
        print(f"  1-{span[-1]} cycles: {k} distinct predicted steps; record 1's step within {tol} bins of one of them "
              f"by chance: about {k * (2 * tol + 1) / n:.1e} ({k} x {2 * tol + 1} / {n})")
    f_mhz = x / n / (M.CYCLE_NS * 1e-3)
    print(f"  the best guess gives F = {f_mhz:.4f} MHz + k x {1e3 / M.CYCLE_NS:g} MHz, or with the other sign "
          f"{1e3 / M.CYCLE_NS - f_mhz:.4f} MHz + k x {1e3 / M.CYCLE_NS:g} MHz (a real stream cannot tell the sign)")


if __name__ == "__main__":
    pairs()
    memory()
    note()
