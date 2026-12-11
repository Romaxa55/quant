"""Quantum microphone, record 2: exploratory checks after the data (not rules of the plan).

uv run python scripts/mic2_explore.py

1. The qubits against each other in the raw bits of both generators (pooled over the copies).
2. Where the raw bits remember: the lag-1 correlation of the von Neumann output, against synthetic streams of the same
   raw strength. Memory of the outcome itself (a Markov chain) turns negative after von Neumann; a probability that
   wanders slowly from shot to shot, with outcomes independent given it, leaves the output nearly white.
3. The note: record 2's step per 100 ns of wait and record 1's step per pair of X pulses. If the note is frac(F x T),
   F x 20 ns (mod 1) is one of five values fixed by the wait step; each guess of how many 20 ns cycles a pair of X adds
   predicts record 1's step. How close the best guess comes, and how often five random values would come that close.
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


def load(path: Path) -> tuple[list[str], list[np.ndarray]]:
    data = json.loads(path.read_text())
    return data["meta"]["circuits"], [F.unpack(s) for s in data["shots"]]


def vn_lag1(x: np.ndarray) -> float:
    bits, _ = D.von_neumann(x)
    return D.decompile(bits[:, None], targets=[0])["bits"][0]["mem"]


def raw_lag1(x: np.ndarray) -> float:
    return D.decompile(x[:, None], targets=[0])["bits"][0]["mem"]


def pairs() -> None:
    names, shots = load(RNG)
    print("1. qubits against each other in the raw bits (all copies pooled)")
    for kind in M.RNG_KINDS:
        S = np.concatenate([s for n, s in zip(names, shots, strict=True) if M._key(n) == kind]).astype(float)
        C = np.corrcoef(S.T)
        top = sorted(((abs(C[a, b]), a, b) for a in range(M.WIDTH) for b in range(a + 1, M.WIDTH)), reverse=True)[:4]
        print(f"  {kind}: " + ", ".join(f"q{a}-q{b} phi {C[a, b]:+.4f} (z {C[a, b] * math.sqrt(len(S)):+.1f})"
                                       for _, a, b in top))


def memory() -> None:
    print("2. memory: lag-1 correlation beyond the running mean, raw and after von Neumann, per copy")
    names, shots = load(RNG)
    for j in (2, 5, 8, 4):
        S = [s for n, s in zip(names, shots, strict=True) if M._key(n) == "rng-wait"]
        print(f"  rng-wait q{j}: raw " + ", ".join(f"{raw_lag1(s[:, j]):+.3f}" for s in S)
              + "; von Neumann " + ", ".join(f"{vn_lag1(s[:, j]):+.3f}" for s in S))
    names, shots = load(REPEAT)
    S = [s for n, s in zip(names, shots, strict=True) if M._key(n) == "fdnc-mid-only-k8-0-"]
    print("  mid-only-k8-0- q5 (bit 9): raw " + ", ".join(f"{raw_lag1(s[:, 9]):+.3f}" for s in S)
          + "; von Neumann " + ", ".join(f"{vn_lag1(s[:, 9]):+.3f}" for s in S))
    rng = np.random.default_rng(4)
    n = M.SHOTS
    x = np.empty(n, bool)
    x[0] = False
    u = rng.random(n)
    for t in range(1, n):
        x[t] = x[t - 1] if u[t] < 0.585 else not x[t - 1]
    print(f"  synthetic, the outcome remembers (Markov, stays with p 0.585): raw {raw_lag1(x):+.3f}, "
          f"von Neumann {vn_lag1(x):+.3f}")
    for switch, a in ((0.35, 0.4), (0.2, 0.3), (0.1, 0.25)):
        st = np.empty(n, bool)
        st[0] = False
        u = rng.random(n)
        for t in range(1, n):
            st[t] = (not st[t - 1]) if u[t] < switch else st[t - 1]
        x = rng.random(n) < np.where(st, 0.5 + a, 0.5 - a)
        print(f"  synthetic, the probability jumps between 0.5 +- {a} with chance {switch} per shot: raw "
              f"{raw_lag1(x):+.3f}, von Neumann {vn_lag1(x):+.3f}")


def note() -> None:
    print("3. the note: record 2's wait against record 1's X pulses")
    n = M.SHOTS
    names, shots = load(REPEAT)
    found = {}
    for w in (0, *M.WAITS):
        key = M.NOTE_BASE + (f"-wait{w}" if w else "")
        s = next(s for nm, s in zip(names, shots, strict=True) if M._key(nm) == key)
        sp = L.spectrum(s[:, M.NOTE_BIT])[: n // 2 - 1]
        lo = max(1, int(L.DRIFT_BAND * n))
        found[w] = lo + int(np.argmax(sp[lo:])) + 1
    base = found.pop(0)
    wait_step = L.pad_step(base, found, n, steps=M.WAITS)[2]
    _, rshots = load(RECORD1)
    rnames = json.loads(RECORD1.read_text())["meta"]["circuits"]
    rfound = {}
    for p in (0, *L.PADS):
        key = "fdnc-bellp-direct-ZZ" + (f"-pad{p}" if p else "")
        s = next(s for nm, s in zip(rnames, rshots, strict=True) if nm.split("-", 3)[3] == key and nm.startswith("listen-replay-1-"))
        sp = L.spectrum(s[:, 0])[: n // 2 - 1]
        lo = max(1, int(L.DRIFT_BAND * n))
        rfound[p] = lo + int(np.argmax(sp[lo:])) + 1
    rbase = rfound.pop(0)
    pad_step = L.pad_step(rbase, rfound, n)[2]
    print(f"  bases {base} (record 2) and {rbase} (record 1, copy 1); step per {M.WAITS[0]} cycles {wait_step:+d} bins, "
          f"per pair of X {pad_step:+d} bins")
    per_cycle = [(wait_step + k * n) / M.WAITS[0] for k in range(M.WAITS[0])]  # F x 20 ns in bins, five candidates
    best = []
    for m in range(1, 7):  # a pair of X adds m cycles of 20 ns
        for x in per_cycle:
            miss = abs(L.wrap(round(m * x) - pad_step, n))
            best.append((miss, m, x))
    best.sort()
    for miss, m, x in best[:3]:
        print(f"  if a pair of X adds {m} cycles ({m * M.CYCLE_NS} ns): F x 20 ns = {x:.1f} bins ({x / n:.6f} cycles), "
              f"predicted step {L.wrap(round(m * x), n):+d}, seen {pad_step:+d}: off by {miss} bins")
    miss, m, x = best[0]
    tol = max(miss, L.NOTE_BINS)  # record 1's own steps agree only to a bin or two
    chance = 6 * M.WAITS[0] * (2 * tol + 1) / n
    f_mhz = x / n / (M.CYCLE_NS * 1e-3)
    print(f"  five random values for 1-6 cycles come within {tol} bins with chance about {chance:.1e} (6 x 5 x "
          f"{2 * tol + 1} / {n}); the best guess gives F = {f_mhz:.4f} MHz + k x {1e3 / M.CYCLE_NS:g} MHz "
          f"(or minus that: a real stream cannot tell the sign)")


if __name__ == "__main__":
    pairs()
    memory()
    note()
