"""Listen to the per-shot noise of every saved Tuna-9 run (exploratory: after the data, not a pre-registered test).

uv run python scripts/noise_listen.py [runs/*.json ...]

For each run with per-shot data and each classical bit (circuits whose outcome is nearly fixed are skipped):
  spectrum   the per-shot outcome sequence of each circuit, mean removed, |FFT|^2 / (N p (1-p)): white noise gives 1 in
             every bin; averaged over the run's circuits of the same length. Reported: the power at the lowest 1/512 of
             the band (drift) and the strongest line with its p-value, Bonferroni over the bins and over all the
             (run, bit) streams looked at, so a line that survives is not a look-elsewhere accident.
  basis      for every line that survives (global p < 1e-6): the circuits where it is strongest and weakest.
  memory     autocorrelation at lags 1, 2, 3 shots (mean over circuits) with its standard error.
  text       the longest run of printable ASCII (bytes 32..126) when the bits are read 8 at a time, against the same
             bits shuffled inside each circuit (same share of ones, no order), 200 shuffles; global correction as above.
  carrier    for the strongest surviving line of a run: its amplitude and phase in windows of 1024 shots in the circuits
             where it is strongest (a pure tone: steady amplitude, slowly turning phase).
Shot order is the order the backend returned; a line seen only in phase-sensitive circuits cannot come from packing.
"""

from __future__ import annotations

import ast
import glob
import json
import math
import sys
from collections import Counter

import numpy as np

from qlab import fdnc as F

MIN_VAR = 0.02  # skip circuits whose outcome is nearly fixed: p (1 - p) below this
SHUFFLES = 200
WINDOW = 1024
LINE_P = 1e-6


def gamma_sf(x: float, m: int) -> float:
    """P(mean of m independent Exp(1) >= x): the null of a bin's power averaged over m circuits."""
    y = m * x
    if y > 700:
        return 0.0
    s = term = 1.0
    for k in range(1, m):
        term *= y / k
        s += term
    return math.exp(-y) * s


def longest_printable(bits: np.ndarray) -> int:
    n = bits.size // 8
    b = np.packbits(bits[: n * 8].astype(np.uint8))
    ok = ((b >= 32) & (b < 127)).astype(np.int8)
    if not ok.any():
        return 0
    d = np.diff(np.concatenate(([0], ok, [0])))
    return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max())


def circuit_names(data: dict) -> list[str]:
    meta = data.get("meta", {})
    names = meta.get("circuits") or meta.get("settings")
    if isinstance(names, str):
        names = ast.literal_eval(names)
    return list(names) if names else [f"circuit-{i}" for i in range(len(data["shots"]))]


def load(path: str):
    data = json.load(open(path))
    if not isinstance(data, dict) or not data.get("shots") or "bits_b64" not in data["shots"][0]:
        return None
    shots = [F.unpack(s) for s in data["shots"]]
    shape = Counter(s.shape for s in shots).most_common(1)[0][0]
    names = circuit_names(data)
    keep = [(n, s) for n, s in zip(names, shots, strict=False) if s.shape == shape]
    return data, shape, keep


def streams(keep, j):
    """(name, bits, p) of the circuits where classical bit j is not nearly fixed."""
    out = []
    for name, s in keep:
        x = s[:, j]
        p = float(x.mean())
        if p * (1 - p) >= MIN_VAR:
            out.append((name, x, p))
    return out


def spectrum(x: np.ndarray, p: float) -> np.ndarray:
    return np.abs(np.fft.rfft(x.astype(float) - p)[1:]) ** 2 / (x.size * p * (1 - p))


def main(paths: list[str]) -> None:
    runs = [(p, r) for p in paths if (r := load(p)) is not None]
    plan = [(path, j) for path, (_, shape, keep) in runs for j in range(shape[1]) if len(streams(keep, j)) >= 3]
    n_streams = len(plan)
    print(f"{len(runs)} runs with per-shot data, {n_streams} (run, bit) streams with at least 3 usable circuits; "
          f"every p-value below is multiplied by the bins and by {n_streams} streams")
    rng = np.random.default_rng(20261211)
    for path, (data, (n, _), keep) in runs:
        print(f"\n== {path.split('/')[-1]} ({data.get('experiment')}, {len(keep)} circuits x {n} shots)")
        for j in [jj for pp, jj in plan if pp == path]:
            st = streams(keep, j)
            spec = [spectrum(x, p) for _, x, p in st]
            mean = np.mean(spec, axis=0)
            m, bins = len(spec), mean.size
            low = float(mean[: max(1, bins // 512)].mean())
            lo = bins // 512
            k = int(np.argmax(mean[lo:])) + lo
            p_line = min(1.0, gamma_sf(float(mean[k]), m) * bins * n_streams)
            lags = []
            for _, x, p in st:
                y = x.astype(float) - p
                lags.append([float(np.dot(y[:-h], y[h:])) / ((n - h) * p * (1 - p)) for h in (1, 2, 3)])
            lag = np.mean(lags, axis=0)
            lag_se = 1 / math.sqrt(n * m)
            real = max(longest_printable(x) for _, x, _ in st)
            null = np.array([max(longest_printable(rng.permutation(x)) for _, x, _ in st) for _ in range(SHUFFLES)])
            p_text = min(1.0, (np.sum(null >= real) + 1) / (SHUFFLES + 1) * n_streams)
            print(f"  bit {j}: {m} circuits; drift power {low:.2f} x white; strongest line {(k + 1) / n:.5f} "
                  f"cycles/shot, {mean[k]:.2f} x white, global p {p_line:.1g}; lags 1-3 {lag[0]:+.4f} {lag[1]:+.4f} "
                  f"{lag[2]:+.4f} (+- {lag_se:.4f}); longest printable run {real} (shuffled median "
                  f"{int(np.median(null))}, global p {p_text:.2g})")
            if p_line >= LINE_P:
                continue
            per = sorted(((float(s[k]), name) for s, (name, _, _) in zip(spec, st, strict=True)), reverse=True)
            print(f"      line {(k + 1) / n:.5f}: strongest in " + ", ".join(f"{nm} {v:.0f}" for v, nm in per[:4])
                  + "; weakest in " + ", ".join(f"{nm} {v:.1f}" for v, nm in per[-3:]))
            f0 = (k + 1) / n
            ref = np.exp(-2j * np.pi * f0 * np.arange(n))
            for _, name in per[:2]:
                x, p = next((x, p) for nm, x, p in st if nm == name)
                y = x.astype(float) - p
                z = [2 * np.dot(y[w:w + WINDOW], ref[w:w + WINDOW]) / WINDOW for w in range(0, n - WINDOW + 1, WINDOW)]
                show = z[:: max(1, len(z) // 8)][:8]
                print(f"      carrier in {name}: amplitude " + " ".join(f"{abs(v):.3f}" for v in show)
                      + f" (one window's noise about {2 * math.sqrt(p * (1 - p) / WINDOW):.3f}); phase "
                      + " ".join(f"{math.degrees(np.angle(v)):+.0f}" for v in show))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob("runs/*.json")))
