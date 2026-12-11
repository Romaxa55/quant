"""Telegraph noise of q5 in the Ramsey circuits mid-only-k8 (exploratory, after the data; docs/noise/message-hunt.md, «Ищем сообщение»).

uv run python scripts/noise_telegraph.py runs/20261210-142859-fdnc_4-2-5-qi_Tuna-9.json

Bit 9 of fdnc-mid-only-k8-0-/0+ is q5 read in X after eight measurements of q2. A 32-shot running mean is split into
two states with hysteresis (a switch only on crossing the far quartile); the dwell times between switches are tested
for an exponential law (coefficient of variation 1), memory (correlation of successive dwells) and rhythm (the
strongest line in the spectrum of each state's own dwell sequence above its two lowest bins, which hold a slow drift
of the mean dwell over the run; successive dwells alternate between the two states, so if the states keep different
mean times, the joint sequence has a line at its Nyquist frequency that is no rhythm).
The shot length of about 0.42 ms is from docs/tuna9-notes.md, «Что мы узнали».
"""

import ast
import json
import sys

import numpy as np

from qlab import fdnc as F

CIRCUITS = ("fdnc-mid-only-k8-0-", "fdnc-mid-only-k8-0+")
BIT = 9
WINDOW = 32
SHOT_MS = 0.42
DRIFT_BINS = 2


def dwell_times(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dwell times in shots and the state (0 low, 1 high) each dwell was spent in."""
    s = np.convolve(x, np.ones(WINDOW) / WINDOW, mode="valid")
    lo, hi = np.percentile(s, 25), np.percentile(s, 75)
    state, t0, dwells, states = None, 0, [], []
    for i, v in enumerate(s):
        new = 1 if v > hi else 0 if v < lo else state
        if state is not None and new != state:
            dwells.append(i - t0)
            states.append(state)
            t0 = i
        state = new if new is not None else state
    return np.array(dwells[1:]), np.array(states[1:])


def strongest_line(dw: np.ndarray) -> tuple[float, float, int]:
    """Spectrum of a dwell sequence in units of its mean (white: Exp(1)): the strongest of the two lowest bins (a slow
    drift of the mean dwell over the run), the strongest of the rest (a rhythm would be there) and how many the rest."""
    spec = np.abs(np.fft.rfft(dw - dw.mean()))[1:] ** 2 / (dw.size * dw.var())
    return float(spec[:DRIFT_BINS].max()), float(spec[DRIFT_BINS:].max()), spec.size - DRIFT_BINS


def main() -> None:
    data = json.load(open(sys.argv[1]))
    names = data["meta"]["settings"]
    names = ast.literal_eval(names) if isinstance(names, str) else names
    for name in CIRCUITS:
        x = F.unpack(data["shots"][names.index(name)])[:, BIT].astype(float)
        dw, st = dwell_times(x)
        cv = dw.std() / dw.mean()
        a, b = dw[:-1] - dw.mean(), dw[1:] - dw.mean()
        r = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
        print(f"{name}: {dw.size} dwell times, mean {dw.mean():.0f} shots (~{dw.mean() * SHOT_MS:.0f} ms), "
              f"CV {cv:.2f} (exponential = 1), correlation of successive dwells {r:+.3f} "
              f"(+-{1 / np.sqrt(dw.size):.3f})")
        for state in (0, 1):
            own = dw[st == state]
            drift, line, bins = strongest_line(own)
            half = own.size // 2
            print(f"  state {state}: {own.size} dwells, mean {own.mean():.0f} shots (halves of the run {own[:half].mean():.0f}"
                  f" and {own[half:].mean():.0f}), CV {own.std() / own.mean():.2f}; slow drift (two lowest bins) up to "
                  f"{drift:.1f}x white; strongest line above them {line:.1f}x white over {bins} bins (chance of one that "
                  f"strong in white noise {min(1.0, bins * np.exp(-line)):.2g})")


if __name__ == "__main__":
    main()
