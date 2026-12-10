"""Exploratory re-analysis of the whisper message run (after the data; not part of the plan's rules).

uv run python scripts/whisper_explore.py runs/20261211-041624-whisper-qi_Tuna-9.json \
    runs/20261211-040532-whisper-cal-qi_Tuna-9.json runs/20261211-042116-whisper-cal-qi_Tuna-9.json

Message: per receiver, P(outcome 0) of each circuit; the bit-1 minus bit-0 difference with the error from the spread
between circuits (Welch), after a straight-line drift, and inside batches of 5 circuits (batch means removed, least
squares); the spread between circuits against shot noise, overall and inside batches.
Calibrations: the turn and decoder for "near vs nothing" (q3 measured or nothing in between).
"""

import cmath
import json
import math
import statistics as st
import sys

from qlab import whisper as W

BATCH = 5


def message(path: str) -> None:
    run = json.load(open(path))
    bits = run["meta"]["bits"]
    n = len(bits)
    batch = [k // BATCH for k in range(n)]
    print(f"== {path}: {n} circuits, batches of {BATCH}")
    for r in W.RECEIVERS:
        ps = [W.p0(c, r) for c in run["counts"]]
        p = [x for x, _ in ps]
        shot = math.sqrt(st.mean(x * (1 - x) / m for x, m in ps))
        g = {b: [x for x, bb in zip(p, bits) if bb == b] for b in (0, 1)}
        d = st.mean(g[1]) - st.mean(g[0])
        welch = math.sqrt(st.variance(g[1]) / len(g[1]) + st.variance(g[0]) / len(g[0]))
        mx, mp = (n - 1) / 2, st.mean(p)
        slope = sum((k - mx) * (y - mp) for k, y in enumerate(p)) / sum((k - mx) ** 2 for k in range(n))
        res = [y - mp - slope * (k - mx) for k, y in enumerate(p)]
        gr = {b: [x for x, bb in zip(res, bits) if bb == b] for b in (0, 1)}
        dr = st.mean(gr[1]) - st.mean(gr[0])
        ser = math.sqrt(st.variance(gr[1]) / len(gr[1]) + st.variance(gr[0]) / len(gr[0]))
        nb = max(batch) + 1
        fb = {b: st.mean(bits[k] for k in range(n) if batch[k] == b) for b in range(nb)}
        pb = {b: st.mean(p[k] for k in range(n) if batch[k] == b) for b in range(nb)}
        fx = [bits[k] - fb[batch[k]] for k in range(n)]
        px = [p[k] - pb[batch[k]] for k in range(n)]
        sxx = sum(x * x for x in fx)
        beta = sum(a * b for a, b in zip(fx, px)) / sxx
        e = [b - beta * a for a, b in zip(fx, px)]
        seb = math.sqrt(sum(x * x for x in e) / (n - nb - 1) / sxx)
        signs = "".join("+" if s > 0 else "-" if s < 0 else "0"
                        for s in (sum(fx[k] * px[k] for k in range(n) if batch[k] == b) for b in range(nb)))
        within = math.sqrt(sum(x * x for x in px) / (n - nb))
        print(f"q{r}: P(0) bit 1 minus bit 0 {d:+.4f} +- {welch:.4f} (Welch, {d / welch:+.1f}); after a straight line "
              f"({slope * (n - 1):+.4f} over the run) {dr:+.4f} +- {ser:.4f} ({dr / ser:+.1f}); inside batches "
              f"{beta:+.4f} +- {seb:.4f} ({beta / seb:+.1f}, sign per batch {signs})")
        print(f"     spread between circuits {st.pstdev(p):.4f} overall, {within:.4f} inside batches; "
              f"shot noise {shot:.4f}")


def calibration(path: str) -> None:
    cal = W.calibration(json.load(open(path))["counts"])
    print(f"== {path}: near (q3 measured) vs nothing in between")
    for r in W.RECEIVERS:
        d = cal["near"][r].z - cal["none"][r].z
        turn = (cal["near"][r].angle - cal["none"][r].angle + 180) % 360 - 180
        print(f"q{r}: turn {turn:+.1f} deg, decoder basis {math.degrees(cmath.phase(d)):+.1f} deg, expected error per "
              f"shot {0.5 - abs(d) / 4:.4f}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        (calibration if json.load(open(path))["experiment"] == "whisper-cal" else message)(path)
