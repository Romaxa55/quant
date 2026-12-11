"""Decompile the per-shot noise of saved Tuna-9 runs into readable rules (exploratory: after the data, not a test).

uv run python scripts/noise_decompile.py [runs/*.json ...]
uv run python scripts/noise_decompile.py --selftest

"Decompile" here means: find the shortest description that predicts the shot stream better than a fair coin, and
say it in words. Every circuit of a run is one stream of shots (rows) by classical bits (columns), in the order the
backend returned them. Each bit that is not nearly fixed is predicted, bit after bit inside a shot (chain rule), by a
logistic model with these parts:
  bias     a constant: the bit's own share of ones
  chain    the bits of the same shot that come before it: how the qubits agree with each other
  memory   the same bit in the previous 1, 2, 3 shots
  drift    the bit's running mean over the past (causal, about 256 shots): slow wandering
  tones    the strongest spectral lines of the bit, found on the first half only, followed by a causal lock-in:
           the tone's amplitude and phase at shot t come from the 4096 shots before t, so a small error in the
           frequency or a slowly turning phase does not run away over the second half
The model is fitted on the first half of the shots and scored on the second half (log-loss in bits). The saving is
the coin's cost minus the model's; each part's share is how much the score worsens when the part is left out. A
general-purpose compressor (lzma) on the same bits against a time-shuffled copy is printed as a crude cross-check.
The model itself lives in qlab.decompile; this script loads the archive and prints the rules.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
from collections import Counter

import numpy as np

from qlab import fdnc as F
from qlab.decompile import PARTS, RULE_BITS, compress_check, decompile, describe


def circuit_names(data: dict) -> list[str]:
    meta = data.get("meta", {})
    names = meta.get("circuits") or meta.get("settings")
    if isinstance(names, str):
        names = ast.literal_eval(names)
    return list(names) if names else [f"circuit-{i}" for i in range(len(data["shots"]))]


def load(path: str):
    with open(path) as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not data.get("shots") or "bits_b64" not in data["shots"][0]:
        return None
    shots = [F.unpack(s) for s in data["shots"]]
    return data, list(zip(circuit_names(data), shots, strict=True))


def report(path: str, data: dict, keep) -> dict:
    shapes = Counter(s.shape for _, s in keep)
    shots = sum(s.shape[0] for _, s in keep)
    print(f"\n== {path.split('/')[-1]} ({data.get('experiment')}, {len(keep)} circuits, {shots} shots; shapes "
          + ", ".join(f"{c} x {n} shots x {b} bits" for (n, b), c in shapes.most_common()) + ")")
    real, shuf = compress_check(keep)
    raw = sum(s.size for _, s in keep) / shots
    print(f"  lzma: {real:.4f} bits/shot as recorded, {shuf:.4f} with shots shuffled inside each circuit "
          f"({raw:.2f} bits/shot raw)")
    tot = Counter()
    rows = []
    for name, S in keep:
        r = decompile(S)
        if r is None:
            continue
        for j, b in r["bits"].items():
            sc = b["scores"]
            tot["coin"] += sc["coin"]
            tot["bias"] += sc["bias"]
            tot["full"] += sc["full"]
            for p in PARTS:
                tot[p] += sc[f"-{p}"] - sc["full"]
            rows.append((name, j, b, r["tones"][j], r["n_test"]))
    if not rows:
        print("  no bit worth predicting")
        return {}
    per = 1000 / tot["coin"]
    print(f"  saving per 1000 predicted bits on the held-out half: bias {(tot['coin'] - tot['bias']) * per:.2f}, "
          f"everything {(tot['coin'] - tot['full']) * per:.2f}; share of each part (score lost without it): "
          + ", ".join(f"{p} {tot[p] * per:+.3f}" for p in PARTS))
    print("  rules, strongest first (bit-level, held-out half):")
    ranked = []
    for name, j, b, tones, n_test in rows:
        sc = b["scores"]
        for p in PARTS:
            gain = sc[f"-{p}"] - sc["full"]
            if gain >= RULE_BITS:
                ranked.append((gain, p, name, j, b, tones, n_test))
    ranked.sort(key=lambda r: -r[0])
    for gain, p, name, j, b, tones, n_test in ranked[:16]:
        print(f"    {name}: {describe(p, j, b, tones)} — saves {gain:.0f} bits of {n_test} ({p})")
    return {"coin": tot["coin"], "bias": tot["bias"], "full": tot["full"], **{p: tot[p] for p in PARTS}}


def selftest() -> None:
    """Synthetic streams with known structure: the decompiler must find each part, and nothing in a fair coin."""
    rng = np.random.default_rng(1)
    n = 65536
    t = np.arange(n)
    coin = rng.random((n, 2)) < 0.5
    p_tone = 0.5 + 0.05 * np.sin(2 * np.pi * 0.3975 * t + 1.0)
    tone = (rng.random(n) < p_tone)[:, None]
    a = rng.random(n) < 0.5
    pair = np.column_stack([a, np.where(rng.random(n) < 0.95, a, ~a)])
    mem = np.empty(n, bool)
    mem[0] = False
    u = rng.random(n)
    for k in range(1, n):
        mem[k] = u[k] < (0.55 if mem[k - 1] else 0.45)
    drift_p = 0.5 + 0.08 * np.sin(2 * np.pi * t / 20000)
    drift = (rng.random(n) < drift_p)[:, None]
    for label, S, part in [("coin", coin, None), ("tone", tone, "tones"), ("pair", pair, "chain"),
                           ("memory", mem[:, None], "memory"), ("drift", drift, "drift")]:
        r = decompile(S)
        gains = {p: sum(b["scores"][f"-{p}"] - b["scores"]["full"] for b in r["bits"].values()) for p in PARTS}
        best = max(gains, key=gains.get)
        saving = sum(b["scores"]["coin"] - b["scores"]["full"] for b in r["bits"].values())
        ok = (saving < 10 and max(gains.values()) < 10) if part is None else best == part
        print(f"  {label:6s}: saving {saving:8.1f} bits; parts " + ", ".join(f"{p} {g:+.1f}" for p, g in gains.items())
              + f"  -> {'ok' if ok else 'FAIL'}")
        assert ok, label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    paths = a.paths or sorted(glob.glob("runs/*.json"))
    runs = [(p, r) for p in paths if (r := load(p)) is not None]
    print(f"{len(runs)} runs with per-shot data (exploratory: the rules below were not fixed before the data)")
    for path, (data, keep) in runs:
        report(path, data, keep)


if __name__ == "__main__":
    main()
