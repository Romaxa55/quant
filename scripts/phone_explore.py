"""Exploratory checks of a `qlab phone` run, made after its data (docs/everett-phone.md); not part of the plan's reading.

uv run python scripts/phone_explore.py runs/20261211-032536-phone-qi_Tuna-9.json

1. The six-qubit parity at each phase and its full spectrum: seven phases on [0, pi) separate the frequencies
   0, +-2, +-4, +-6. A rotation going the other way on one qubit would move the target pair's signal to 4 or 2;
   a phase drifting between circuits would leave large parities at random phases.
2. The measured family's Z circuit: Q's mid-circuit result (classical bit 6) against the paper P and the friend's
   memory F at the end. Ideally P equals the record and F is its opposite in every shot.
"""

import cmath
import json
import math
import sys

from qlab import phone as P


def spectrum(fams) -> None:
    ph = P.phases()
    for name in P.FAMILIES:
        par = fams[name].parity
        print(f"{name:12s} parity per phase: " + " ".join(f"{p:+.4f}" for p in par))
        for freq in (0, 2, 4, 6):
            comp = sum(p * cmath.exp(-1j * freq * x) for p, x in zip(par, ph, strict=True)) / len(ph)
            print(f"   frequency {freq}: |amplitude| {abs(comp):.4f}, phase {math.degrees(cmath.phase(comp)):+.1f} deg")


def mid_record(counts: dict[str, int]) -> None:
    roles = {r: i for i, r in enumerate(P.MEASURED)}
    n = sum(counts.values())

    def bit(key: str, j: int) -> int:
        k = key.replace(" ", "")
        if len(k) > 7:
            raise ValueError(f"counts key {key!r} has more than 7 classical bits")
        return int(k.zfill(7)[-1 - j])  # classical bit 0 is rightmost, as in phone._bits; bit 6 = Q mid-circuit

    paper = sum(c for k, c in counts.items() if bit(k, roles["P"]) == bit(k, 6))
    memory = sum(c for k, c in counts.items() if bit(k, roles["F"]) != bit(k, 6))
    both = sum(c for k, c in counts.items() if bit(k, roles["P"]) == bit(k, 6) != bit(k, roles["F"]))
    print(f"measured family, {n} shots: paper = mid-circuit record {paper / n:.4f}, "
          f"friend's memory F = opposite of the record {memory / n:.4f}, both {both / n:.4f}")


def main(path: str) -> None:
    run = json.load(open(path))
    fams, _, _ = P.analyze_counts(run["counts"])
    spectrum(fams)
    names = [qc.name for qc in P.plan(P.DEFAULT_LAYOUT)]
    mid_record(run["counts"][names.index("phone-measured-z")])


if __name__ == "__main__":
    main(sys.argv[1])
