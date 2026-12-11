"""Is E's readout in a ladder run good enough for rule 6? (docs/everett-ladder.md, «Второй прогон»)

Written before the second ladder run, after q0's readout broke in the first one. It only reads the run file and
prints PASS/FAIL for each of the three checks; it does not touch the ladder's rules or verdicts.

    uv run python scripts/ladder_e_ok.py runs/<ladder run>.json
"""

from __future__ import annotations

import json
import sys

from qlab import ladder as LD

READOUT_MAX = 0.1  # E's P(1|0) and P(0|1) in the two readout circuits
E_STEP_RANGE = (0.2, 0.8)  # share of E = 1 in every circuit of a step with E (E in |+>, then CX(Q,E))
NO_E_MAX = 0.1  # share of E = 1 in every circuit of a step without E (E untouched in |0>): q0's P(1|0)


def e_share(counts: dict[str, int]) -> float:
    n = sum(counts.values())
    return sum(v for k, v in counts.items() if LD.bits(k)[LD.E_BIT] == 1) / n


def step_of(name: str) -> str:
    """'ladder-phone-l-p26' -> 'phone-l', 'ladder-3e-z' -> '3e', 'ladder-readout-1' -> 'readout'."""
    body, last = name.removeprefix("ladder-").rsplit("-", 1)
    if body == "readout":
        return "readout"
    if last != "z" and not (last.startswith("p") and last[1:].isdigit()):
        raise ValueError(f"not a ladder circuit name: {name!r}")
    return body


def check(names: list[str], counts: list[dict[str, int]], j: int) -> tuple[bool, list[str]]:
    by_step: dict[str, list[tuple[str, float]]] = {}
    for name, c in zip(names, counts, strict=True):
        by_step.setdefault(step_of(name), []).append((name, e_share(c)))
    lines: list[str] = []
    if set(by_step) != {*LD.STEPS, "readout"} or any(len(by_step[s]) != j + 1 for s in LD.STEPS) \
            or len(by_step["readout"]) != 2:
        return False, ["FAIL: the run does not have the ladder's plan (12 steps x (1 + j) circuits + 2 readout)"]

    ro = dict(by_step["readout"])
    p10, p01 = ro["ladder-readout-0"], 1 - ro["ladder-readout-1"]
    ok1 = p10 <= READOUT_MAX and p01 <= READOUT_MAX
    lines.append(f"{'PASS' if ok1 else 'FAIL'} 1. readout: E P(1|0) {p10:.3f}, P(0|1) {p01:.3f} (each <= {READOUT_MAX})")

    lo, hi = E_STEP_RANGE
    with_e = [x for s, st in LD.STEPS.items() if st.env for x in by_step[s]]
    bad = [(n, v) for n, v in with_e if not lo <= v <= hi]
    vals = [v for _, v in with_e]
    lines.append(f"{'FAIL' if bad else 'PASS'} 2. {len(with_e)} circuits of steps with E: share of E = 1 "
                 f"{min(vals):.3f}..{max(vals):.3f} (each in [{lo}, {hi}])")
    lines += [f"     {n}: {v:.3f}" for n, v in bad]

    no_e = [x for s, st in LD.STEPS.items() if not st.env for x in by_step[s]]
    bad3 = [(n, v) for n, v in no_e if v > NO_E_MAX]
    vals = [v for _, v in no_e]
    lines.append(f"{'FAIL' if bad3 else 'PASS'} 3. {len(no_e)} circuits of steps without E: share of E = 1 "
                 f"{min(vals):.3f}..{max(vals):.3f} (each <= {NO_E_MAX})")
    lines += [f"     {n}: {v:.3f}" for n, v in bad3]

    good = ok1 and not bad and not bad3
    lines.append("E's readout is good enough for rule 6" if good else
                 "E's readout is NOT good enough: this run does not count for rule 6")
    return good, lines


def main(path: str) -> int:
    with open(path) as f:
        run = json.load(f)
    if run.get("experiment") != "ladder":
        print(f"error: {path} is not a ladder run", file=sys.stderr)
        return 2
    good, lines = check(run["meta"]["circuits"], run["counts"], run["meta"]["phases"])
    print("\n".join(lines))
    return 0 if good else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
