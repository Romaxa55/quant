"""Before the ninth FDNC run is frozen (docs/kalai/run-9.md): does the QI server accept the circuits with a qubit read
every round and only a short wait between its readings? Tuna-9 rejects two readings of one qubit with no operation
between them (docs/tuna9-notes.md, QI 977791), and the client then fails the whole batch.

uv run python scripts/fdnc_run9_accept.py [shots]

Sends three circuits of the plan at k = 6 (rx-zq7, rx-zq3, and an rx-zm copy whose pattern keeps M in |0>, so only
wait(10) stands between M's readings), 64 shots each, and prints only whether each came back and with how many shots.
Their outcomes are not printed, saved or analysed. Needs a QI login.
"""

import sys

from qlab import fdnc as F
from qlab.backends import make_target

TRIPLE = (4, 2, 5)
SHOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def main() -> None:
    plan = F.plan_readout((2, 4, 6), 32, (7, 3))
    zero = next(s for s in plan if s.variant == "rx-zm" and s.rounds == 6 and not any(s.m_pattern))
    picks = [next(s for s in plan if s.variant == v and s.rounds == 6) for v in ("rx-zq7", "rx-zq3")] + [zero]
    n = F.width(TRIPLE, plan)
    circuits = [F.circuit(s, TRIPLE, n) for s in picks]
    ex = make_target("qi:Tuna-9").run(circuits, SHOTS, transpile_options=F.transpile_options(TRIPLE, n))
    print(f"batch {','.join(ex.job_ids)} on {ex.backend}")
    for s, r in zip(picks, ex.results, strict=True):
        print(f"  {s.name}: accepted, {r.shots} shots back")


if __name__ == "__main__":
    main()
