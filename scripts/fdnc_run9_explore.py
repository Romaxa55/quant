"""Ninth FDNC run (docs/kalai/run-9.md), exploratory, written after the data; not part of its plan.

uv run python scripts/fdnc_run9_explore.py [runs/20261215-224152-fdnc_4-2-5-qi_Tuna-9.json]

Tuna-9 went offline after 850 of the 1024 circuits (12 December) and the other 174 ran on 15 December. The day of a
circuit is taken from its batch in the run file (meta.qi_resumed_from): batches from 1001615 on ran on 15 December.
The circuits run in a shuffled order, so the late ones are spread over the families by chance, not evenly. Prints:
1. how many circuits of each family and k ran on 15 December, with a chi-square of the late share over the cells;
2. the plan's analysis on 12 December alone. The analysis pairs the two preparations copy by copy, so a copy is kept
   only if both its preparations ran that day (15 December alone has too few such copies). In the full run copy t of
   every family has the same pattern of M; that match is kept too in (b), where copy t at k is kept only if every
   family has it at that k;
3. the descriptive lines of each day alone (M's record against its pattern, P(1) of the read qubit per round).
"""

import collections
import re
import sys

from qlab import fdnc as F
from qlab.fdnc.data import load_run

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261215-224152-fdnc_4-2-5-qi_Tuna-9.json"
FIRST_AFTER = 1001615  # the first batch after the outage

settings, bits, triple, data = load_run(PATH)
batch_of = data["meta"]["qi_resumed_from"]
window = data["meta"].get("window")
names = [s.name for s in settings]
late_names = {n for n in names if int(batch_of[n]) >= FIRST_AFTER}
days = {"12 December": set(names) - late_names, "15 December": late_names}
print(f"{len(days['12 December'])} circuits ran on 12 December, {len(late_names)} on 15 December "
      f"(batches from {FIRST_AFTER} on)")


def cell(name: str) -> tuple[str, int]:
    m = re.match(r"fdnc-(.+)-k(\d+)-0[+-]-t\d+$", name)
    return (m.group(1), int(m.group(2))) if m else (name, -1)


print("\n1. Circuits run on 15 December, per family and k (late / all):")
every = collections.Counter(cell(n) for n in names)
late = collections.Counter(cell(n) for n in late_names)
share = len(late_names) / len(names)
for c in sorted(every):
    print(f"   {c[0]:8s} k={c[1]}  {late[c]:3d} / {every[c]:3d}")
for fam in sorted({c[0] for c in every}):
    n_all = sum(v for c, v in every.items() if c[0] == fam)
    n_late = sum(v for c, v in late.items() if c[0] == fam)
    print(f"   {fam:8s} all k: {n_late:3d} / {n_all:3d} ({n_late / n_all:.1%})")
chi2 = sum((late[c] - every[c] * share) ** 2 / (every[c] * share * (1 - share)) for c in every)
print(f"   late share {share:.3f}; chi-square of the late share over the {len(every)} cells {chi2:.1f} "
      f"({len(every) - 1} dof)")

group = collections.defaultdict(set)
for s in settings:
    group[(s.variant, s.rounds, s.instance)].add((s.sa, s.sb))


def whole_copies(part: set[str]) -> set[tuple[str, int, int]]:
    ran = collections.defaultdict(set)
    for s in settings:
        if s.name in part:
            ran[(s.variant, s.rounds, s.instance)].add((s.sa, s.sb))
    return {g for g, p in ran.items() if p == group[g]}


def show(copies: set[tuple[str, int, int]]) -> None:
    per = collections.Counter((v, k) for v, k, _ in copies)
    print("   copies per family and k: " + ", ".join(f"{v} k={k}: {n}" for (v, k), n in sorted(per.items())))
    pick = [(s, b) for s, b in zip(settings, bits, strict=True) if (s.variant, s.rounds, s.instance) in copies]
    print(f"   {len(pick)} circuits")
    for line in F.analyze([s for s, _ in pick], [b for _, b in pick], triple, window).lines:
        print("   " + line)


early_copies = whole_copies(days["12 December"])
print(f"\n   copies with both preparations on 15 December: {len(whole_copies(days['15 December']))} (too few to analyse)")
print("\n2a. The plan's analysis on 12 December: copies with both preparations that day")
show(early_copies)
families = sorted({v for v, k, _ in early_copies if v != "spam"})
matched = {(v, k, t) for v, k, t in early_copies
           if v == "spam" or all((f, k, t) in early_copies for f in families)}
print(f"\n2b. The same, keeping copy t at k only if all of {', '.join(families)} have it that day")
show(matched)

print("\n3. Each day alone, descriptive lines only (the families' lam are not computed on a split day):")
for day, part in days.items():
    pick = [(s, b) for s, b in zip(settings, bits, strict=True) if s.name in part]
    lines = F.analyze([s for s, _ in pick], [b for _, b in pick], triple, window).lines
    print(f"   {day}: {len(pick)} circuits")
    for line in lines:
        if "P(1) in rounds" in line or "where its pattern gives" in line or line.startswith("No-gate diagnostic"):
            print("   " + line)
