"""Provenance of the tenth FDNC run (docs/kalai/run-10.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run10_verify.py [runs/20261216-105714-fdnc_4-2-5-qi_Tuna-9.json]

Needs a Quantum Inspire login (`qi login`). Rebuilds the experiment from the plan's command, fetches every batch of the
run from QI again and checks: the files on the server are the code's (cQASM, after transpiling for Tuna-9), every
batch ran on Tuna-9, the batches hold no circuits of other experiments, the circuit names match the run file, and
counts and per-shot bits (their order too) match the run file. Prints when the first and the last batch were created
and finished on the server, and whether the first was created after the plan was frozen on GitHub (PR #44 opened at
2026-12-15T19:04:44Z on the plan's commit 24675d9). Outcomes are not printed.
"""

import asyncio
import json
import sys
from datetime import datetime, timezone

import numpy as np

from qlab import fdnc as F
from qlab.backends import fetch_qi_batches, make_target, qi_circuit_files
from qlab.cli.args import parser
from qlab.cli.build import _build

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261216-105714-fdnc_4-2-5-qi_Tuna-9.json"
RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "32",
       "-s", "32768", "-t", "qi:Tuna-9"]
FROZEN = datetime(2026, 12, 15, 19, 4, 44, tzinfo=timezone.utc)  # PR #44 opened with the frozen plan

d = json.load(open(PATH))
args = parser().parse_args(RUN)
args.experiment = args.command
exp = _build(args)
t = make_target("qi:Tuna-9")
expected = qi_circuit_files(exp.circuits, t.backend, exp.transpile)
batches = [int(b) for b in d["job_ids"]]
backend_type_id = getattr(t.backend, "id", None)
if backend_type_id is None:
    raise SystemExit("Tuna-9's backend type id is unknown: the backend check would be skipped")
# fetch_qi_batches raises TargetError if a batch ran on another backend type than Tuna-9's, so getting here checks it
res = fetch_qi_batches(batches, exp.circuits, expected=expected, backend_type_id=backend_type_id)
names = [qc.name for qc in exp.circuits]
print("circuit names match the run file:", names == d["meta"]["settings"])
print("circuits built", len(names), "| in the run file", len(d["counts"]), "| batches", len(batches), "| found on QI",
      len(res.found), "| files rejected (differ from the code's)", res.rejected_files, "| pending", res.pending,
      "| circuits in the batches this experiment does not have", len(res.foreign))
same_counts = same_shots = 0
for i, qc in enumerate(exp.circuits):
    r = res.found.get(qc.name)
    if r is None:
        print("missing", qc.name)
        continue
    same_counts += r.counts == d["counts"][i]
    same_shots += bool(np.array_equal(F.bits_from_strings(r.bitstrings, qc.num_clbits), F.unpack(d["shots"][i])))
print("counts equal", same_counts, "| shots equal (order too)", same_shots, "of", len(names))
for n in res.notes[:5]:
    print("note:", n)


async def batch_times(ids):
    from compute_api_client import ApiClient, BatchJobsApi
    from qi2_shared.client import config
    from qi2_shared.pagination import PageReader

    async with ApiClient(config()) as client:
        api = BatchJobsApi(client)
        for bid in ids:
            b = (await PageReader().get_all(api.read_batch_jobs_batch_jobs_get, id=bid))[0]
            print(f"batch {bid}: created {b.created_on}, finished {getattr(b, 'finished_at', None)}, {b.status}")
            if bid == ids[0]:
                created = b.created_on if b.created_on.tzinfo else b.created_on.replace(tzinfo=timezone.utc)
                print("  created after the plan was frozen on GitHub:", created > FROZEN,
                      f"({(created - FROZEN).total_seconds():.0f} s after)")

asyncio.run(batch_times([batches[0], batches[-1]]))
