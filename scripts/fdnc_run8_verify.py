"""Provenance of the eighth FDNC run (docs/kalai/run-8.md), written after the data; not part of its plan.

uv run python scripts/fdnc_run8_verify.py [runs/20261212-060207-fdnc_4-2-5-qi_Tuna-9.json]

Needs a Quantum Inspire login (`qi login`). Rebuilds the experiment from the plan's command, fetches every batch of the
run from QI again and checks: the files on the server are the code's (cQASM, after transpiling for Tuna-9), every
batch ran on Tuna-9, the batches hold no circuits of other experiments, the circuit names match the run file, and
counts and per-shot bits (their order too) match the run file. Prints when the first and the last batch were created
and finished on the server, for the timeline against the plan's commit.
"""

import asyncio
import json
import sys

import numpy as np

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import fetch_qi_batches, make_target, qi_circuit_files

PATH = sys.argv[1] if len(sys.argv) > 1 else "runs/20261212-060207-fdnc_4-2-5-qi_Tuna-9.json"

d = json.load(open(PATH))
# uv run qlab fdnc --triple 4,2,5 --rounds 1,2,4,6 --preps 0+,0- --phase-robust-bell --factorial 32 -s 8192 -t qi:Tuna-9
exp = X.fdnc((4, 2, 5), [1, 2, 4, 6], 4096, F.parse_preps("0+,0-"), True, False, False, 0, 16, "IXYZ", 0, (), 32)
t = make_target("qi:Tuna-9")
expected = qi_circuit_files(exp.circuits, t.backend, exp.transpile)
batches = [int(b) for b in d["job_ids"]]
res = fetch_qi_batches(batches, exp.circuits, expected=expected, backend_type_id=getattr(t.backend, "id", None))
names = [qc.name for qc in exp.circuits]
print("circuit names match the run file:", names == d["meta"]["settings"])
print("circuits built", len(names), "| in the run file", len(d["counts"]), "| batches", len(batches), "| found on QI",
      len(res.found), "| files rejected (differ from the code's)", res.rejected_files, "| pending", res.pending,
      "| circuits in the batches this experiment does not have", len(res.foreign))
same_counts = same_shots = 0
for qc, i in zip(exp.circuits, range(len(names)), strict=True):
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

asyncio.run(batch_times([batches[0], batches[-1]]))
