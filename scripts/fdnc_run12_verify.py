"""Provenance of the twelfth FDNC run (docs/kalai/run-12.md), named in its plan; run it after the collection.

uv run python scripts/fdnc_run12_verify.py runs/<the run 12 file>.json --frozen <PR opened, ISO UTC> [--discarded F]

Needs a Quantum Inspire login (`qi login`); do not run it while another process of ours talks to QI (a token refresh
here can invalidate the one that process holds). Rebuilds the experiment from the plan's command, fetches every batch
of the run from QI again and checks: the files on the server are the code's (cQASM, after transpiling for Tuna-9),
every batch ran on Tuna-9, the batches hold no circuits of other experiments, the circuit names match the run file,
and counts and per-shot bits (their order too) match the run file; the run file's meta (qi_resumed_from: circuit ->
batch it was read from) matches the server; the circuits ran in the plan's order (every send and rerun sends the
missing circuits in the plan's order and batching; a circuit sent again after a failed job is left out of this test).
Prints when the first and the last batch were created and finished on the server, and whether the first was created
after the plan was frozen on GitHub (--frozen: when the PR with the plan's commit was opened). Lists every batch of
this account on Tuna-9 created between the first and the last batch of the run that the run file does not list, with
how many of its circuits belong to this run: allowed are a batch never queued ('planned', all its jobs 'planned') and
a batch in the --discarded file (scripts/fdnc_run12_send.py's <ids file>.discarded) whose every circuit the run read
from another batch, at least one from an earlier one (the send script discards a batch with a circuit finished in an
earlier batch and sends its other circuits again, so those come later and are left out of the plan-order test).
--frozen needs a time zone (e.g. 2026-12-17T07:31:54Z); --discarded is required when that file exists. Exit 1 and a
line PROVENANCE FAILED if a check fails. Outcomes are not printed.
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np

from qlab import fdnc as F
from qlab.backends import fetch_qi_batches, qi_circuit_files, qi_provider
from qlab.cli.args import parser
from qlab.cli.build import _build

argv = sys.argv[1:]
if len(argv) not in (3, 5) or argv[1] != "--frozen" or (len(argv) == 5 and argv[3] != "--discarded"):
    raise SystemExit(__doc__)
PATH = argv[0]
_frozen = datetime.fromisoformat(argv[2].replace("Z", "+00:00"))
if _frozen.tzinfo is None:
    raise SystemExit("--frozen needs a time zone, e.g. 2026-12-17T07:31:54Z")
FROZEN = _frozen.astimezone(timezone.utc)
DISCARDED = set()
if len(argv) == 5:
    with open(argv[4]) as f:
        DISCARDED = {int(x) for x in f.read().replace("\n", "").split(",") if x}
RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "96", "--clean-drop",
       "-s", "32768", "-t", "qi:Tuna-9"]
failed: list[str] = []


def check(label: str, ok: bool) -> bool:
    if not ok:
        failed.append(label)
    return ok


def utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


d = json.load(open(PATH))
args = parser().parse_args(RUN)
args.experiment = args.command
exp = _build(args)
backend = qi_provider().get_backend(name="Tuna-9")
expected = qi_circuit_files(exp.circuits, backend, exp.transpile)
batches = [int(b) for b in d["job_ids"]]
backend_type_id = getattr(backend, "id", None)
if backend_type_id is None:
    raise SystemExit("Tuna-9's backend type id is unknown: the backend check would be skipped")
m_state = {k: v for k, v in d["meta"].get("m_state", {}).items() if not isinstance(v, (list, dict))}
print("run file: m_state", m_state, "| batches", len(batches), "| unique", check("unique batches",
                                                                                 len(set(batches)) == len(batches)))
check("run 12's settings in the run file", m_state.get("clean_record") is True and m_state.get("copies") == 96
      and d["meta"]["m_state"].get("drop") == {"min_clean": 100, "max_share": 0.1})
# fetch_qi_batches raises TargetError if a batch ran on another backend type than Tuna-9's, so getting here checks it
res = fetch_qi_batches(batches, exp.circuits, expected=expected, backend_type_id=backend_type_id)
names = [qc.name for qc in exp.circuits]
print("circuit names match the run file:", check("names", names == d["meta"]["settings"]))
print("circuits built", len(names), "| in the run file", len(d["counts"]), "| batches", len(batches), "| found on QI",
      len(res.found), "| files rejected (differ from the code's)", res.rejected_files, "| pending", res.pending,
      "| circuits in the batches this experiment does not have", len(res.foreign))
check("every circuit found", len(res.found) == len(names) == len(d["counts"]))
check("no rejected, pending or foreign", not res.rejected_files and not res.pending and not res.foreign)
same_counts = same_shots = 0
for i, qc in enumerate(exp.circuits):
    r = res.found.get(qc.name)
    if r is None:
        print("missing", qc.name)
        continue
    same_counts += r.counts == d["counts"][i]
    same_shots += bool(np.array_equal(F.bits_from_strings(r.bitstrings, qc.num_clbits), F.unpack(d["shots"][i])))
print("counts equal", same_counts, "| shots equal (order too)", same_shots, "of", len(names))
check("counts and shots equal", same_counts == same_shots == len(names))
print(f"notes from the fetch: {len(res.notes)}", *[f"\n  {n}" for n in res.notes[:10]])

src = {n: int(b) for n, b in res.source.items()}
resumed = {n: int(b) for n, b in d["meta"].get("qi_resumed_from", {}).items()}
read = set(resumed.values())
cut = max(batches.index(b) for b in read) + 1 if read else 0  # the collection's own batches follow the listed ones
sent_by_collect = batches[cut:]
print("listed batches nothing was taken from:", [b for b in batches[:cut] if b not in read])
print("meta qi_resumed_from:", len(resumed), "circuits from", len(read), "batches | equals the server's:",
      check("meta = server", all(src.get(n) == b for n, b in resumed.items())),
      "| the collection sent", len(sent_by_collect), "batches itself; its circuits are there:",
      check("rest from the collection's batches", all(src[n] in sent_by_collect for n in set(src) - set(resumed))),
      "| those are the last in the run file:",
      check("collection's batches last", batches[len(batches) - len(sent_by_collect):] == sent_by_collect))
# A circuit whose earlier job failed, was cancelled, ran another file or lacked per-shot data was sent again later
# (match_qi_jobs notes "...; it will be submitted again"): leave those out, the rest keep the plan's order.
resent = {n.split(": ", 1)[1].split(" ", 1)[0] for n in res.notes if "submitted again" in n}
if DISCARDED:  # circuits of a discarded batch that were sent again come after later circuits of the plan
    _spec = importlib.util.spec_from_file_location("run11_submit",
                                                   Path(__file__).with_name("fdnc_run11_submit_missing.py"))
    run11 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(run11)
    resent |= {r.name for r in run11.list_jobs(sorted(DISCARDED), backend_type_id)}
idx = [batches.index(src[n]) for n in names if n in src and n not in resent]
print("circuits ran in the plan's order (no circuit sent twice):", check("plan order", idx == sorted(idx)),
      f"| sent again after a failed job: {len(resent)}")


async def batch_times(ids):
    from compute_api_client import ApiClient, BatchJobsApi, FilesApi, JobsApi
    from qi2_shared.client import config
    from qi2_shared.pagination import PageReader

    async with ApiClient(config()) as client:
        api, jobs_api, files_api = BatchJobsApi(client), JobsApi(client), FilesApi(client)
        got = {}
        for bid in ids:
            b = (await PageReader().get_all(api.read_batch_jobs_batch_jobs_get, id=bid))[0]
            got[bid] = b
            print(f"batch {bid} ({batches.index(bid) + 1} of {len(batches)}): created {b.created_on}, "
                  f"finished {getattr(b, 'finished_at', None)}, {b.status}")
        first = utc(got[ids[0]].created_on)
        print("  first created after the plan was frozen on GitHub:", check("after the freeze", first > FROZEN),
              f"({(first - FROZEN).total_seconds():.0f} s after)")
        last, user = utc(got[ids[-1]].created_on), got[ids[0]].user_id
        # Every batch of this account on Tuna-9 created in the run's window, newest first, page by page until older
        # than it; if the server ever returns them out of order, read every page.
        listed, unlisted, page, prev, ordered = set(batches), {}, 1, None, True
        while True:
            p = await api.read_batch_jobs_batch_jobs_get(page=page, size=100, sort_by="-created_on",
                                                          backend_type_id=backend_type_id)
            older = False
            for b in p.items:
                c = utc(b.created_on)
                ordered = ordered and (prev is None or c <= prev)
                prev = c
                if c < first - timedelta(seconds=1):
                    older = True
                elif c <= last + timedelta(seconds=1) and b.id not in listed and b.user_id == user:
                    unlisted[b.id] = b  # a page shift while reading may return a batch twice
            page += 1
            if (older and ordered) or not p.items or (p.pages is not None and page > p.pages):
                break
        ours = set(names)
        for b in unlisted.values():
            jobs = await PageReader().get_all(jobs_api.read_jobs_jobs_get, batch_job_id=b.id)
            got_names = [(await files_api.read_file_files_id_get(id=job.file_id)).name for job in jobs]
            hits = sum(n in ours for n in got_names)
            status = getattr(b.status, "value", b.status)
            # A connection that broke while a batch was being created can leave it 'planned': never queued, never
            # run, so its circuits did not run twice.
            never_queued = status == "planned" and all(getattr(j.status, "value", j.status) == "planned" for j in jobs)
            # A batch discarded by the send script's rule: every circuit read from another batch, one from an earlier.
            read_from = [src[n] for n in got_names if n in src]
            duplicate = (b.id in DISCARDED and len(read_from) == len(got_names) and any(x < b.id for x in read_from))
            print(f"  not in the run file: batch {b.id}, created {b.created_on}, {status}, {len(jobs)} jobs, "
                  f"{hits} of them circuits of this run{', created but never queued' if never_queued else ''}"
                  f"{', discarded: its circuits read from other batches' if duplicate else ''}")
            check(f"batch {b.id} holds circuits of this run", hits == 0 or never_queued or duplicate)
        print(f"batches of this account on Tuna-9 created between the first and the last batch of the run and not "
              f"in the run file: {len(unlisted)} (listing in order: {ordered}, pages read {page - 1})")


asyncio.run(batch_times([batches[0], batches[-1]]))
if failed:
    print("PROVENANCE FAILED:", "; ".join(failed))
    sys.exit(1)
print("PROVENANCE OK")
