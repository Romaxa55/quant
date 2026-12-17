"""Eleventh FDNC run (docs/kalai/run-11.md) after two breaks: send the circuits that never ran, without their outcomes.

uv run python scripts/fdnc_run11_submit_missing.py <file with the comma-separated batch ids> [--dry-run]

--dry-run stops after counting what would be sent.

The plan's command broke while sending (2026-12-16T08:38:19Z, a network error at batch 32 of 436); its resume with
--qi-batches was stopped at 18:44:36Z after 206 batches (another session on this Mac freed memory: the resume holds
every shot it has received, about 1.4 MB per circuit). This script sends the rest without holding outcomes: it reads
the jobs of the listed batches (circuit name, status and the cQASM file, no results), sends every circuit of the
plan that is neither finished with the code's own file nor still queued or running, in the batches qlab would send
(BackendTarget.run), and writes each new batch id to the file (atomically) as soon as the batch exists. It keeps at
most 5 of our batches in Tuna-9's queue, like scripts/fdnc_run9_submit_missing.py whose helpers it uses, and waits
at the end until no job of its batches is planned or running (the test the collection applies). Afterwards the
plan's command with --qi-batches <all ids in the file> downloads every circuit, saves the run and prints the
analysis; a finished job without per-shot data (seen only there) is sent again by that command. Outcomes are not
read here.

The send of 2026-12-16T19:00Z ran this script as it was before its review. The review's fixes change the waiting and
the checks only, not what is sent: the final wait on job statuses instead of batch statuses (a batch may sit in
'planned', which the slot count does not see), a fresh login after an expired one there, retries of the reading,
TargetError as a failure a rerun repeats, and the check that the circuits to send transpile to the plan's files.

Exit 0: every circuit was sent and every batch finished. Exit 2: stopped after a failure that a rerun can fix (the file
lists every batch known to exist). Exit 3: a failure a rerun repeats (foreign circuits, a circuit finished twice, more
missing than the breaks left, a batch not found or on another backend, circuits that transpile to other files than
the plan's, another submitter holding the lock): look by hand.
"""

import fcntl
import importlib.util
import sys
import time
from pathlib import Path

from qlab.backends import QIJobRecord, TargetError, _transpile, qi_circuit_files, qi_provider
from qlab.cli.args import parser
from qlab.cli.build import _build

_spec = importlib.util.spec_from_file_location("run9_submit", Path(__file__).with_name("fdnc_run9_submit_missing.py"))
run9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run9)

RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "64", "--clean-record",
       "-s", "32768", "-t", "qi:Tuna-9"]
MISSING_MAX = 1146  # 2176 circuits, 1030 in the 206 batches sent before the second break (2026-12-16T18:44Z)
SLOT_POLL_S = 20
REFUSED_MAX_S = 300
QUEUE_MAX = 5  # QI's limit of our batches queued at once on Tuna-9 (HTTP 429, 2026-12-15)
READ_TRIES = 3
say = run9.say


def list_jobs(batch_ids: list[int], backend_type_id: int, files: bool = True) -> list[QIJobRecord]:
    """Every job of the batches: name, status and file, as fetch_qi_batches reads them, but no results.

    files=False reads the statuses only (name and file left empty)."""
    from compute_api_client import ApiClient, BatchJobsApi, FilesApi, JobsApi
    from qi2_shared.client import config
    from qi2_shared.pagination import PageReader
    from qi2_shared.utils import run_async

    async def fetch() -> list[QIJobRecord]:
        records: list[QIJobRecord] = []
        async with ApiClient(config()) as client:
            batch_api, jobs_api, files_api = BatchJobsApi(client), JobsApi(client), FilesApi(client)
            for bid in batch_ids:
                batches = await PageReader().get_all(batch_api.read_batch_jobs_batch_jobs_get, id=int(bid))
                if not batches:
                    raise TargetError(f"batch {bid} not found in this Quantum Inspire account")
                if batches[0].backend_type_id != backend_type_id:
                    raise TargetError(f"batch {bid} ran on backend type {batches[0].backend_type_id}, "
                                      f"Tuna-9 is backend type {backend_type_id}")
                for job in await PageReader().get_all(jobs_api.read_jobs_jobs_get, batch_job_id=int(bid)):
                    if not files:
                        records.append(QIJobRecord(int(bid), job.id, "", job.status.value, ""))
                        continue
                    file = await files_api.read_file_files_id_get(id=job.file_id)
                    records.append(QIJobRecord(int(bid), job.id, file.name or "", job.status.value, file.content))
        return records

    return run_async(fetch())


def main() -> int:
    path = sys.argv[1]
    lock = open(f"{path}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"error: another submitter holds {path}.lock")
        return 3
    ids = run9.read_ids(path)
    args = parser().parse_args(RUN)
    args.experiment = args.command  # as qlab.cli.app.main does
    exp = _build(args)
    shots = args.shots or exp.shots
    backend = qi_provider().get_backend(name="Tuna-9")
    bt = backend.get_backend_type()
    shots = min(shots, backend.max_shots or shots)
    expected = qi_circuit_files(exp.circuits, backend, exp.transpile)
    say(f"{len(exp.circuits)} circuits x {shots} shots; reading the jobs of batches {ids[0]}..{ids[-1]} ({len(ids)})")
    records = None
    for attempt in range(1, READ_TRIES + 1):
        try:
            records = list_jobs(ids, backend.id)
            break
        except TargetError as exc:
            say(f"error: reading the batches: {exc}")
            return 3
        except Exception as exc:
            say(f"reading the batches failed ({type(exc).__name__}: {str(exc)[:200]}), attempt {attempt} of "
                f"{READ_TRIES}")
            run9.status(backend)  # rereads the token file after an expired login
            if attempt < READ_TRIES:
                time.sleep(run9.POLL_S)
    if records is None:
        say("error: could not read the batches")
        return 2
    names = {qc.name for qc in exp.circuits}
    done: dict[str, int] = {}
    pending: set[str] = set()
    foreign = rejected = again = 0
    for r in records:  # the same tests as qlab.backends.match_qi_jobs, minus the per-shot data
        if r.name not in names:
            foreign += 1
            say(f"batch {r.batch} job {r.job}: circuit {r.name!r} is not part of this experiment")
        elif r.status in ("planned", "running"):
            pending.add(r.name)
        elif r.status != "completed":
            again += 1
            say(f"batch {r.batch} job {r.job}: {r.name} is {r.status}; it will be sent again")
        elif r.content != expected[r.name]:
            rejected += 1
            say(f"batch {r.batch} job {r.job}: {r.name} ran a different file; it will be sent again")
        elif r.name in done:
            say(f"error: {r.name} finished in batch {done[r.name]} and again in batch {r.batch}")
            return 3
        else:
            done[r.name] = r.batch
    missing = [qc for qc in exp.circuits if qc.name not in done and qc.name not in pending]
    say(f"jobs {len(records)}: finished with the code's file {len(done)}, queued or running {len(pending)}, "
        f"failed or cancelled {again}, other files {rejected}; to send {len(missing)}")
    if foreign or len(missing) > MISSING_MAX:
        say(f"error: foreign {foreign}, to send {len(missing)} (at most {MISSING_MAX}): not sending, look by hand")
        return 3
    if "--dry-run" in sys.argv[2:]:
        return 0

    # The batches qlab would send: BackendTarget.run with QI's max_jobs_per_batch_job and the experiment's max_batch.
    parts = []
    if missing:
        isa = _transpile(missing, backend, exp.transpile)
        from qiskit_quantuminspire import cqasm

        differ = [qc.name for qc in isa if cqasm.dumps(qc) != expected[qc.name]]
        if differ:  # transpiling the subset gave other files than transpiling all circuits: collection would refuse
            say(f"error: {len(differ)} missing circuits transpile to other files than the plan's (e.g. {differ[0]})")
            return 3
        chunk = bt.max_jobs_per_batch_job or len(isa)
        if exp.max_batch:
            if chunk < min(exp.max_batch, len(isa)):
                say(f"error: Tuna-9 takes at most {chunk} circuits per batch, the plan keeps groups of {exp.max_batch}")
                return 3
            chunk = min(chunk, exp.max_batch)
        parts = [isa[i:i + chunk] for i in range(0, len(isa), chunk)]

    st = run9.wait_online(backend, None)
    if run9.read_ids(path) != ids:
        say(f"error: {path} changed while reading the batches: another submitter? not sending")
        return 3
    say(f"Tuna-9 {st}: creating {len(parts)} batches")
    n = 0
    created: list[int] = []
    waiting_slot = False
    check_failed = ""
    refused = 0
    while n < len(parts):
        part = parts[n]
        queued, why = run9.our_queue(backend.id, set(run9.read_ids(path)))
        if why != check_failed:
            say(f"slot check failed ({why}); relying on QI's 429" if why else "slot check works again")
            check_failed = why
        if queued is not None and queued >= QUEUE_MAX:
            if not waiting_slot:
                say(f"batch {n + 1} of {len(parts)}: {queued} of our batches queued or running; waiting for a slot")
                waiting_slot = True
            time.sleep(SLOT_POLL_S)
            continue
        try:
            job = backend.run(part, shots=shots, memory=exp.memory)
        except RuntimeError as exc:
            if "can't be submitted" in str(exc):  # QIBackend.run refuses before creating anything
                say(f"batch {n + 1} of {len(parts)} not created: {exc}; waiting")
                waiting_slot = False
                run9.wait_online(backend, "offline")
                continue
            raise_text = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            if run9.queue_full(exc):  # refused at batch creation (2026-12-15: no batch left behind): retry is safe
                pause = min(SLOT_POLL_S * 2 ** refused, REFUSED_MAX_S)
                refused += 1
                say(f"batch {n + 1} of {len(parts)}: QI says the queue is full while we count {queued} "
                    f"(refusal {refused}, one empty project each); retrying in {pause} s")
                time.sleep(pause)
                continue
            raise_text = f"{type(exc).__name__}: {exc}"
        else:
            waiting_slot = False
            refused = 0
            bid = str(job.batch_job_id)
            say(f"created batch {bid} ({n + 1} of {len(parts)}, {len(part)} circuits)")
            run9.append_id(path, bid)
            created.append(int(bid))
            n += 1
            continue
        say(f"error: creating batch {n + 1} of {len(parts)}: {raise_text}; the batches created before it are in "
            f"{path}. A network error may come after the platform accepted the batch: then it runs but is not "
            "listed; look for it before a rerun, which would send its circuits again")
        return 2

    # The collection (qlab.cli.run._resume_qi) stops if a job is planned or running: wait on the same test, over the
    # batches created here and those that had such jobs at the start.
    watch = sorted({r.batch for r in records if r.status in ("planned", "running")} | set(created))
    say(f"all {len(parts)} batches created; waiting until no job of {len(watch)} batches is planned or running")
    last = None
    while watch:
        try:
            recs = list_jobs(watch, backend.id, files=False)
        except TargetError as exc:
            say(f"error: checking the jobs: {exc}")
            return 3
        except Exception as exc:
            why = f"checking the jobs failed ({type(exc).__name__}: {str(exc)[:120]}); retrying"
            if why != last:
                say(why)
                last = why
            run9.status(backend)  # rereads the token file after an expired login
            time.sleep(run9.POLL_S)
            continue
        watch = sorted({r.batch for r in recs if r.status in ("planned", "running")})
        if watch:
            why = f"{len(watch)} batches still have planned or running jobs"
            if why != last:
                say(why)
                last = why
            time.sleep(run9.POLL_S)
    say(f"every batch finished; collect with qlab fdnc ... --qi-batches $(cat {path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
