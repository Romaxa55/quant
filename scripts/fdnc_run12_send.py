"""Twelfth FDNC run (docs/kalai/run-12.md): send the plan's circuits to Tuna-9 without downloading their outcomes.

uv run python scripts/fdnc_run12_send.py <file for the comma-separated batch ids> [--dry-run]
uv run python scripts/fdnc_run12_send.py <file> --orphans [--add]

Run 11 sent most of its circuits this way after two breaks (scripts/fdnc_run11_submit_missing.py): at most 5 of our
batches in Tuna-9's queue at once, about 21.5 s per circuit with the queue against 25-36 s for qlab's own path (one
batch at a time), and nothing held in memory while it runs. Run 12 is sent this way from the start. The file lists the
batches created so far (empty or missing at the start); each new batch id is written to it (atomically) as soon as the
batch exists. A rerun after a break reads the jobs of the listed batches (circuit name, status and the cQASM file, no
results) and sends every circuit of the plan that is neither finished with the code's own file nor still queued or
running, in the batches qlab would send (BackendTarget.run). Before sending, the cQASM file of every circuit to send is
checked against what the code builds for the plan's command. At the end it waits until no job of the batches is planned
or running (the test the collection applies). Then the plan's command with --qi-batches <the ids in the file> downloads
every circuit, saves the run and prints the analysis. Outcomes are not read here.

--dry-run stops after counting what would be sent (and what would be discarded, below); it writes no batch ids (only
the lock file).

Breaks, by the plan (docs/kalai/run-12.md, "Прогон"):
- A circuit finished with the code's file in two batches (a batch created during a network error, found and listed
  after its circuits were sent again): the earlier batch is kept. Batches are taken in the order of their ids; a batch
  holding a circuit already finished in an earlier one is moved, whole, from the file to <file>.discarded before any
  outcome is read, and its other circuits are sent again unless finished elsewhere.
- --orphans lists the batches of this account on Tuna-9 created since the first batch in the file and not in the file
  or in <file>.discarded, with their status and circuits. --add appends to the file those that were queued (queued,
  reserved, running or finished) and hold only circuits of this run; a batch still 'planned' was never queued (the
  connection broke between creating it and queueing it) and is not added: its circuits are sent again.

Exit 0: every circuit was sent and every batch finished. Exit 2: stopped after a failure that a rerun can fix (the file
lists every batch known to exist). Exit 3: a failure a rerun repeats (foreign circuits, a circuit finished twice, a
batch not found or on another backend, circuits that transpile to other files than the plan's, another sender holding
the lock): look by hand.
"""

import fcntl
import importlib.util
import os
import sys
import time
from pathlib import Path

from qlab.backends import TargetError, _transpile, qi_circuit_files, qi_provider
from qlab.cli.args import parser
from qlab.cli.build import _build


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run9 = _load("run9_submit", "fdnc_run9_submit_missing.py")
run11 = _load("run11_submit", "fdnc_run11_submit_missing.py")

RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6,8", "--preps", "0+,0-", "--m-state", "96", "--clean-drop",
       "-s", "32768", "-t", "qi:Tuna-9"]
SLOT_POLL_S = 20
REFUSED_MAX_S = 300
QUEUE_MAX = 5  # QI's limit of our batches queued at once on Tuna-9 (HTTP 429, 2026-12-15)
READ_TRIES = 3
say = run9.say


QUEUED = ("queued", "reserved", "running", "finished")


def read_ids(path: str) -> list[int]:
    return run9.read_ids(path) if os.path.exists(path) else []


def write_ids(path: str, ids: list[int]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(",".join(map(str, ids)) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_id(path: str, bid: str) -> None:
    write_ids(path, [*read_ids(path), int(bid)])


def duplicates(records, names: set[str], expected: dict[str, str]) -> list[int]:
    """Batches to discard: in the order of their ids, a batch holding a circuit already finished with the code's file
    in an earlier batch kept."""
    by_batch: dict[int, list] = {}
    for r in records:
        by_batch.setdefault(r.batch, []).append(r)
    done: set[str] = set()
    out = []
    for bid in sorted(by_batch):
        fin = {r.name for r in by_batch[bid] if r.name in names and r.status == "completed"
               and r.content == expected[r.name]}
        if fin & done:
            out.append(bid)
        else:
            done |= fin
    return out


def orphans(path: str, backend, names: set[str]) -> list[tuple[int, str, int, int]]:
    """Batches of this account on Tuna-9 created since the first batch in the file, in neither the file nor
    <file>.discarded: (id, status, jobs, jobs of circuits of this run)."""
    from compute_api_client import ApiClient, BatchJobsApi, FilesApi, JobsApi
    from qi2_shared.client import config
    from qi2_shared.pagination import PageReader
    from qi2_shared.utils import run_async

    ids = read_ids(path)
    known = set(ids) | set(read_ids(f"{path}.discarded"))

    async def fetch():
        async with ApiClient(config()) as client:
            api, jobs_api, files_api = BatchJobsApi(client), JobsApi(client), FilesApi(client)
            first = (await PageReader().get_all(api.read_batch_jobs_batch_jobs_get, id=ids[0]))[0]
            found, page, prev, ordered = {}, 1, None, True
            while True:  # newest first, page by page until older than the first batch (all pages if out of order)
                p = await api.read_batch_jobs_batch_jobs_get(page=page, size=100, sort_by="-created_on",
                                                              backend_type_id=backend.id)
                older = False
                for b in p.items:
                    ordered = ordered and (prev is None or b.created_on <= prev)
                    prev = b.created_on
                    if b.created_on < first.created_on:
                        older = True
                    elif b.id not in known and b.user_id == first.user_id:
                        found[b.id] = b
                page += 1
                if (older and ordered) or not p.items or (p.pages is not None and page > p.pages):
                    break
            out = []
            for b in found.values():
                jobs = await PageReader().get_all(jobs_api.read_jobs_jobs_get, batch_job_id=b.id)
                ours = sum([(await files_api.read_file_files_id_get(id=j.file_id)).name in names for j in jobs])
                out.append((b.id, getattr(b.status, "value", b.status), len(jobs), ours))
            return sorted(out)

    return run_async(fetch())


def main() -> int:
    path = sys.argv[1]
    lock = open(f"{path}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"error: another sender holds {path}.lock")
        return 3
    ids = read_ids(path)
    args = parser().parse_args(RUN)
    args.experiment = args.command  # as qlab.cli.app.main does
    exp = _build(args)
    shots = args.shots or exp.shots
    backend = qi_provider().get_backend(name="Tuna-9")
    bt = backend.get_backend_type()
    shots = min(shots, backend.max_shots or shots)
    expected = qi_circuit_files(exp.circuits, backend, exp.transpile)
    say(f"{len(exp.circuits)} circuits x {shots} shots; batches listed: {len(ids)}")
    names = {qc.name for qc in exp.circuits}
    if "--orphans" in sys.argv[2:]:
        if not ids:
            say("no batch listed: nothing can be an orphan")
            return 0
        found = orphans(path, backend, names)
        for bid, status, jobs, ours in found:
            say(f"orphan: batch {bid}, {status}, {jobs} jobs, {ours} of them circuits of this run")
        add = [bid for bid, status, jobs, ours in found if status in QUEUED and jobs == ours > 0]
        if "--add" in sys.argv[2:] and add:
            write_ids(path, sorted({*read_ids(path), *add}))
            say(f"added to {path}: {', '.join(map(str, add))}")
        say(f"orphans {len(found)}; queued and of this run only: {len(add)}" + ("" if "--add" in sys.argv[2:]
                                                                               else " (--add appends them)"))
        return 0
    records = []
    if ids:
        records = None
        for attempt in range(1, READ_TRIES + 1):
            try:
                records = run11.list_jobs(ids, backend.id)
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
    alien = sorted({r.name for r in records if r.name not in names})
    if alien:  # before any file is rewritten
        say(f"error: {len(alien)} circuits this experiment does not have in the listed batches (e.g. {alien[0]!r}): "
            "not sending, look by hand")
        return 3
    discard = duplicates(records, names, expected)
    if discard:
        say(f"circuits finished in two batches: the later batches {', '.join(map(str, discard))} are discarded "
            f"(moved from {path} to {path}.discarded{'' if '--dry-run' not in sys.argv[2:] else ' without --dry-run'})")
        if "--dry-run" not in sys.argv[2:]:
            write_ids(f"{path}.discarded", sorted({*read_ids(f"{path}.discarded"), *discard}))
            ids = [b for b in ids if b not in discard]
            write_ids(path, ids)
        records = [r for r in records if r.batch not in discard]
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
    if foreign:
        say(f"error: {foreign} jobs of circuits this experiment does not have: not sending, look by hand")
        return 3

    # The batches qlab would send: BackendTarget.run with QI's max_jobs_per_batch_job and the experiment's max_batch.
    parts = []
    if missing:
        isa = _transpile(missing, backend, exp.transpile)
        from qiskit_quantuminspire import cqasm

        differ = [qc.name for qc in isa if cqasm.dumps(qc) != expected[qc.name]]
        if differ:  # transpiling the subset gave other files than transpiling all circuits: collection would refuse
            say(f"error: {len(differ)} circuits to send transpile to other files than the plan's (e.g. {differ[0]})")
            return 3
        chunk = bt.max_jobs_per_batch_job or len(isa)
        if exp.max_batch:
            if chunk < min(exp.max_batch, len(isa)):
                say(f"error: Tuna-9 takes at most {chunk} circuits per batch, the plan keeps groups of {exp.max_batch}")
                return 3
            chunk = min(chunk, exp.max_batch)
        parts = [isa[i:i + chunk] for i in range(0, len(isa), chunk)]
    say(f"the files of the {len(missing)} circuits to send are the plan's; {len(parts)} batches")
    if "--dry-run" in sys.argv[2:]:
        return 0

    st = run9.wait_online(backend, None)
    if read_ids(path) != ids:
        say(f"error: {path} changed while reading the batches: another sender? not sending")
        return 3
    say(f"Tuna-9 {st}: creating {len(parts)} batches")
    n = 0
    created: list[int] = []
    waiting_slot = False
    check_failed = ""
    refused = 0
    while n < len(parts):
        part = parts[n]
        queued, why = run9.our_queue(backend.id, set(read_ids(path)))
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
            append_id(path, bid)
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
            recs = run11.list_jobs(watch, backend.id, files=False)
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
    # A pair of batches with the same circuit may finish while waiting (one was still queued at the start): look again.
    for attempt in range(1, READ_TRIES + 1):
        try:
            final = run11.list_jobs(read_ids(path), backend.id)
            break
        except TargetError as exc:
            say(f"error: reading the batches: {exc}")
            return 3
        except Exception as exc:
            say(f"reading the batches failed ({type(exc).__name__}: {str(exc)[:200]}), attempt {attempt}")
            run9.status(backend)
            time.sleep(run9.POLL_S)
    else:
        say("error: could not read the batches after waiting")
        return 2
    if duplicates(final, names, expected):
        say("a circuit finished in two listed batches: run this script again (it discards the later batch)")
        return 2
    say(f"every batch finished; collect with qlab fdnc ... --qi-batches $(cat {path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
