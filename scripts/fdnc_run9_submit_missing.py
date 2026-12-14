"""Ninth FDNC run after the Tuna-9 outage (docs/kalai/run-9.md): queue the circuits that never ran, all at once.

uv run python scripts/fdnc_run9_submit_missing.py <file with the comma-separated batch ids>

`qlab fdnc ... --qi-batches` first downloads every finished circuit (about 20 minutes for 850) and then sends the
missing ones one batch at a time, waiting for each to finish. After the outage of 12-14 December Tuna-9 came back
for a window shorter than the download. This script downloads now, when Tuna-9 may be offline, then waits until it is
not offline and creates every missing batch without waiting for results: the same circuits of the plan, the same
shots, the same batches as qlab would send (BackendTarget.run). Each new batch id is printed and then written to the
file (atomically) as soon as the batch exists. Circuits still queued or running in a listed batch are not sent again.
Afterwards `qlab fdnc ... --qi-batches <all ids in the file>` collects the 1024 circuits and analyses them as planned.
Outcomes are not printed.

Exit 0: nothing left to send. Exit 2: stopped after a failure that a rerun can fix (the file lists every batch known
to exist). Exit 3: a failure a rerun repeats (foreign circuits, files that do not match, more missing than the
outage left, another submitter holding the lock): look by hand.
"""

import fcntl
import os
import sys
import time

from qlab.backends import _transpile, fetch_qi_batches, qi_circuit_files, qi_provider
from qlab.cli.args import parser
from qlab.cli.build import _build, _ints

RUN = ["fdnc", "--triple", "4,2,5", "--rounds", "2,4,6", "--preps", "0+,0-", "--reading", "32",
       "--reading-qubits", "7,3", "-s", "32768", "-t", "qi:Tuna-9"]
MISSING_MAX = 174  # 1024 circuits, 850 finished before the outage (resume of 2026-12-14T16:30Z)
POLL_S = 60


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(text: str) -> None:
    print(f"{now()} {text}", flush=True)


def read_ids(path: str) -> list[int]:
    with open(path) as f:
        return _ints(f.read().strip())


def append_id(path: str, bid: str) -> None:
    ids = read_ids(path)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(",".join(map(str, ids)) + f",{bid}\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def status(backend) -> str:
    """Tuna-9's status; an expired login rereads the token file, so a fresh `qi login` is picked up."""
    from qi2_shared.authentication import AuthorisationError
    from qi2_shared.client import connect

    try:
        return backend.status.value
    except AuthorisationError as exc:
        try:
            connect()
        except Exception:
            pass
        return f"no answer (AuthorisationError: {str(exc)[:80]})"
    except Exception as exc:
        return f"no answer ({type(exc).__name__})"


def wait_online(backend, last: str | None) -> str:
    while True:
        st = status(backend)
        if st != last:
            say(f"Tuna-9 {st}")
            last = st
        if st != "offline" and not st.startswith("no answer"):
            return st
        time.sleep(POLL_S)


def main() -> int:
    path = sys.argv[1]
    lock = open(f"{path}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"error: another submitter holds {path}.lock")
        return 3
    ids = read_ids(path)
    args = parser().parse_args(RUN)
    args.experiment = args.command  # as qlab.cli.app.main does
    exp = _build(args)
    shots = args.shots or exp.shots
    backend = qi_provider().get_backend(name="Tuna-9")
    bt = backend.get_backend_type()
    shots = min(shots, backend.max_shots or shots)
    say(f"{len(exp.circuits)} circuits x {shots} shots; downloading batches {ids[0]}..{ids[-1]} ({len(ids)})")
    got = fetch_qi_batches(ids, exp.circuits, expected=qi_circuit_files(exp.circuits, backend, exp.transpile),
                           backend_type_id=backend.id)
    for note in got.notes:
        print(f"  {note}", flush=True)
    pending = set(got.pending)
    missing = [qc for qc in exp.circuits if qc.name not in got.found and qc.name not in pending]
    say(f"finished {len(got.found)}, queued or running {len(pending)}, to send {len(missing)}")
    if got.foreign or got.rejected_files or len(missing) > MISSING_MAX:
        say(f"error: foreign {len(got.foreign)}, files that do not match {got.rejected_files}, to send {len(missing)} "
            f"(at most {MISSING_MAX}): not sending, look by hand")
        return 3
    if not missing:
        return 0

    # The batches qlab would send: BackendTarget.run with QI's max_jobs_per_batch_job and the experiment's max_batch.
    isa = _transpile(missing, backend, exp.transpile)
    chunk = bt.max_jobs_per_batch_job or len(isa)
    if exp.max_batch:
        if chunk < min(exp.max_batch, len(isa)):
            say(f"error: Tuna-9 takes at most {chunk} circuits per batch, the plan keeps groups of {exp.max_batch}")
            return 3
        chunk = min(chunk, exp.max_batch)
    parts = [isa[i:i + chunk] for i in range(0, len(isa), chunk)]

    st = wait_online(backend, None)
    if read_ids(path) != ids:
        say(f"error: {path} changed while downloading: another submitter? not sending")
        return 3
    say(f"Tuna-9 {st}: creating {len(parts)} batches of up to {chunk} circuits")
    n = 0
    while n < len(parts):
        part = parts[n]
        try:
            job = backend.run(part, shots=shots, memory=exp.memory)
        except RuntimeError as exc:
            if "can't be submitted" in str(exc):  # QIBackend.run refuses before creating anything
                say(f"batch {n + 1} of {len(parts)} not created: {exc}; waiting")
                wait_online(backend, "offline")
                continue
            raise_text = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            raise_text = f"{type(exc).__name__}: {exc}"
        else:
            bid = str(job.batch_job_id)
            say(f"created batch {bid} ({n + 1} of {len(parts)}, {len(part)} circuits)")
            append_id(path, bid)
            n += 1
            continue
        say(f"error: creating batch {n + 1} of {len(parts)}: {raise_text}; the batches created before it are in "
            f"{path}. A network error may come after the platform accepted the batch: then it runs but is not "
            "listed, and a rerun sends its circuits again")
        return 2
    say(f"all {len(parts)} batches created; collect with qlab fdnc ... --qi-batches $(cat {path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
