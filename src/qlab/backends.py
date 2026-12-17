"""Execution targets: one interface over local simulators and cloud QPUs.

Target specs:
    ideal               noiseless local simulator (Aer)
    noisy:<fake>        Aer with the noise model of a real IBM chip, e.g. noisy:fez
    ibm                 least busy real IBM Quantum processor
    ibm:<backend>       a specific IBM backend, e.g. ibm:ibm_fez
    qi:<backend>        a Quantum Inspire backend, e.g. qi:Tuna-17
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager

IBM_KEYCHAIN_SERVICE = "ibm-quantum-api-key"
QI_RESULT_TIMEOUT_S = 6 * 3600.0
RESULT_RETRIES = 5  # network hiccups while waiting for a job are retried, the job keeps running remotely

OnSubmit = Callable[[str], None]


class TargetError(RuntimeError):
    pass


@dataclass
class RunResult:
    counts: dict[str, int]
    bitstrings: list[str] | None = None

    @property
    def shots(self) -> int:
        return sum(self.counts.values())


@dataclass
class Execution:
    target: str
    backend: str
    is_hardware: bool
    results: list[RunResult]
    job_ids: list[str]
    quantum_seconds: float | None = None


def _transpile(circuits: Sequence[QuantumCircuit], backend, options: dict | None = None) -> list[QuantumCircuit]:
    """Default: optimisation level 2. Experiments that pin physical qubits pass their own options."""
    opts = {"optimization_level": 2, **(options or {})}
    pm = generate_preset_pass_manager(backend=backend, seed_transpiler=7, **opts)
    return pm.run(list(circuits))


def _check_counts(result: RunResult, circuit: QuantumCircuit) -> RunResult:
    if not result.counts:
        raise TargetError(f"backend returned no counts for circuit {circuit.name!r}")
    return result


class BackendTarget:
    """Anything implementing Qiskit BackendV2.run: Aer simulators and Quantum Inspire."""

    def __init__(self, spec: str, backend, *, is_hardware: bool, seed: int | None = None,
                 supports_memory: bool = True, result_timeout: float | None = None,
                 max_circuits: int | None = None):
        self.spec = spec
        self.backend = backend
        self.is_hardware = is_hardware
        self.seed = seed
        self.supports_memory = supports_memory
        self.result_timeout = result_timeout
        # Quantum Inspire reports max_circuits=None but rejects batches above
        # BackendType.max_jobs_per_batch_job, so the caller can pass the real limit.
        self.max_circuits = max_circuits

    @property
    def num_qubits(self) -> int:
        return self.backend.num_qubits

    def run(self, circuits: Sequence[QuantumCircuit], shots: int, *, memory: bool = False,
            tags: Sequence[str] = (), on_submit: OnSubmit | None = None,
            transpile_options: dict | None = None, earlier_batches: Sequence[str] = (),
            max_batch: int | None = None) -> Execution:
        """earlier_batches: batches of an earlier invocation being resumed; error hints list them too.
        max_batch: this many circuits per batch (an experiment that keeps compared circuits together); a provider
        that takes fewer is refused before anything is submitted."""
        if memory and not self.supports_memory:
            raise TargetError(f"{self.spec}: backend does not return per-shot data")
        max_shots = getattr(self.backend, "max_shots", None)
        if max_shots:
            shots = min(shots, max_shots)
        isa = _transpile(circuits, self.backend, transpile_options)
        chunk = self.max_circuits or getattr(self.backend, "max_circuits", None) or len(isa)
        if max_batch:
            if chunk < min(max_batch, len(isa)):
                raise TargetError(f"{self.spec} takes at most {chunk} circuits per batch, and this experiment keeps "
                                  f"groups of {max_batch} together: nothing submitted")
            chunk = min(chunk, max_batch)

        run_opts: dict = {"shots": shots, "memory": memory}
        if self.seed is not None and not self.is_hardware:
            run_opts["seed_simulator"] = self.seed

        results: list[RunResult] = []
        job_ids: list[str] = []
        starts = range(0, len(isa), chunk)
        for n, start in enumerate(starts, 1):
            part = isa[start:start + chunk]
            try:
                job = self.backend.run(part, **run_opts)
            except Exception as exc:  # e.g. the backend went offline between two batches
                # A network error may come after the platform accepted the batch: then it runs but has no id here.
                lost = ("; the batch may have been created on the platform anyway: it is not listed, "
                        "do not add it to --qi-batches" if _transient(exc) and self.spec.startswith("qi:") else "")
                raise TargetError(f"submitting {'new ' if earlier_batches else ''}batch {n} of {len(starts)} "
                                  f"to {self.backend.name}: {type(exc).__name__}: {exc}"
                                  f"{self._resume_hint([*earlier_batches, *job_ids])}{lost}") from exc
            # QIJob.job_id() is always "" (JobV1 is built with an empty id); the real id is batch_job_id.
            job_id = str(getattr(job, "batch_job_id", None) or job.job_id())
            job_ids.append(job_id)
            if on_submit:
                on_submit(job_id)
            res = self._wait(job, job_id, [*earlier_batches, *job_ids])
            for i, circ in enumerate(part):
                try:
                    rr = RunResult(
                        counts=dict(res.get_counts(i)),
                        bitstrings=list(res.get_memory(i)) if memory else None,
                    )
                except Exception as exc:  # one failed circuit fails the whole result object
                    raise TargetError(f"circuit {circ.name!r} in job {job_id}: {type(exc).__name__}: {exc}"
                                      f"{self._resume_hint([*earlier_batches, *job_ids])}") from exc
                results.append(_check_counts(rr, circ))
        return Execution(self.spec, self.backend.name, self.is_hardware, results, job_ids)

    def _resume_hint(self, job_ids: Sequence[str]) -> str:
        """Nothing submitted yet: nothing to resume, the same command can simply be run again."""
        return (f"; submitted so far: {','.join(job_ids)} (resume with --qi-batches)"
                if self.spec.startswith("qi:") and job_ids else "")

    def _wait(self, job, job_id: str, job_ids: Sequence[str]):
        deadline = time.monotonic() + self.result_timeout if self.result_timeout else None
        for attempt in range(RESULT_RETRIES):
            try:
                if deadline is None:
                    return job.result()
                return job.result(timeout=max(1.0, deadline - time.monotonic()))
            except Exception as exc:
                if _transient(exc) and attempt < RESULT_RETRIES - 1:
                    pause = 30 * (attempt + 1)
                    print(f"network error while waiting for job {job_id} ({type(exc).__name__}); "
                          f"retrying in {pause}s", file=sys.stderr, flush=True)
                    time.sleep(pause)
                    continue
                raise TargetError(f"job {job_id} on {self.backend.name}: {type(exc).__name__}: {exc}"
                                  f"{self._resume_hint(job_ids)}") from exc
        raise AssertionError("unreachable")


def _transient(exc: BaseException) -> bool:
    """Worth retrying: connection trouble, server errors (5xx) and rate limits; not 4xx such as 401."""
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status >= 500 or status == 429
    code = getattr(exc, "status_code", None)  # qiskit-ibm-runtime RequestsApiError: -1 when no response came back
    if isinstance(code, int):
        return code == -1 or code >= 500 or code == 429
    return isinstance(exc, (OSError, TimeoutError)) or type(exc).__module__.startswith("aiohttp")


@dataclass
class QIJobRecord:
    """One job of a Quantum Inspire batch, as stored on the platform."""

    batch: int
    job: int
    name: str
    status: str  # JobStatus value: planned, running, completed, cancelled, failed
    content: str  # the cQASM file that was submitted
    results: dict[str, int] | None = None
    raw: list[str] | None = None


@dataclass
class QIFetch:
    found: dict[str, RunResult]
    notes: list[str]
    pending: list[str]  # circuit names still queued or running
    source: dict[str, int] = field(default_factory=dict)  # circuit name -> batch it was taken from
    rejected_files: int = 0  # completed jobs that ran a different file than this code submits
    foreign: list[str] = field(default_factory=list)  # circuit names in the batches that this experiment does not have


def qi_circuit_files(circuits: Sequence[QuantumCircuit], backend, options: dict | None = None) -> dict[str, str]:
    """The cQASM files this code submits for the circuits (what QIJob uploads), keyed by circuit name."""
    from qiskit_quantuminspire import cqasm

    return {qc.name: cqasm.dumps(qc) for qc in _transpile(circuits, backend, options)}


def match_qi_jobs(records: Sequence[QIJobRecord], circuits: Sequence[QuantumCircuit],
                  expected: dict[str, str] | None = None) -> QIFetch:
    """Earlier jobs -> results by circuit name. A job is used only if it ran exactly the file this code submits."""
    width = {qc.name: (qc.num_clbits or qc.num_qubits) for qc in circuits}
    found: dict[str, RunResult] = {}
    source: dict[str, int] = {}
    notes: list[str] = []
    pending: list[str] = []
    foreign: list[str] = []
    rejected = 0

    formatted: dict[tuple[str, int], str] = {}  # one string per outcome: 32768 shots hold at most 2^width of them

    def bits(value: str, name: str) -> str:
        key = (value, width[name])
        out = formatted.get(key)
        if out is None:
            out = formatted[key] = format(int(value, 2), f"0{width[name]}b")
        return out

    for r in records:
        where = f"batch {r.batch} job {r.job}"
        if r.name not in width:
            foreign.append(r.name)
            notes.append(f"{where}: circuit {r.name!r} is not part of this experiment")
        elif r.status in ("planned", "running"):
            pending.append(r.name)
            notes.append(f"{where}: {r.name} is {r.status}")
        elif r.status != "completed":
            notes.append(f"{where}: {r.name} is {r.status}; it will be submitted again")
        elif expected is not None and r.content != expected[r.name]:
            rejected += 1
            notes.append(f"{where}: {r.name} ran a different file (other qubits, backend or code version); "
                         "not used, it will be submitted again")
        elif not r.raw or not r.results:
            notes.append(f"{where}: {r.name} has no per-shot data; it will be submitted again")
        elif r.name in found:
            raise TargetError(f"{r.name} finished in batch {source[r.name]} and again in batch {r.batch}; "
                              "pass only one of them to --qi-batches")
        else:
            found[r.name] = RunResult(counts={bits(k, r.name): int(v) for k, v in r.results.items()},
                                      bitstrings=[bits(v, r.name) for v in r.raw])
            source[r.name] = r.batch
    if rejected and not found:
        notes.append("every finished job ran a different file: if the batches are the right ones, Qiskit or the "
                     "backend's Target changed since they were submitted; resubmitting all of them")
    return QIFetch(found, notes, pending, source, rejected, foreign)


def fetch_qi_batches(batch_ids: Sequence[int], circuits: Sequence[QuantumCircuit], *,
                     expected: dict[str, str] | None = None, backend_type_id: int | None = None) -> QIFetch:
    """Results of Quantum Inspire batch jobs submitted earlier; see match_qi_jobs for what is accepted."""
    from compute_api_client import ApiClient, BatchJobsApi, FilesApi, JobsApi, JobStatus, ResultsApi
    from qi2_shared.client import config
    from qi2_shared.pagination import PageReader
    from qi2_shared.utils import run_async

    names = {qc.name for qc in circuits}

    async def fetch() -> list[QIJobRecord]:
        records: list[QIJobRecord] = []
        shared: dict[str, str] = {}  # one string object per outcome, not per shot (the memory of a long run)
        async with ApiClient(config()) as client:
            batch_api, jobs_api = BatchJobsApi(client), JobsApi(client)
            files_api, results_api = FilesApi(client), ResultsApi(client)
            for bid in batch_ids:
                batches = await PageReader().get_all(batch_api.read_batch_jobs_batch_jobs_get, id=int(bid))
                if not batches:
                    raise TargetError(f"batch {bid} not found in this Quantum Inspire account")
                if backend_type_id is not None and batches[0].backend_type_id != backend_type_id:
                    raise TargetError(f"batch {bid} ran on backend type {batches[0].backend_type_id}, "
                                      f"the target is backend type {backend_type_id}")
                for job in await PageReader().get_all(jobs_api.read_jobs_jobs_get, batch_job_id=int(bid)):
                    file = await files_api.read_file_files_id_get(id=job.file_id)
                    rec = QIJobRecord(int(bid), job.id, file.name or "", job.status.value, file.content)
                    if rec.name in names and job.status == JobStatus.COMPLETED:
                        res = await PageReader().get_all(results_api.read_results_by_job_id_results_job_job_id_get,
                                                         job_id=job.id)
                        if res:
                            rec.results = dict(res[0].results)
                            rec.raw = [shared.setdefault(v, v) for v in res[0].raw_data or []]
                    records.append(rec)
        return records

    try:
        records = run_async(fetch())
    except TargetError:
        raise
    except Exception as exc:
        raise TargetError(f"fetching Quantum Inspire batches {list(batch_ids)}: {type(exc).__name__}: {exc}") from exc
    return match_qi_jobs(records, circuits, expected)


IBM_ENDED = {  # RuntimeJobV2.result(): the job ended on IBM, fetching it again fails the same way
    "RuntimeJobFailureError": "the job ended on IBM without results: run again",
    "RuntimeInvalidStateError": "the job was cancelled on IBM: run again",
    "RuntimeJobMaxTimeoutError": "the job hit IBM's execution-time limit: a plain re-run hits it again; "
                                 "use fewer shots or circuits",
}


def _ibm_kept(job_id: str) -> str:
    return f"; the job is done and its results stay on IBM: after a fix, --job-id {job_id} reads them without a new run"


def _ibm_maybe_created(exc: BaseException) -> bool:
    """sampler.run raised, but IBM may have accepted the job.

    qiskit-ibm-runtime 0.52 (QiskitRuntimeService._run) re-raises a failed job POST as
    IBMRuntimeError("Failed to run program: ...") from None; the RequestsApiError stays in __context__.
    status_code -1 means no HTTP answer (connection dropped, read timeout, or urllib3 gave up retrying a 5xx,
    which a gateway may return after the job was accepted). A status code (4xx, 429) is an answer: nothing was
    created. A bare RequestsApiError comes from the GETs before the POST (usage, backend status): nothing was sent.
    """
    if type(exc).__name__ == "IBMRuntimeError" and "Failed to run program" in str(exc):
        return getattr(exc.__context__, "status_code", None) == -1
    return isinstance(exc, OSError)  # e.g. requests' JSONDecodeError on a 2xx answer: the POST went through


def _bitarray_results(pub_results, circuits: Sequence[QuantumCircuit], memory: bool, job_id: str) -> list[RunResult]:
    if pub_results is None:  # RuntimeJobV2.result() returns None for an empty result
        raise TargetError(f"IBM job {job_id} returned no result; fetch later with --job-id {job_id}")
    if len(pub_results) != len(circuits):
        raise TargetError(f"IBM job {job_id} has {len(pub_results)} results, experiment expects {len(circuits)} "
                          "(is the job from this experiment?)")
    out = []
    for pub, circ in zip(pub_results, circuits, strict=True):
        try:
            bits = getattr(pub.data, circ.cregs[0].name)
            rr = RunResult(counts=bits.get_counts(), bitstrings=bits.get_bitstrings() if memory else None)
        except Exception as exc:
            raise TargetError(f"circuit {circ.name!r} in IBM job {job_id}: {type(exc).__name__}: {exc}"
                              f"{_ibm_kept(job_id)}") from exc
        if not rr.counts:
            raise TargetError(f"IBM job {job_id} returned no counts for circuit {circ.name!r}{_ibm_kept(job_id)}")
        out.append(rr)
    return out


class IBMTarget:
    """Real IBM Quantum hardware through Qiskit Runtime SamplerV2 (job mode, works on the Open Plan)."""

    is_hardware = True

    def __init__(self, spec: str, backend_name: str | None = None, min_qubits: int = 2):
        self.spec = spec
        self.service = ibm_service()
        try:
            if backend_name:
                self.backend = self.service.backend(backend_name)
            else:
                self.backend = self.service.least_busy(min_num_qubits=min_qubits)
        except Exception as exc:
            raise TargetError(f"IBM backend {backend_name or '(least busy)'}: {type(exc).__name__}: {exc}") from exc

    @property
    def num_qubits(self) -> int:
        return self.backend.num_qubits

    def run(self, circuits: Sequence[QuantumCircuit], shots: int, *, memory: bool = False,
            tags: Sequence[str] = (), on_submit: OnSubmit | None = None,
            transpile_options: dict | None = None, max_batch: int | None = None) -> Execution:
        """max_batch is accepted for a common signature and ignored: all PUBs go to IBM as one job."""
        from qiskit_ibm_runtime import SamplerV2

        isa = _transpile(circuits, self.backend, transpile_options)
        sampler = SamplerV2(mode=self.backend)
        sampler.options.dynamical_decoupling.enable = True
        job_tags = ["qlab", *tags]
        sampler.options.environment.job_tags = job_tags
        try:
            job = sampler.run(isa, shots=shots)
        except Exception as exc:
            lost = ("; one or more jobs may have been created on IBM anyway: before running again, list them "
                    "(IBM Quantum dashboard, or uv run python -c \"from qlab.backends import ibm_service; "
                    "[print(j.job_id(), j.creation_date, j.status()) for j in "
                    f"ibm_service().jobs(job_tags={job_tags!r}, limit=5)]\"), read one with --job-id <id> and cancel "
                    "the others; a plain re-run spends plan minutes on a duplicate"
                    if _ibm_maybe_created(exc) else "")
            raise TargetError(f"IBM submission to {self.backend.name}: {type(exc).__name__}: {exc}{lost}") from exc
        job_id = job.job_id()
        if on_submit:
            on_submit(job_id)
        try:
            pub_results = job.result()
        except Exception as exc:
            ended = IBM_ENDED.get(type(exc).__name__)
            hint = f"; {ended}" if ended else f"; fetch later with --job-id {job_id}"
            raise TargetError(f"IBM job {job_id} on {self.backend.name}: {type(exc).__name__}: {exc}{hint}") from exc
        return Execution(
            self.spec, self.backend.name, True,
            _bitarray_results(pub_results, circuits, memory, job_id), [job_id],
            quantum_seconds=_job_usage(job),
        )


def _job_usage(job) -> float | None:
    """QPU seconds charged. usage() returns 0 until IBM finishes the usage calculation,
    which is typical right after result(), so fall back to the partial value."""
    try:
        used = job.usage() or job.usage(partial=True)
        return float(used) if used else None
    except Exception:
        return None


def fetch_ibm_job(job_id: str, circuits: Sequence[QuantumCircuit], *, memory: bool = False) -> Execution:
    """Re-attach to an IBM job submitted earlier (e.g. after Ctrl+C while waiting in the queue)."""
    try:
        job = ibm_service().job(job_id)
        pub_results = job.result()
        backend_name = job.backend().name
    except TargetError:
        raise
    except Exception as exc:
        raise TargetError(f"IBM job {job_id}: {type(exc).__name__}: {exc}") from exc
    return Execution(
        f"ibm:{backend_name}", backend_name, True,
        _bitarray_results(pub_results, circuits, memory, job_id), [job_id],
        quantum_seconds=_job_usage(job),
    )


def _keychain(service: str) -> str | None:
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                             capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def ibm_service():
    """Credentials: $QISKIT_IBM_TOKEN, then macOS keychain, then a saved Qiskit account."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.environ.get("QISKIT_IBM_TOKEN") or _keychain(IBM_KEYCHAIN_SERVICE)
    instance = os.environ.get("QISKIT_IBM_INSTANCE") or None
    try:
        if token:
            return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
        return QiskitRuntimeService()
    except Exception as exc:
        raise TargetError(
            "IBM Quantum is not configured: put the API key into the keychain "
            f"(security add-generic-password -U -s {IBM_KEYCHAIN_SERVICE} -a \"$USER\" -w) "
            f"or set QISKIT_IBM_TOKEN. Cause: {type(exc).__name__}: {exc}"
        ) from exc


def qi_provider():
    try:
        from qiskit_quantuminspire.qi_provider import QIProvider

        return QIProvider()
    except FileNotFoundError as exc:
        raise TargetError("Quantum Inspire is not logged in: run `uv run qi login`") from exc


def fake_backends() -> list:
    """Snapshots of real IBM chips (topology + calibrated noise) bundled with qiskit-ibm-runtime."""
    import warnings

    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Properties of fake_")
        return FakeProviderForBackendV2().backends()


def fake_backend(name: str):
    wanted = name.lower().removeprefix("fake_").removeprefix("ibm_")
    for b in fake_backends():
        if b.name == f"fake_{wanted}":
            return b
    raise TargetError(f"unknown fake backend {name!r}; see `qlab status` for the list")


def make_target(spec: str, *, seed: int | None = None, min_qubits: int = 2):
    kind, _, arg = spec.partition(":")
    if kind == "ideal":
        from qiskit_aer import AerSimulator

        return BackendTarget(spec, AerSimulator(), is_hardware=False, seed=seed)
    if kind == "noisy":
        from qiskit_aer import AerSimulator

        return BackendTarget(spec, AerSimulator.from_backend(fake_backend(arg or "fez")),
                             is_hardware=False, seed=seed)
    if kind == "ibm":
        return IBMTarget(spec, arg or None, min_qubits=min_qubits)
    if kind == "qi":
        provider = qi_provider()
        if not arg:
            names = ", ".join(b.name for b in provider.backends())
            raise TargetError(f"choose a Quantum Inspire backend: qi:<name>; available: {names}")
        try:
            backend = provider.get_backend(name=arg)
        except ValueError as exc:
            names = ", ".join(b.name for b in provider.backends())
            raise TargetError(f"unknown Quantum Inspire backend {arg!r}; available: {names}") from exc
        bt = backend.get_backend_type()
        if not backend.available:
            raise TargetError(f"{arg} is {backend.status.value}, jobs can't be submitted now")
        return BackendTarget(spec, backend, is_hardware=bool(bt.is_hardware),
                             supports_memory=bool(bt.supports_raw_data), result_timeout=QI_RESULT_TIMEOUT_S,
                             max_circuits=bt.max_jobs_per_batch_job)
    raise TargetError(f"unknown target {spec!r}: use ideal | noisy:<fake> | ibm[:name] | qi:<name>")
