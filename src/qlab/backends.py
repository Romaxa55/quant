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
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager

IBM_KEYCHAIN_SERVICE = "ibm-quantum-api-key"
QI_RESULT_TIMEOUT_S = 6 * 3600.0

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
            transpile_options: dict | None = None) -> Execution:
        if memory and not self.supports_memory:
            raise TargetError(f"{self.spec}: backend does not return per-shot data")
        max_shots = getattr(self.backend, "max_shots", None)
        if max_shots:
            shots = min(shots, max_shots)
        isa = _transpile(circuits, self.backend, transpile_options)
        chunk = self.max_circuits or getattr(self.backend, "max_circuits", None) or len(isa)

        run_opts: dict = {"shots": shots, "memory": memory}
        if self.seed is not None and not self.is_hardware:
            run_opts["seed_simulator"] = self.seed

        results: list[RunResult] = []
        job_ids: list[str] = []
        for start in range(0, len(isa), chunk):
            part = isa[start:start + chunk]
            job = self.backend.run(part, **run_opts)
            # QIJob.job_id() is always "" (JobV1 is built with an empty id); the real id is batch_job_id.
            job_id = str(getattr(job, "batch_job_id", None) or job.job_id())
            job_ids.append(job_id)
            if on_submit:
                on_submit(job_id)
            try:
                res = job.result(timeout=self.result_timeout) if self.result_timeout else job.result()
            except Exception as exc:
                raise TargetError(f"job {job_id} on {self.backend.name}: {type(exc).__name__}: {exc}") from exc
            for i, circ in enumerate(part):
                rr = RunResult(
                    counts=dict(res.get_counts(i)),
                    bitstrings=list(res.get_memory(i)) if memory else None,
                )
                results.append(_check_counts(rr, circ))
        return Execution(self.spec, self.backend.name, self.is_hardware, results, job_ids)


def _bitarray_results(pub_results, circuits: Sequence[QuantumCircuit], memory: bool) -> list[RunResult]:
    out = []
    for pub, circ in zip(pub_results, circuits, strict=True):
        bits = getattr(pub.data, circ.cregs[0].name)
        rr = RunResult(counts=bits.get_counts(), bitstrings=bits.get_bitstrings() if memory else None)
        out.append(_check_counts(rr, circ))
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
            transpile_options: dict | None = None) -> Execution:
        from qiskit_ibm_runtime import SamplerV2

        isa = _transpile(circuits, self.backend, transpile_options)
        sampler = SamplerV2(mode=self.backend)
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.environment.job_tags = ["qlab", *tags]
        job = sampler.run(isa, shots=shots)
        if on_submit:
            on_submit(job.job_id())
        pub_results = job.result()
        return Execution(
            self.spec, self.backend.name, True,
            _bitarray_results(pub_results, circuits, memory), [job.job_id()],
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
    except TargetError:
        raise
    except Exception as exc:
        raise TargetError(f"IBM job {job_id}: {type(exc).__name__}: {exc}") from exc
    if len(pub_results) != len(circuits):
        raise TargetError(f"job {job_id} has {len(pub_results)} results, experiment expects {len(circuits)}")
    return Execution(
        f"ibm:{job.backend().name}", job.backend().name, True,
        _bitarray_results(pub_results, circuits, memory), [job_id],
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
