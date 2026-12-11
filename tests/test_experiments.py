import math

import pytest

from qlab import circuits as C
from qlab import experiments as X
from qlab.backends import Execution, RunResult, TargetError, make_target

SEED = 1234


def run(exp: X.Experiment, target: str = "ideal", shots: int | None = None) -> X.Report:
    t = make_target(target, seed=SEED)
    ex = t.run(exp.circuits, shots or exp.shots, memory=exp.memory)
    return exp.analyze(ex)


def test_bell_only_correlated_outcomes():
    rep = run(X.bell())
    assert rep.metrics["p_correlated"] == 1.0


def test_ghz_all_zero_or_all_one():
    rep = run(X.ghz(5))
    assert rep.metrics["p_ghz"] == 1.0


def test_chsh_reaches_tsirelson_bound_on_ideal_simulator():
    rep = run(X.chsh(), shots=20000)
    assert rep.metrics["S"] == pytest.approx(2 * math.sqrt(2), abs=0.05)
    assert rep.metrics["z"] > 3
    for e, sign in zip(rep.metrics["E"], [1, 1, 1, -1]):
        assert e == pytest.approx(sign / math.sqrt(2), abs=0.03)


def test_chsh_survives_realistic_noise_but_degrades():
    rep = run(X.chsh(), target="noisy:fez", shots=8000)
    assert 2.0 < rep.metrics["S"] < 2 * math.sqrt(2)


@pytest.mark.parametrize("marked", ["11", "101", "010", "1101"])
def test_grover_finds_marked(marked):
    rep = run(X.grover(marked))
    assert rep.metrics["best"] == marked
    assert rep.metrics["p_success"] == pytest.approx(rep.metrics["p_ideal"], abs=0.03)


def test_grover_ideal_probabilities():
    assert C.grover_success_probability(2, 1) == pytest.approx(1.0)
    assert C.grover_success_probability(3, 2) == pytest.approx(0.9453, abs=1e-3)
    assert C.grover_iterations(3) == 2


def test_correlator_sign_convention():
    assert X.correlator({"00": 5, "11": 5}) == 1.0
    assert X.correlator({"01": 5, "10": 5}) == -1.0
    assert X.correlator({"00": 1, "01": 1}) == 0.0


def test_von_neumann_extractor():
    assert X.von_neumann([0, 1, 1, 0, 0, 0, 1, 1, 1]) == [0, 1]


def test_qrng_bit_order_and_bias_per_qubit():
    exp = X.qrng(1, qubits=2)
    rows = ["01"] * 6 + ["11"] * 2
    ex = Execution("fake", "fake", True, [RunResult({"01": 6, "11": 2}, rows)], [])
    rep = exp.analyze(ex)
    assert rep.metrics["bias"] == [1.0, 0.25]


def test_qrng_produces_requested_bytes():
    rep = run(X.qrng(16))
    assert len(bytes.fromhex(rep.metrics["hex"])) == 16
    assert all(0.4 < b < 0.6 for b in rep.metrics["bias"])


def test_unknown_target_rejected():
    with pytest.raises(TargetError):
        make_target("nope")
    with pytest.raises(TargetError):
        make_target("noisy:does_not_exist")


def test_chunking_keeps_circuit_order():
    from qiskit_aer import AerSimulator

    from qlab.backends import BackendTarget

    exp = X.chsh()
    t = BackendTarget("ideal", AerSimulator(), is_hardware=False, seed=SEED, max_circuits=3)
    ex = t.run(exp.circuits, 20000)
    assert len(ex.job_ids) == 2
    rep = exp.analyze(ex)
    assert rep.metrics["S"] == pytest.approx(2 * math.sqrt(2), abs=0.05)


def test_bitarray_results_match_sampler_v2_layout():
    from qiskit_aer.primitives import SamplerV2

    from qlab.backends import _bitarray_results

    circuits = [C.bell(), C.qrng(3)]
    pubs = SamplerV2(seed=SEED).run(circuits, shots=200).result()
    rr = _bitarray_results(pubs, circuits, memory=True, job_id="aer")
    assert set(rr[0].counts) <= {"00", "11"}
    assert len(rr[1].bitstrings) == 200 and all(len(s) == 3 for s in rr[1].bitstrings)


def test_simulator_runs_are_not_saved(tmp_path, monkeypatch):
    from qlab.cli import main

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path / "runs"))
    assert main(["bell", "--seed", "1"]) == 0
    assert not (tmp_path / "runs").exists()


def test_hardware_runs_are_saved(tmp_path, monkeypatch):
    import json

    from qlab import cli

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path / "runs"))
    hw = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult({"00": 3, "11": 1})], ["42"])
    exp = X.bell()
    path = cli._save(exp, hw, exp.analyze(hw))
    assert path.parent == tmp_path / "runs"
    data = json.loads(path.read_text())
    assert data["job_ids"] == ["42"] and data["is_hardware"] is True


def test_runs_dir_defaults_to_repo_root(monkeypatch, tmp_path):
    from pathlib import Path

    from qlab.cli import runs_dir

    monkeypatch.delenv("QLAB_RUNS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert runs_dir() == Path(__file__).resolve().parents[1] / "runs"


def test_chsh_game_win_rate_matches_S():
    rep = run(X.chsh(), shots=20000)
    assert rep.metrics["win_rate"] == pytest.approx(0.5 + rep.metrics["S"] / 8)
    assert rep.metrics["win_rate"] == pytest.approx(X.QUANTUM_GAME_WIN, abs=0.01)
    assert X.QUANTUM_GAME_WIN == pytest.approx(0.8536, abs=1e-4)


def test_chsh_game_win_rate_counts_rounds_directly():
    counts = [{"00": 40, "11": 40, "01": 10, "10": 10}] * 3 + [{"00": 10, "11": 10, "01": 40, "10": 40}]
    ex = Execution("fake", "fake", True, [RunResult(c) for c in counts], [])
    rep = X.chsh().analyze(ex)
    won = sum(c["00"] + c["11"] for c in counts[:3]) + counts[3]["01"] + counts[3]["10"]
    assert rep.metrics["win_rate"] == pytest.approx(won / 400)


class _IBMJob:
    def __init__(self, fail, pubs=None):
        self.fail, self.pubs = fail, pubs

    def job_id(self):
        return "d1ibmjob"

    def result(self):
        if self.fail == "interrupt":
            raise KeyboardInterrupt
        if isinstance(self.fail, Exception):
            raise self.fail
        if self.fail is None:
            return self.pubs
        raise RuntimeError(self.fail)


class _IBMSampler:
    """SamplerV2 stand-in: options as attributes, run() fails or returns a job whose result() fails."""

    submit_error: str | Exception | None = None
    result_error: str | Exception | None = "Job failed: calibration in progress"
    pubs: list | None = None

    def __init__(self, mode):
        from qiskit_ibm_runtime import SamplerOptions

        self.options = SamplerOptions()  # the real pydantic model: a misspelt option name fails here

    def run(self, pubs, *, shots):
        if isinstance(self.submit_error, Exception):
            raise self.submit_error
        if self.submit_error:
            raise ConnectionError(self.submit_error)
        return _IBMJob(self.result_error, self.pubs)


def _fake_ibm(monkeypatch, tmp_path):
    """A fake IBM target; successful runs are saved under tmp_path, never into the repository's runs/."""
    from types import SimpleNamespace

    import qiskit_ibm_runtime

    from qlab import backends as B
    from qlab import cli
    from qlab.cli import run as cli_run  # make_target is looked up in this module

    monkeypatch.setattr(B, "_transpile", lambda circuits, backend, options=None: list(circuits))
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", _IBMSampler)
    target = object.__new__(B.IBMTarget)
    target.spec, target.backend = "ibm", SimpleNamespace(name="ibm_fake", num_qubits=127)
    monkeypatch.setattr(cli_run, "make_target", lambda spec, **kw: target)
    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path / "runs"))
    return cli


@pytest.mark.parametrize("stage", ["submit", "result"])
def test_ibm_failures_end_in_error_and_exit_2(stage, monkeypatch, capsys, tmp_path):
    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "submit_error", "connection reset by peer" if stage == "submit" else None)

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 2
    captured = capsys.readouterr()
    if stage == "submit":
        assert "error: IBM submission to ibm_fake: ConnectionError: connection reset by peer" in captured.err
        assert "submitted job" not in captured.out
    else:
        assert "submitted job d1ibmjob" in captured.out
        assert captured.err.strip().endswith(
            "error: IBM job d1ibmjob on ibm_fake: RuntimeError: Job failed: calibration in progress; "
            "fetch later with --job-id d1ibmjob")


def _requests_api_error(message, *code):
    from qiskit_ibm_runtime.api.exceptions import RequestsApiError

    return RequestsApiError(message, *code)


def _submit_error(message, code=-1):
    """What SamplerV2.run raises when the job POST fails: QiskitRuntimeService._run (0.52) re-raises the
    RequestsApiError as IBMRuntimeError("Failed to run program: ...") from None, keeping it in __context__."""
    from qiskit_ibm_runtime.api.exceptions import RequestsApiError
    from qiskit_ibm_runtime.exceptions import IBMRuntimeError

    try:
        try:
            raise RequestsApiError(message, code)
        except RequestsApiError as ex:
            raise IBMRuntimeError(f"Failed to run program: {ex}") from None
    except IBMRuntimeError as wrapped:
        return wrapped


@pytest.mark.parametrize(("error", "maybe_created"), [
    (lambda: _submit_error("('Connection aborted.', RemoteDisconnected('Remote end closed connection'))"), True),
    (lambda: _submit_error("HTTPSConnectionPool: Max retries exceeded (Caused by ResponseError('too many 503 "
                           "error responses'))"), True),
    (lambda: _submit_error("429 Client Error: Too Many Requests", 429), False),
    (lambda: _submit_error("400 Client Error: Bad Request", 400), False),
    # a bare RequestsApiError comes from the GETs before the POST (usage, backend status): nothing was sent
    (lambda: _requests_api_error("HTTPSConnectionPool: Max retries exceeded", -1), False),
    # a 2xx answer whose body is not JSON: the POST went through
    (lambda: __import__("requests").exceptions.JSONDecodeError("Expecting value", "", 0), True),
])
def test_ibm_lost_submission_says_to_look_for_the_job_first(error, maybe_created, monkeypatch, capsys, tmp_path):
    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "submit_error", error())

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 2
    err = capsys.readouterr().err
    assert "error: IBM submission to ibm_fake:" in err
    assert ("one or more jobs may have been created on IBM anyway" in err) is maybe_created
    if maybe_created:
        assert "ibm_service().jobs(job_tags=['qlab', 'bell'], limit=5)" in err and "--job-id <id>" in err


def _pub(**registers):
    from types import SimpleNamespace

    return SimpleNamespace(data=SimpleNamespace(**registers))


def _bits(counts):
    from types import SimpleNamespace

    return SimpleNamespace(get_counts=lambda: dict(counts), get_bitstrings=lambda: [])


@pytest.mark.parametrize(("pubs", "message"), [
    ([_pub()], "circuit 'bell' in IBM job d1ibmjob: AttributeError:"),
    ([_pub(meas=_bits({}))], "IBM job d1ibmjob returned no counts for circuit 'bell'"),
    ([], "IBM job d1ibmjob has 0 results, experiment expects 1 (is the job from this experiment?)"),
    (None, "IBM job d1ibmjob returned no result; fetch later with --job-id d1ibmjob"),
])
def test_ibm_unreadable_results_name_the_job(pubs, message, monkeypatch, capsys, tmp_path):
    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "result_error", None)
    monkeypatch.setattr(_IBMSampler, "pubs", pubs)

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 2
    captured = capsys.readouterr()
    assert "submitted job d1ibmjob" in captured.out
    assert message in captured.err
    if pubs:
        assert captured.err.strip().endswith("after a fix, --job-id d1ibmjob reads them without a new run")


def test_ibm_readable_results_still_work(monkeypatch, capsys, tmp_path):
    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "result_error", None)
    monkeypatch.setattr(_IBMSampler, "pubs", [_pub(meas=_bits({"00": 48, "11": 50, "01": 2}))])

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 0
    assert "P(00) + P(11) = 0.980" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "message", "hint"), [
    ("RuntimeJobFailureError", "Unable to retrieve job result. Error", "the job ended on IBM without results: run again"),
    ("RuntimeInvalidStateError", "Unable to retrieve result for job d1ibmjob. Job was cancelled.",
     "the job was cancelled on IBM: run again"),
    ("RuntimeJobMaxTimeoutError", "Unable to retrieve job result. Job exceeded max execution time",
     "the job hit IBM's execution-time limit: a plain re-run hits it again; use fewer shots or circuits"),
])
def test_ibm_job_that_ended_on_ibm_says_what_to_do(name, message, hint, monkeypatch, capsys, tmp_path):
    import qiskit_ibm_runtime.exceptions as E

    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "result_error", getattr(E, name)(message))

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 2
    err = capsys.readouterr().err
    assert err.strip().endswith(f"{name}: '{message}'; {hint}")
    assert "--job-id" not in err


def test_fetching_an_ibm_job_keeps_its_id_in_errors(monkeypatch):
    from types import SimpleNamespace

    from qlab import backends as B

    job = SimpleNamespace(result=lambda: [_pub()], backend=lambda: SimpleNamespace(name="ibm_fake"))
    monkeypatch.setattr(B, "ibm_service", lambda: SimpleNamespace(job=lambda job_id: job))
    with pytest.raises(B.TargetError, match=r"circuit 'bell' in IBM job d2old: AttributeError"):
        B.fetch_ibm_job("d2old", [C.bell()])
    job.backend = lambda: (_ for _ in ()).throw(RuntimeError("backend lookup failed"))
    with pytest.raises(B.TargetError, match=r"IBM job d2old: RuntimeError: backend lookup failed"):
        B.fetch_ibm_job("d2old", [C.bell()])


def test_transient_reads_the_ibm_status_code():
    from qlab.backends import _transient

    assert _transient(_requests_api_error("Max retries exceeded", -1))
    assert _transient(_requests_api_error("502 Bad Gateway", 502))
    assert _transient(_requests_api_error("429 Too Many Requests", 429))
    assert not _transient(_requests_api_error("400 Bad Request", 400))


def test_ibm_ctrl_c_while_waiting_names_the_job(monkeypatch, capsys, tmp_path):
    cli = _fake_ibm(monkeypatch, tmp_path)
    monkeypatch.setattr(_IBMSampler, "result_error", "interrupt")

    assert cli.main(["bell", "-t", "ibm", "-s", "100"]) == 130
    captured = capsys.readouterr()
    assert "stopped waiting. Fetch later: qlab bell ... --job-id d1ibmjob" in captured.out
    assert "error:" not in captured.err
