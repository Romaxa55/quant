import numpy as np
import pytest
from fdnc_support import A0, RUNS, TRIPLE, TUNA_LIKE

from qlab import backends as B
from qlab import experiments as X
from qlab import fdnc as F


@pytest.mark.parametrize("name, printed", [
    ("20261209-195956-fdnc_4-2-5-qi_Tuna-9.json", "HINT (4.9 sigma), not a result"),
    ("20261206-120303-fdnc_6-3-1-qi_Tuna-9.json", "mediated: lam is -11.4 sigma below zero"),
    ("20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", "Not detected (+2.4 sigma)"),
    ("20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", "Not detected (+0.7 sigma)"),  # 0.77: plain rounding prints +0.8
])
def test_saved_runs_print_sigma_cut_toward_zero(name, printed):
    sets, bits, triple, data = F.load_run(RUNS / name)
    assert printed in "\n".join(F.analyze(sets, bits, triple, data["meta"].get("window", 4096)).lines)


@pytest.mark.parametrize("name, rounds, printed", [
    ("20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", [1, 2],
     ["(A,B): <XX>=+0.623 <ZZ>=+0.740  ->  Bell fidelity >= 0.681 +-", "(0.0167, >= 0.0148)"]),
    ("20261206-120303-fdnc_6-3-1-qi_Tuna-9.json", None, ["Bell fidelity >= -0.044 +-"]),
    ("20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", None, ["= 0.817, >= 0.813 (95%)", "(0.0140, >= 0.0134)"]),
])
def test_saved_hardware_runs_print_the_lower_bounds_quoted_in_readme(name, rounds, printed):
    sets, bits, triple, data = F.load_run(RUNS / name)
    if rounds:
        sets, bits = F.select_rounds(sets, bits, rounds)
    out = "\n".join(F.analyze(sets, bits, triple, data["meta"].get("window", 4096)).lines)
    for text in printed:
        assert text in out


def _memory_strings(bits: np.ndarray) -> list[str]:
    n = bits.shape[1]
    raw = (bits[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
    return [raw[i:i + n] for i in range(0, len(raw), n)]


def test_saved_run_is_reanalysed_and_written_as_strict_json(tmp_path, monkeypatch):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2, 4])
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 20_000, seed=4)]
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    before = json.loads(path.read_text())

    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,2", "--write-metrics"]) == 0

    def reject(constant):
        raise AssertionError(f"non-strict JSON: {constant}")

    data = json.loads(path.read_text(), parse_constant=reject)
    assert data["shots"] == before["shots"] and data["meta"] == before["meta"]
    assert data["analysis"]["use_rounds"] == [1, 2]
    assert data["metrics"]["mediated"]["fit"]["dof"] == 0 and data["metrics"]["mediated"]["fit_p"] is None
    assert data["metrics"]["flags"] == [] and data["metrics"]["lam_sigma"] < 3
    assert cli._finite({"a": [float("nan"), 1.0, float("inf")]}) == {"a": [None, 1.0, None]}


def _rec(name, status="completed", content="ok", batch=1, job=1, raw=("1", "0")):
    from qlab.backends import QIJobRecord

    return QIJobRecord(batch, job, name, status, content, {"1": 1, "0": 1} if raw else None, list(raw) if raw else None)


def test_resume_uses_only_jobs_that_ran_this_exact_file():
    from qlab.backends import TargetError, match_qi_jobs

    exp = X.fdnc(TRIPLE, [1, 2])
    a, b, c, d = (qc.name for qc in exp.circuits[:4])
    expected = {qc.name: "ok" for qc in exp.circuits}
    got = match_qi_jobs([_rec(a), _rec(b, content="other qubits"), _rec(c, status="failed"),
                         _rec(d, status="running"), _rec("bell", job=9)], exp.circuits, expected)
    assert set(got.found) == {a} and got.pending == [d]
    assert len(got.found[a].bitstrings[0]) == exp.circuits[0].num_clbits  # zero-padded to the register
    assert any("different file" in n for n in got.notes) and any("not part of this experiment" in n for n in got.notes)
    with pytest.raises(TargetError, match="again in batch 2"):
        match_qi_jobs([_rec(a), _rec(a, batch=2)], exp.circuits, expected)


def test_resume_shares_one_string_per_outcome():
    from qlab.backends import match_qi_jobs

    exp = X.fdnc(TRIPLE, [1, 2])
    first = exp.circuits[0]
    twin = next(qc for qc in exp.circuits[1:] if qc.num_clbits == first.num_clbits)
    raw = tuple(str(v) for v in ("1", "0", "1", "11", "1"))
    got = match_qi_jobs([_rec(first.name, raw=raw), _rec(twin.name, raw=raw)], exp.circuits,
                        {qc.name: "ok" for qc in exp.circuits})
    sa, sb = got.found[first.name].bitstrings, got.found[twin.name].bitstrings
    assert sa == [format(int(v, 2), f"0{first.num_clbits}b") for v in raw] and sb == sa
    assert sa[0] is sa[2] is sa[4] is sb[0]  # the same object: memory per outcome, not per shot
    wide = next(qc for qc in exp.circuits if qc.num_clbits != first.num_clbits)
    got = match_qi_jobs([_rec(first.name, raw=raw), _rec(wide.name, raw=raw)], exp.circuits,
                        {qc.name: "ok" for qc in exp.circuits})
    padded = got.found[wide.name].bitstrings[0]
    assert padded == format(1, f"0{wide.num_clbits}b") != got.found[first.name].bitstrings[0]  # other width


def test_resume_refuses_batches_of_another_plan(monkeypatch):
    from types import SimpleNamespace

    from qlab.backends import TargetError, match_qi_jobs
    from qlab.cli import run as R

    iz = X.fdnc(TRIPLE, [1, 2], preps=((0, 0), (0, 1)), phase_bell=True, twirl=8, copies=4, twirl_window_a="IZ")
    full = X.fdnc(TRIPLE, [1, 2], preps=((0, 0), (0, 1)), phase_bell=True, twirl=8, copies=4)
    records = [_rec(qc.name, job=i) for i, qc in enumerate(iz.circuits)]
    got = match_qi_jobs(records, full.circuits, {qc.name: "ok" for qc in full.circuits})
    assert len(got.foreign) == 32 and all(n.endswith("-iz") for n in got.foreign)  # the twirled circuits
    assert len(got.found) == len(full.circuits) - 32  # copies, spam and Bell have the same names and files
    assert match_qi_jobs(records, iz.circuits, {qc.name: "ok" for qc in iz.circuits}).foreign == []

    monkeypatch.setattr(R, "qi_circuit_files", lambda *a, **k: {})
    monkeypatch.setattr(R, "fetch_qi_batches", lambda *a, **k: got)
    args = SimpleNamespace(target="qi:Tuna-9", qi_batches="7")
    target = SimpleNamespace(backend=SimpleNamespace(id=6, name="Tuna-9"), is_hardware=True)
    with pytest.raises(TargetError, match="not mixing two plans in one run"):
        R._resume_qi(args, full, target, 8192, None)


def test_only_transient_errors_are_retried(monkeypatch):
    from qlab import backends as B

    class Status(Exception):
        def __init__(self, status):
            self.status = status

    assert B._transient(OSError()) and B._transient(TimeoutError()) and B._transient(Status(503))
    assert B._transient(Status(429)) and not B._transient(Status(401)) and not B._transient(ValueError())

    class Job:
        def __init__(self, errors):
            self.errors = list(errors)

        def result(self, timeout=None):
            if self.errors:
                raise self.errors.pop(0)
            return "done"

    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    t = B.BackendTarget("qi:Tuna-9", type("Backend", (), {"name": "Tuna-9"})(), is_hardware=True, result_timeout=60)
    assert t._wait(Job([OSError("reset"), Status(502)]), "7", ["7"]) == "done"
    with pytest.raises(B.TargetError, match="resume with --qi-batches"):
        t._wait(Job([Status(401)]), "7", ["7"])
    with pytest.raises(B.TargetError):
        t._wait(Job([OSError()] * B.RESULT_RETRIES), "7", ["7"])


class _BrokenJob:
    def __init__(self, broken):
        self.broken = broken

    def result(self, timeout=None):
        if self.broken == "interrupt":
            raise KeyboardInterrupt
        if self.broken == "result":
            raise ValueError("job failed on the platform")
        return self

    def get_counts(self, i):
        raise ValueError("no counts")


class _GoesOffline:
    """A Tuna-9 stand-in that accepts `accept` batches and then goes offline, as in the sixth run.

    broken: the accepted batches fail later instead ("result", "counts") or Ctrl+C comes while waiting ("interrupt").
    """

    name, num_qubits = "Tuna-9", 9

    def __init__(self, accept, broken=None, error=None):
        from qiskit_aer import AerSimulator

        self.sim, self.accept, self.calls, self.broken = AerSimulator(), accept, 0, broken
        self.error = error or RuntimeError("Tuna-9 is offline, jobs can't be submitted")

    def run(self, part, **opts):
        self.calls += 1
        if self.calls > self.accept:
            raise self.error
        job = _BrokenJob(self.broken) if self.broken else self.sim.run(part, **opts)
        job.batch_job_id = 994745 + self.calls
        return job


def test_backend_going_offline_between_batches_gives_the_resume_hint(monkeypatch, capsys):
    from qlab import cli
    from qlab.cli import (
        run as cli_run,  # make_target and the QI fetchers are looked up in this module
    )

    monkeypatch.setattr(B, "_transpile", lambda circuits, backend, options=None: list(circuits))
    circuits = X.chsh().circuits
    with pytest.raises(B.TargetError, match=r"batch 2 of 2 to Tuna-9: RuntimeError: Tuna-9 is offline.*"
                                            r"submitted so far: 994746 \(resume with --qi-batches\)"):
        B.BackendTarget("qi:Tuna-9", _GoesOffline(1), is_hardware=True, max_circuits=2).run(circuits, 100)
    with pytest.raises(B.TargetError, match="batch 1 of 2") as first:
        B.BackendTarget("qi:Tuna-9", _GoesOffline(0), is_hardware=True, max_circuits=2).run(circuits, 100)
    assert "submitted so far" not in str(first.value) and "may have been created" not in str(first.value)
    with pytest.raises(B.TargetError, match="may have been created on the platform anyway"):
        B.BackendTarget("qi:Tuna-9", _GoesOffline(1, error=OSError("connection reset")), is_hardware=True,
                        max_circuits=2).run(circuits, 100)

    monkeypatch.setattr(cli_run, "make_target", lambda spec, **kw: B.BackendTarget(
        spec, _GoesOffline(1), is_hardware=True, max_circuits=2))
    assert cli.main(["chsh", "-t", "qi:Tuna-9", "-s", "100"]) == 2
    err = capsys.readouterr().err
    assert "Tuna-9 is offline" in err and "submitted so far: 994746 (resume with --qi-batches)" in err


def test_resume_that_fails_again_lists_the_earlier_batches_too(monkeypatch, capsys):
    from qlab import cli
    from qlab.cli import (
        run as cli_run,  # make_target and the QI fetchers are looked up in this module
    )

    monkeypatch.setattr(B, "_transpile", lambda circuits, backend, options=None: list(circuits))
    circuits = X.chsh().circuits
    done = {qc.name: B.RunResult({"00": 100}, None) for qc in circuits[:2]}
    monkeypatch.setattr(cli_run, "qi_circuit_files", lambda *a, **k: {})
    monkeypatch.setattr(cli_run, "fetch_qi_batches", lambda *a, **k: B.QIFetch(done, [], [], dict.fromkeys(done, 994700)))
    monkeypatch.setattr(cli_run, "make_target", lambda spec, **kw: B.BackendTarget(
        spec, _GoesOffline(0), is_hardware=True, max_circuits=2))
    resume = ["chsh", "-t", "qi:Tuna-9", "-s", "100", "--qi-batches", "994700"]
    assert cli.main(resume) == 2
    err = capsys.readouterr().err
    assert "submitting new batch 1 of 1" in err and "submitted so far: 994700 (resume with --qi-batches)" in err

    def target(*args, **kw):
        monkeypatch.setattr(cli_run, "make_target", lambda spec, **_: B.BackendTarget(
            spec, _GoesOffline(*args, **kw), is_hardware=True, max_circuits=1))

    for broken in (None, "result", "counts"):
        target(1, broken)
        assert cli.main(resume) == 2
        assert "submitted so far: 994700,994746 (resume with --qi-batches)" in capsys.readouterr().err, broken
    target(1, "interrupt")
    assert cli.main([*resume[:-1], "994700, 994699"]) == 130
    assert "--qi-batches 994700,994699,994746" in capsys.readouterr().out


def test_run_without_per_shot_data_is_still_saved(tmp_path, monkeypatch):
    import json

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2])
    results = [RunResult({"0" * qc.num_clbits: 2}, ["0" * qc.num_clbits] * 2) for qc in exp.circuits]
    results[3] = RunResult({"000": 2}, None)
    results[5] = RunResult({"0": 2}, ["0", "0"])
    path = cli._save(exp, Execution("qi:Tuna-9", "Tuna-9", True, results, ["1"]), None)
    shots = json.loads(path.read_text())["shots"]
    assert "error" in shots[3] and shots[5]["raw"] == ["0", "0"] and "error" not in shots[0]
    with pytest.raises(ValueError, match=exp.circuits[3].name):
        F.load_run(path)


def test_from_run_reports_bad_input_instead_of_a_traceback(tmp_path, monkeypatch, capsys):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, [1, 2])
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 5_000, seed=1)]
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    assert cli.main(["fdnc", "--from-run", str(path), "--use-rounds", "1,3"]) == 2
    assert "this run has k in [1, 2]" in capsys.readouterr().err
    assert cli.main(["fdnc", "--from-run", str(tmp_path / "missing.json")]) == 2
    data = json.loads(path.read_text())
    data["note"] = "invalid for k >= 2"
    path.write_text(json.dumps(data))
    assert cli.main(["fdnc", "--from-run", str(path), "--write-metrics"]) == 2
    assert "carries a note" in capsys.readouterr().err
    assert json.loads(path.read_text())["metrics"] is None


def test_resume_records_sources_and_explains_a_full_rejection():
    from qlab.backends import match_qi_jobs

    exp = X.fdnc(TRIPLE, [1, 2])
    a, b = (qc.name for qc in exp.circuits[:2])
    expected = {qc.name: "ok" for qc in exp.circuits}
    got = match_qi_jobs([_rec(a, batch=5), _rec(b, batch=6)], exp.circuits, expected)
    assert got.source == {a: 5, b: 6} and got.rejected_files == 0
    got = match_qi_jobs([_rec(a, content="old"), _rec(b, content="old")], exp.circuits, expected)
    assert got.found == {} and got.rejected_files == 2
    assert any("Qiskit or the backend's Target changed" in n for n in got.notes)


def test_analysis_restricted_to_preparations_and_inconsistent_runs():
    sets = F.plan((1, 2))
    bits = list(F.simulate(sets, TRIPLE, TUNA_LIKE, 20_000, seed=2))
    res = F.analyze(sets, bits, TRIPLE, preps=A0)
    assert res.metrics["preparations"] == ["0+", "0-"]
    assert set(res.metrics["mediated"]["per_preparation"]) == {"0+", "0-"}
    full = F.analyze(sets, bits, TRIPLE)
    assert "preparations" not in full.metrics and len(full.metrics["mediated"]["per_preparation"]) == 4
    i = next(i for i, s in enumerate(sets) if s.variant == "mediated" and s.rounds == 2 and s.sa == 1)
    with pytest.raises(ValueError, match="differ from the no-gate"):
        F.analyze(sets[:i] + sets[i + 1:], bits[:i] + bits[i + 1:], TRIPLE)
    only = F.plan((1, 2), preps=A0)
    only_bits = list(F.simulate(only, TRIPLE, TUNA_LIKE, 4_000, seed=3))
    with pytest.raises(ValueError, match="not in this run"):
        F.analyze(only, only_bits, TRIPLE, preps=A0 + ((1, 1),))


def test_from_run_with_preparations_notes_a_choice_made_at_reanalysis(tmp_path, monkeypatch, capsys):
    import json
    from collections import Counter

    from qlab import cli
    from qlab.backends import Execution, RunResult

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))

    def saved(exp, seed):
        sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
        strings = [_memory_strings(b) for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 8_000, seed=seed)]
        ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
        return cli._save(exp, ex, None)

    path = saved(X.fdnc(TRIPLE, [1, 2]), 6)
    assert cli.main(["fdnc", "--from-run", str(path), "--preps", "0+,0-", "--write-metrics"]) == 0
    out = capsys.readouterr().out
    assert "preparations restricted to 0+, 0-" in out and "Preparations: 0+, 0- only" in out
    data = json.loads(path.read_text())
    assert data["analysis"]["preps"] == ["0+", "0-"] and data["metrics"]["preparations"] == ["0+", "0-"]
    assert "restricted" in data["analysis"]["note"]
    assert cli.main(["fdnc", "--from-run", str(path), "--preps", "0+,2-"]) == 2

    own = saved(X.fdnc(TRIPLE, [1, 2], preps=A0, phase_bell=True), 7)
    assert cli.main(["fdnc", "--from-run", str(own)]) == 0
    out = capsys.readouterr().out
    assert "restricted" not in out and "Preparations: 0+, 0- only" in out and "bellp" not in out
    assert cli.main(["fdnc", "--from-run", str(own), "--preps", "1+,1-"]) == 2
    assert cli.main(["fdnc", "--from-run", str(own), "--phase-robust-bell"]) == 2


@pytest.mark.parametrize("name", ["20261206-053653-fdnc_4-2-5-qi_Tuna-9.json", "20261206-120303-fdnc_6-3-1-qi_Tuna-9.json",
                                  "20261206-135438-fdnc_4-2-5-qi_Tuna-9.json", "20261209-195956-fdnc_4-2-5-qi_Tuna-9.json"])
def test_saved_runs_keep_their_circuit_order(name):
    """The resume and provenance checks rebuild a run's circuits from its options: the plan must not move."""
    import json

    meta = json.loads((RUNS / name).read_text())["meta"]
    sets = [F.setting_from_name(n) for n in meta["settings"]]
    rounds = sorted({s.rounds for s in sets if s.variant in F.WITNESSES})
    preps = F.parse_preps(",".join(meta["preps"])) if "preps" in meta else F.SIGNS
    variants = ("mediated", "mediated-barrier") if "witness" in meta else F.VARIANTS  # the fourth run: --mid-barrier
    assert [s.name for s in F.plan(rounds, variants, preps=preps, phase_bell="bell" in meta)] == meta["settings"]
