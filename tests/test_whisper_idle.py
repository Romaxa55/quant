import math

import pytest

from qlab import experiments as X
from qlab import whisper as W


def _idle_counts(khz: dict, intercept: dict | None = None, n: int = 8192, jitter: float = 0.0,
                 quantum: int | None = None):
    """Exact counts for idle_plan(): after a wait of c cycles receiver r points at intercept[r] + 360 khz[r] t deg
    (none: at 0); quantum rounds every wait down to a multiple of that many cycles (a server that ignores fine
    waits); jitter (deg) turns the waits, alternating with the repeat, so it does not cancel inside a batch."""
    intercept = intercept or {}
    out = []
    for qc in W.idle_plan():
        _, _, b, v, basis = qc.name.rsplit("-", 4)
        rep = int(b) // len(W.IDLE_CYCLES)
        c = 0 if v == "none" else int(v[1:])
        if quantum:
            c = c // quantum * quantum
        p = {}
        for r in W.RECEIVERS:
            turn = 0.0 if v == "none" else (intercept.get(r, 0.0) + 360 * khz[r] * 1e3 * c * 20e-9
                                             + (1 - 2 * (rep % 2)) * jitter)
            a = math.radians(turn - 5.0)
            p[r] = (1 + 0.95 * (math.cos(a) if basis == "x" else math.sin(a))) / 2
        counts = {f"{b6}{b1}": round((p[1] if b1 == 0 else 1 - p[1]) * (p[6] if b6 == 0 else 1 - p[6]) * n)
                  for b1 in (0, 1) for b6 in (0, 1)}
        top = max(counts, key=counts.get)
        counts[top] += n - sum(counts.values())
        out.append(counts)
    return out


def test_idle_plan_pairs_every_pause_with_none_inside_a_batch():
    plan = W.idle_plan()
    assert len(plan) == 4 * len(W.idle_batches()) == 128
    for b, n in enumerate(W.idle_batches()):
        batch = plan[4 * b:4 * b + 4]
        first = "none" if (b // len(W.IDLE_CYCLES)) % 2 == 0 else f"w{n:02d}"
        assert [qc.name.split("-")[3] for qc in batch][:2] == [first, first]
        assert {qc.name.split("-")[3] for qc in batch} == {"none", f"w{n:02d}"}
    w30 = next(qc for qc in plan if qc.name.endswith("-w30-x"))
    delays = [ci for ci in w30.data if ci.operation.name == "delay"]
    assert {w30.find_bit(q).index for ci in delays for q in ci.qubits} == set(range(W.WIDTH))
    assert {ci.operation.duration for ci in delays} == {30}
    assert not any(ci.operation.name == "delay" for ci in next(qc for qc in plan if "-none-" in qc.name).data)


@pytest.mark.parametrize(("q1", "alias"), [(-752.0, -1), (498.0, 0), (1748.0, 1)])  # 800 ns turn near step 5's
def test_idle_names_the_alias(q1, alias):
    lines, m = W.analyze_idle(_idle_counts({1: q1, 6: -152.0}, {1: -6.6}))
    r = m["receivers"]["q1"]
    assert r["alias"] == alias and r["verdict"] == "ALIAS" and m["answer"] == f"ALIAS {alias:+d}"
    assert r["khz"] == pytest.approx(q1, abs=5)
    assert r["intercept"] == pytest.approx(-6.6, abs=0.5)
    assert m["receivers"]["q6"]["alias"] == 0
    assert lines[-1] == f"Answer (q1): ALIAS {alias:+d}; q6: ALIAS +0"


def test_idle_descriptive_line_applies_the_600_ns_turn_to_step_5():
    lines, _ = W.analyze_idle(_idle_counts({1: -775.0, 6: -152.0}))
    q1 = next(line for line in lines if line.strip().startswith("descriptive") and "seen -23.5" in line)
    assert "meas->k2 -30.8 / -30.8 (seen -23.5)" in q1  # 136.6 + (-167.4) deg, no intercept
    lines, _ = W.analyze_idle(_idle_counts({1: -752.0, 6: -152.0}, {1: -6.6}))
    q1 = next(line for line in lines if line.strip().startswith("descriptive") and "seen -23.5" in line)
    assert "600 ns turn -169.0 measured, -162.4 by the line's slope" in q1


def test_idle_dropped_pauses_or_a_drift_are_unclear_not_a_false_alias():
    _, m = W.analyze_idle(_idle_counts({1: 0.0, 6: 0.0}))  # the server drops every wait
    assert {v["verdict"] for v in m["receivers"].values()} == {"UNCLEAR"}
    lines, m = W.analyze_idle(_idle_counts({1: -600.0, 6: -152.0}))  # q1 drifted by 175 kHz since step 5
    assert m["receivers"]["q1"]["verdict"] == "UNCLEAR" and m["receivers"]["q6"]["verdict"] == "ALIAS"
    assert any("moved by" in line and "alias numbers do not carry over" in line for line in lines)


def test_idle_coarse_rounding_of_the_pauses_breaks_the_line():
    lines, m = W.analyze_idle(_idle_counts({1: -775.0, 6: -152.0}, quantum=10))  # 200 ns steps
    assert m["receivers"]["q1"]["verdict"] == "UNCLEAR"
    assert any(line.startswith("  q1:") and "do not grow linearly" in line for line in lines)


def test_idle_server_that_ignores_fine_waits_is_unclear():
    _, m = W.analyze_idle(_idle_counts({1: -775.0, 6: -152.0}, quantum=40))
    assert m["receivers"]["q1"]["verdict"] == "UNCLEAR" and m["receivers"]["q6"]["verdict"] == "UNCLEAR"


def test_idle_too_fast_to_unwrap_is_unclear():
    # 153 deg per 100 ns, yet the 800 ns turn is step 5's +136.7: only rule 1 stops a false ALIAS +3
    lines, m = W.analyze_idle(_idle_counts({1: 4247.6, 6: -152.0}, {1: -6.6}))
    assert m["receivers"]["q1"]["verdict"] == "UNCLEAR"
    assert m["receivers"]["q6"]["verdict"] == "ALIAS"
    assert any(line.startswith("  q1:") and "unwrap is unsafe" in line for line in lines)


def test_idle_scattered_repeats_are_unclear():
    _, m = W.analyze_idle(_idle_counts({1: -775.0, 6: -152.0}, jitter=25.0))
    assert {v["verdict"] for v in m["receivers"].values()} == {"UNCLEAR"}
    assert all(v["khz_se"] > 50 for v in m["receivers"].values())


def test_idle_verdict_needs_the_fit_near_an_alias():
    assert W.idle_verdict([10.0] * 8, 1.0, -775.0, 5.0, 136.8, 136.7)[1] == -1
    verdict, k = W.idle_verdict([10.0] * 8, 1.0, -150.0, 5.0, 136.8, 136.7)  # half way between +475 and -775
    assert k is None and verdict.startswith("UNCLEAR") and "nearest alias" in verdict
    for bad in ({"f_se": math.nan}, {"f": math.nan}, {"turn800": math.nan}, {"resid": math.nan},
                {"steps": [math.nan] + [10.0] * 7}):
        args = {"steps": [10.0] * 8, "resid": 1.0, "f": -775.0, "f_se": 5.0, "turn800": 136.8, "step5": 136.7} | bad
        verdict, k = W.idle_verdict(**args)
        assert k is None and verdict == "UNCLEAR: the fit is not finite"


def test_idle_refuses_a_wrong_number_of_circuits():
    with pytest.raises(ValueError, match="expected 128 circuits, got 127"):
        W.analyze_idle(_idle_counts({1: -775.0, 6: -152.0})[:-1])


def _idle_run(tmp_path, jobs=32, change=None):
    import json

    exp = X.whisper_idle()
    counts = _idle_counts({1: -775.0, 6: -152.0})
    data = {"experiment": exp.name, "backend": "Tuna-9", "is_hardware": True, "job_ids": [str(i) for i in range(jobs)],
            "counts": counts, "meta": json.loads(json.dumps(exp.meta))}
    if change:
        change(data)
    run = tmp_path / "idle.json"
    run.write_text(json.dumps(data))
    return run, counts


def test_idle_from_run_repeats_the_analysis_and_warns_about_batches(tmp_path, capsys):
    from qlab.cli import main

    run, counts = _idle_run(tmp_path)
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == W.analyze_idle(counts)[0]
    run, _ = _idle_run(tmp_path, jobs=31)
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == W.idle_batch_warning(31)


@pytest.mark.parametrize("change", [
    lambda d: d["meta"]["idle"]["rules"].update(alias_tol_khz=300.0),
    lambda d: d["meta"]["circuits"].__setitem__(0, "whisper-idle-00-w05-x"),
    lambda d: [c.update({"00": c.get("00", 0) + 1}) for c in d["counts"]],
])
def test_idle_from_run_refuses_another_plan(change, tmp_path, capsys):
    from qlab.cli import main

    run, _ = _idle_run(tmp_path, change=change)
    assert main(["whisper", "--from-run", str(run)]) == 2
    assert "other circuits, order, waits, rules or shots" in capsys.readouterr().err


@pytest.mark.parametrize(("argv", "message"), [
    (["whisper", "--idle", "--pause"], "give one of them"),
    (["whisper", "--idle", "-s", "1000"], "fixes 8192 shots per circuit, not 1000"),
])
def test_idle_cli_guards(argv, message, capsys):
    from qlab.cli import main

    assert main(argv) == 2
    assert message in capsys.readouterr().err
