import math

import pytest

from qlab import experiments as X
from qlab import whisper as W


def _pause_counts(turn: dict, length: dict | None = None, wobble: float = 0.5, n: int = 8192,
                  jitter: dict | None = None, k: bool = False, zero: tuple[int, str] | None = None):
    """Exact counts for pause_plan(k): receiver r after variant v points at turn[v][r] deg with length length[v][r];
    each repeat is turned by a small wobble (deg) shared by the whole batch, so it cancels in a pair; jitter (deg)
    turns only the named variants, alternating with the repeat, so it does not cancel; zero = (batch, variant)
    whose vectors have length 0. Every circuit has exactly n shots."""
    length, jitter = length or {}, jitter or {}
    pairs = W.PAUSE_K_PAIRS if k else W.PAUSE_PAIRS
    out = []
    for qc in W.pause_plan(k):
        _, _, b, v, basis = qc.name.rsplit("-", 4)
        rep = int(b) // len(pairs)
        p = {}
        for r in W.RECEIVERS:
            a = math.radians(turn[v][r] + (1 if rep % 2 == 0 else -1) * wobble
                             + (1 - 2 * (rep // 2 % 2)) * jitter.get(v, 0.0))
            L = 0.0 if zero == (int(b), v) else length.get(v, {}).get(r, 0.95)
            p[r] = (1 + L * (math.cos(a) if basis == "x" else math.sin(a))) / 2
        counts = {f"{b6}{b1}000": round((p[1] if b1 == 0 else 1 - p[1]) * (p[6] if b6 == 0 else 1 - p[6]) * n)
                  for b1 in (0, 1) for b6 in (0, 1)}
        top = max(counts, key=counts.get)
        counts[top] += n - sum(counts.values())
        out.append(counts)
    return out


def _turns(meas, wait, w80=None, long=None, k2=None, k3=None):
    """Turns (deg) of each variant from 'none', per receiver; a number means the same for both receivers."""
    def per(d):
        return d if isinstance(d, dict) else {r: d for r in W.RECEIVERS}

    meas, wait = per(meas), per(wait)
    shift = {"meas": meas, "wait": wait,
             "w80": per(w80) if w80 is not None else {r: 2 * wait[r] for r in W.RECEIVERS},
             "long": per(long) if long is not None else {r: 3 * wait[r] for r in W.RECEIVERS},
             "k2": per(k2) if k2 is not None else {r: 2 * meas[r] for r in W.RECEIVERS},
             "k3": per(k3) if k3 is not None else {r: 3 * meas[r] for r in W.RECEIVERS}}
    t = {"none": {1: -5.0, 6: -1.0}}
    for v, d in shift.items():
        t[v] = {r: t["none"][r] + d[r] for r in W.RECEIVERS}
    return t


SHORT_LONG = {"long": {1: 0.5, 6: 0.4}}  # the 20 us pause shrinks the vectors: it takes time


TYPICAL = {1: 133.0, 6: -40.0}


@pytest.mark.parametrize(("k", "size"), [(False, 128), (True, 64)])
def test_pause_plan_compares_inside_batches_and_flips_the_order(k, size):
    plan = W.pause_plan(k)
    pairs = W.PAUSE_K_PAIRS if k else W.PAUSE_PAIRS
    assert len(plan) == 4 * len(W.pause_batches(k)) == size
    for b, pair in enumerate(W.pause_batches(k)):
        batch = plan[4 * b:4 * b + 4]
        assert {qc.name.split("-")[2] for qc in batch} == {f"{b:02d}"}
        first = batch[0].name.split("-")[3]
        assert first == pair[(b // len(pairs)) % 2]
        assert [qc.name.split("-")[3] for qc in batch] == [first, first, *[v for v in pair if v != first] * 2]
        assert [qc.name.split("-")[4] for qc in batch] == ["x", "y", "x", "y"]


def test_pause_circuits_wait_on_every_qubit_and_space_the_measurements():
    wait = next(qc for qc in W.pause_plan() if qc.name.endswith("-wait-x"))
    delays = [ci for ci in wait.data if ci.operation.name == "delay"]
    assert {wait.find_bit(q).index for ci in delays for q in ci.qubits} == set(range(W.WIDTH))
    assert {ci.operation.duration for ci in delays} == {40} and {ci.operation.unit for ci in delays} == {"dt"}
    assert not any(ci.operation.name == "measure" and wait.find_bit(ci.qubits[0]).index == W.NEAR for ci in wait.data)
    k3 = next(qc for qc in W.pause_plan(k=True) if qc.name.endswith("-k3-y"))
    ops = [(ci.operation.name, k3.find_bit(ci.qubits[0]).index) for ci in k3.data
           if ci.operation.name in ("measure", "delay") and k3.find_bit(ci.qubits[0]).index == W.NEAR]
    assert ops == [("measure", 3), ("delay", 3), ("measure", 3), ("delay", 3), ("measure", 3)]
    assert not any(qc.name.split("-")[3] in ("k2", "k3") for qc in W.pause_plan())


@pytest.mark.parametrize(("meas", "wait", "w80", "verdict"), [
    (133.0, 2.0, None, "MEASUREMENT"),
    (133.0, 130.0, None, "TIME"),  # the 1.6 us pause turns twice as much: 260 deg
    (133.0, 130.0, 130.0, "UNCLEAR"),  # the same 800 ns turn, but not twice that over 1.6 us
    (133.0, 2.0, 30.0, "UNCLEAR"),  # the 800 ns pause does not turn it, the 1.6 us one does
    (133.0, 60.0, None, "MIXED"),
    (5.0, 1.0, None, "CANNOT"),
])
def test_pause_verdicts(meas, wait, w80, verdict):
    lines, m = W.analyze_pause(_pause_counts(_turns({1: meas, 6: -40.0}, {1: wait, 6: 1.0},
                                                    w80={1: w80, 6: 2.0} if w80 is not None else None), SHORT_LONG))
    assert m["long_pause_works"]
    assert m["receivers"]["q1"]["verdict"] == verdict
    assert m["receivers"]["q1"]["measurement"] == pytest.approx(meas, abs=0.5)
    assert m["receivers"]["q6"]["verdict"] == "MEASUREMENT"
    assert m["answer"] == verdict
    same = verdict == "MEASUREMENT"
    assert lines[-1] == f"Answer (q1): {verdict}; q6: MEASUREMENT" + ("" if same else
                                                                       " (they differ: both stand, no common answer)")


def test_pause_tolerance_shrinks_with_a_small_measurement_turn():
    # q6 turns by -40 deg: the tolerance is 15% of that, 6 deg; a pause of -8 deg is no longer "no turn"
    _, m = W.analyze_pause(_pause_counts(_turns(TYPICAL, {1: 2.0, 6: -8.0}), SHORT_LONG))
    assert m["receivers"]["q1"]["verdict"] == "MEASUREMENT"
    assert m["receivers"]["q6"]["verdict"] == "MIXED"


@pytest.mark.parametrize(("w", "dm", "w80", "verdict"), [
    (178.0, 1.0, -4.0, "TIME"),  # across +-180: 2 * 178 = 356 = -4
    (2.0, 131.0, 4.0, "MEASUREMENT"),
    (2.0, 131.0, 4.0, "UNCLEAR"),  # the same, with the 1.6 us pause's error above the limit
])
def test_pause_verdict_wraps_and_counts_every_error(w, dm, w80, verdict):
    w80_se = 0.5 if verdict != "UNCLEAR" else 3.5
    assert W.pause_verdict(w, 0.5, dm, 0.5, w80, w80_se, True).split(":")[0] == verdict


def test_pause_without_a_sign_that_wait_takes_time_judges_nothing():
    lines, m = W.analyze_pause(_pause_counts(_turns(TYPICAL, 0.0, long=0.0)))
    assert not m["long_pause_works"]
    assert {v["verdict"] for v in m["receivers"].values()} == {"CANNOT"}
    assert any("verdicts below are void" in line for line in lines)


def test_pause_long_control_passes_on_a_turn_alone():
    _, m = W.analyze_pause(_pause_counts(_turns(TYPICAL, 2.0, long=40.0)))
    assert m["long_pause_works"]
    assert m["turns"]["none->long/q1"]["ratio"] == pytest.approx(1.0, abs=0.01)
    assert m["receivers"]["q1"]["verdict"] == "MEASUREMENT"


@pytest.mark.parametrize("variant", ["wait", "meas"])
def test_pause_large_spread_is_unclear(variant):
    _, m = W.analyze_pause(_pause_counts(_turns(TYPICAL, 2.0), SHORT_LONG, jitter={variant: 12.0}))
    r = m["receivers"]["q1"]
    assert r["verdict"] == "UNCLEAR"
    if variant == "meas":  # only the measurement's turn over the pause scatters
        assert r["pause_se"] < 1.0 < 3.0 < r["meas_minus_pause_se"]


def test_pause_length_ratio_survives_a_vector_of_length_zero():
    # batch 3 is the first none -> long pair; its 'none' circuits read a vector of length 0
    _, m = W.analyze_pause(_pause_counts(_turns(TYPICAL, 2.0), SHORT_LONG, zero=(3, "none")))
    ratio = m["turns"]["none->long/q1"]["ratio"]
    assert not math.isnan(ratio) and ratio < 0.9
    assert m["long_pause_works"]


def test_pause_refuses_a_wrong_number_of_circuits():
    with pytest.raises(ValueError, match="expected 128 circuits, got 127"):
        W.analyze_pause(_pause_counts(_turns(TYPICAL, 0.0), SHORT_LONG)[:-1])


def test_pause_k_turns_add_up_in_the_report():
    lines, m = W.analyze_pause_k(_pause_counts(_turns(TYPICAL, 0.0), k=True))
    k2 = next(line for line in lines if "2 measurements in a row" in line)
    assert "-94.0 deg, if the turns add up -94.0" in k2
    assert m["receivers"]["q1"]["k3"]["turn"] == pytest.approx(39.0, abs=0.5)


def test_pause_batch_warning_is_the_same_live_and_from_a_file():
    from qlab.backends import Execution, RunResult

    assert W.pause_batch_warning(32) is None and W.pause_batch_warning(16, k=True) is None
    counts = _pause_counts(_turns(TYPICAL, 2.0), SHORT_LONG)
    rep = X.whisper_pause().analyze(Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(c) for c in counts],
                                              [str(i) for i in range(33)]))
    assert rep.lines[-1] == W.pause_batch_warning(33)
    assert "the results are unclear until the grouping is checked" in rep.lines[-1]
    assert rep.metrics["batch_warning"] == 33


def _pause_run(tmp_path, k=False, jobs=None, **change):
    import json

    exp = X.whisper_pause(k)
    counts = _pause_counts(_turns(TYPICAL, 2.0), None if k else SHORT_LONG, k=k)
    data = {"experiment": exp.name, "backend": "Tuna-9", "is_hardware": True,
            "job_ids": [str(i) for i in range(jobs if jobs is not None else len(W.pause_batches(k)))],
            "counts": counts, "meta": json.loads(json.dumps(exp.meta))}
    for key, fn in change.items():
        fn(data)
    run = tmp_path / f"{exp.name}.json"
    run.write_text(json.dumps(data))
    return run, counts


@pytest.mark.parametrize("k", [False, True])
def test_pause_from_run_repeats_the_analysis(k, tmp_path, capsys):
    from qlab.cli import main

    run, counts = _pause_run(tmp_path, k)
    assert main(["whisper", "--from-run", str(run)]) == 0
    expected = (W.analyze_pause_k if k else W.analyze_pause)(counts)[0]
    assert capsys.readouterr().out.splitlines()[1:] == expected
    run, _ = _pause_run(tmp_path, k, jobs=5)
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == W.pause_batch_warning(5, k)


@pytest.mark.parametrize("change", [
    lambda d: d["meta"]["pause"]["cycles"].update(wait=41),
    lambda d: d["meta"]["pause"].setdefault("rules", {}).update(tol_deg=12.0),  # the second run has no rules
    lambda d: d["meta"]["circuits"].__setitem__(0, "whisper-pause-00-long-x"),
    lambda d: [c.update({"00000": c.get("00000", 0) + 1}) for c in d["counts"]],  # 8193 shots
])
@pytest.mark.parametrize("k", [False, True])
def test_pause_from_run_refuses_another_plan(change, k, tmp_path, capsys):
    from qlab.cli import main

    run, _ = _pause_run(tmp_path, k, change=change)
    assert main(["whisper", "--from-run", str(run)]) == 2
    assert "other circuits, order, waits, rules or shots" in capsys.readouterr().err


@pytest.mark.parametrize(("argv", "message"), [
    (["whisper", "--pause", "--pair"], "give one of them"),
    (["whisper", "--pause", "--pause-k"], "give one of them"),
    (["whisper", "--pause", "-s", "1000"], "fixes 8192 shots per circuit, not 1000"),
])
def test_pause_cli_guards(argv, message, capsys):
    from qlab.cli import main

    assert main(argv) == 2
    assert message in capsys.readouterr().err
