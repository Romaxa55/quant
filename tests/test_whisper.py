import math

import pytest
from qiskit import transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qlab import experiments as X
from qlab import whisper as W

TUNA9 = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]
TURN = {1: 133.0, 6: -35.0}  # what measuring q3 did to q1 and q6 in the probes of 2026-12-06


def _with_crosstalk(qc):
    """The circuit plus the turn Tuna-9 gives the receivers while q3 is measured (the simulator has no crosstalk)."""
    qc = qc.copy()
    if not any(i.operation.name == "measure" and qc.find_bit(i.qubits[0]).index == W.NEAR for i in qc.data):
        return qc
    second = [k for k, i in enumerate(qc.data) if i.operation.name == "barrier"][1]
    for r, deg in TURN.items():
        qc.data.insert(second, CircuitInstruction(RZGate(math.radians(deg)), [qc.qubits[r]]))
    return qc


def _run(circuits, shots=20000, memory=False):
    sim = AerSimulator(seed_simulator=3)
    res = sim.run(transpile([_with_crosstalk(c) for c in circuits], sim, optimization_level=1), shots=shots,
                  memory=memory).result()
    counts = [res.get_counts(i) for i in range(len(circuits))]
    return (counts, [res.get_memory(i) for i in range(len(circuits))]) if memory else counts


def test_bits_round_trip():
    assert W.from_bits(W.to_bits("HELLO")) == "HELLO"
    assert W.to_bits("A") == [0, 1, 0, 0, 0, 0, 0, 1]


def test_calibration_sees_the_turn_and_the_decoder_reads_the_message():
    lines, metrics = W.analyze_calibration(_run(W.calibration_plan()))
    for r, deg in TURN.items():
        assert metrics["decoder"][f"q{r}"]["turn_deg"] == pytest.approx(deg, abs=2)
        assert metrics["decoder"][f"q{r}"]["expected_error"] == pytest.approx(
            0.5 - abs(math.sin(math.radians(deg) / 2)) / 2, abs=0.01)
    assert metrics["vectors"]["none-q1"]["length"] == pytest.approx(1, abs=0.02)
    dec = {r: metrics["decoder"][f"q{r}"]["angle_deg"] for r in W.RECEIVERS}
    exp = X.whisper("Hi", dec)
    counts, shots = _run(exp.circuits, shots=4000, memory=True)
    lines, m = W.analyze_message(counts, W.to_bits("Hi"), shots)
    assert m["receivers"]["q1"]["decoded"] == "Hi" and m["receivers"]["q1"]["bit_errors"] == 0
    assert m["receivers"]["q1"]["error_per_shot"] == pytest.approx(0.0415, abs=0.01)
    assert m["receivers"]["q6"]["error_per_shot"] == pytest.approx(0.35, abs=0.02)
    assert lines[-1] == "Sent: 'Hi'"


def test_no_crosstalk_means_no_channel():
    sim = AerSimulator(seed_simulator=5)
    res = sim.run(transpile(W.calibration_plan(), sim), shots=20000).result()
    _, metrics = W.analyze_calibration([res.get_counts(i) for i in range(6)])
    for r in W.RECEIVERS:
        assert metrics["decoder"][f"q{r}"]["expected_error"] == pytest.approx(0.5, abs=0.01)


def test_receivers_see_no_gate_between_preparation_and_readout():
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9, seed=1)
    exp = X.whisper("A", {1: 100.0, 6: -20.0})
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, **exp.transpile)
    for qc, bit in zip(pm.run(exp.circuits), W.to_bits("A"), strict=True):
        assert not any(i.operation.num_qubits == 2 for i in qc.data)
        bars = [k for k, i in enumerate(qc.data) if i.operation.name == "barrier"]
        between = qc.data[bars[0] + 1: bars[1]]
        assert [(i.operation.name, qc.find_bit(i.qubits[0]).index) for i in between] == [
            ("measure", W.NEAR if bit else W.FAR)]
    W.check_layout(TUNA9)
    with pytest.raises(ValueError, match="must not be coupled"):
        W.check_layout([*TUNA9, (1, 5)])


def test_cli_calibration_on_the_simulator_and_a_message_needs_a_decoder(capsys):
    from qlab.cli import main

    assert main(["whisper", "-s", "200", "--seed", "1"]) == 0
    assert "Receivers' Bloch vectors" in capsys.readouterr().out
    assert main(["whisper", "--message", "Hi", "-s", "100"]) == 2
    assert "needs the decoder angle" in capsys.readouterr().err


def test_from_run_reanalyses_a_saved_message_offline(tmp_path, capsys):
    import json

    from qlab import fdnc as F
    from qlab.cli import main

    exp = X.whisper("Hi", {1: 100.0, 6: -20.0})
    counts, shots = _run(exp.circuits, shots=500, memory=True)
    packed = [F.pack(F.bits_from_strings(s, 3)) for s in shots]
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"experiment": "whisper", "backend": "Tuna-9", "job_ids": ["1"], "counts": counts,
                               "shots": packed, "meta": exp.meta}))
    assert main(["whisper", "--from-run", str(run)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1:] == W.analyze_message(counts, W.to_bits("Hi"), shots)[0]


def test_a_receiver_that_hears_nothing_shows_no_channel_whatever_the_share_of_ones():
    """Pooled over all shots, a lopsided message made a deaf receiver look like a channel (review of PR #22)."""
    exp = X.whisper("AAAAA", {1: 30.0, 6: -60.0})  # 'A' = 01000001: a quarter of the bits are 1
    sim = AerSimulator(seed_simulator=9)
    res = sim.run(transpile(exp.circuits, sim), shots=4000).result()
    lines, m = W.analyze_message([res.get_counts(i) for i in range(len(exp.circuits))], W.to_bits("AAAAA"))
    for r in W.RECEIVERS:
        assert m["receivers"][f"q{r}"]["error_per_shot"] == pytest.approx(0.5, abs=0.01)
        assert m["receivers"][f"q{r}"]["channel_sigma"] < W.CHANNEL_SIGMA
    assert sum("channel not shown" in line for line in lines) == 2


def test_single_shot_and_first_five_decoding():
    _, metrics = W.analyze_calibration(_run(W.calibration_plan()))
    dec = {r: metrics["decoder"][f"q{r}"]["angle_deg"] for r in W.RECEIVERS}
    exp = X.whisper("Hi", dec)
    counts, shots = _run(exp.circuits, shots=200, memory=True)
    lines, m = W.analyze_message(counts, W.to_bits("Hi"), shots)
    q1 = m["receivers"]["q1"]
    assert q1["first_five"] == "Hi"
    wrong_single = sum(a != b for a, b in zip(W.to_bits(q1["single_shot"]), W.to_bits("Hi"), strict=True))
    assert wrong_single <= 4  # about 4% per shot
    assert any(line.startswith("  from one shot per bit:") for line in lines)


def test_from_run_reanalyses_a_calibration_and_decoder_needs_message(tmp_path, capsys):
    import json

    from qlab.cli import main

    exp = X.whisper()
    counts = _run(exp.circuits, shots=2000)
    run = tmp_path / "cal.json"
    run.write_text(json.dumps({"experiment": "whisper-cal", "backend": "Tuna-9", "job_ids": ["1"], "counts": counts,
                               "meta": exp.meta}))
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == W.analyze_calibration(counts)[0]
    assert main(["whisper", "--decoder", "1:10,6:20", "-s", "10"]) == 2
    assert "--decoder goes with --message" in capsys.readouterr().err


def _controls_counts(extra=None, shots=6000, drift=None):
    """Step-3 circuits on Aer; extra = {(sender, receiver): degrees} turns injected after the sender's measurement;
    drift = {qubit: degrees} a turn growing linearly over the map, from 0 at the first reference to the full value at
    the last."""
    circuits = []
    rows = [f"whisper-map-{'none' if r in ('start', 'end') else f'q{r}'}" for r in W.MAP_ROWS]
    for qc in W.controls_plan():
        qc = qc.copy()
        second = None
        if qc.name.startswith("whisper-map-"):
            second = [k for k, i in enumerate(qc.data) if i.operation.name == "barrier"][1]
        if extra and qc.name.startswith("whisper-map-q"):
            sender = int(qc.name.split("-")[2][1:])
            for (s, r), deg in extra.items():
                if s == sender:
                    qc.data.insert(second, CircuitInstruction(RZGate(math.radians(deg)), [qc.qubits[r]]))
        if drift and second is not None:
            base = qc.name.rsplit("-", 1)[0] if qc.name.endswith(("-start", "-end")) else qc.name
            row = rows.index(base[:-2]) if not qc.name.endswith("-end") else len(rows) - 1
            for r, deg in drift.items():
                qc.data.insert(second, CircuitInstruction(RZGate(math.radians(deg * row / (len(rows) - 1))),
                                                          [qc.qubits[r]]))
        circuits.append(qc)
    sim = AerSimulator(seed_simulator=4)
    res = sim.run(transpile(circuits, sim, optimization_level=1), shots=shots).result()
    return [res.get_counts(i) for i in range(len(circuits))]


def test_controls_on_an_ideal_chip_nothing_gets_through_and_the_map_is_flat():
    lines, m = W.analyze_controls(_controls_counts())
    assert all(abs(v["turn_deg"]) < 5 * v["turn_se"] for v in m["map"].values())
    assert m["specific"] == []
    assert all(v["norm"] <= W.PAST_NORM for v in m["past"].values())
    assert all(m["bell"][b]["sigma"] <= 5 for b in "xyz")
    assert all(abs(m["bell"][b]["bit1"]) < 0.05 for b in "xyz")  # half of a Bell pair: no direction at all
    assert m["bell"]["agree_with_q3"] == pytest.approx(1, abs=1e-9) and m["bell"]["helper_zero"] == pytest.approx(1)
    assert sum("NOT seen" in line for line in lines) == 1  # the past rule judges q1; q6 is descriptive
    assert any(line.startswith("  q6:") and "descriptive" in line for line in lines)
    assert m["drifting"] == []


def _past(e_none: float, e_q3: float, n: int = 10 ** 6) -> list[dict[str, int]]:
    """the 8 past circuits with q1's <X> given (none, q3, q3, none) and <Y> = 0; q3 and q6 read 0."""
    def c(e):
        ones = round(n * (1 - e) / 2)
        return {"000": n - ones, "010": ones}
    return [c(e_none), c(e_q3), c(e_q3), c(e_none)] + [c(0.0)] * 4


def test_the_past_rule_needs_both_many_errors_and_a_real_move():
    counts = _controls_counts()
    lines, m = W.analyze_controls(_past(0.95, 0.97) + counts[8:])
    assert m["past"]["q1"]["norm"] > 5 * W.PAST_NORM and m["past"]["q1"]["d"] < W.PAST_MIN
    assert any(line.startswith("  q1:") and "NOT seen" in line for line in lines)
    lines, m = W.analyze_controls(_past(0.95, 0.6) + counts[8:])
    assert m["past"]["q1"]["d"] == pytest.approx(0.35, abs=0.01)
    assert any(line.startswith("  q1:") and "DIFFERENCE" in line for line in lines)


def test_every_target_takes_max_batch():
    import inspect

    from qlab import backends as B
    for cls in (B.IBMTarget, B.BackendTarget):
        assert "max_batch" in inspect.signature(cls.run).parameters, cls.__name__


def test_the_map_finds_a_pair_that_hears_more_than_the_rest():
    _, m = W.analyze_controls(_controls_counts({(3, 1): 25.0}))
    assert m["map"]["q3->q1"]["turn_deg"] == pytest.approx(25, abs=3)
    assert any(s.startswith("q3->q1") for s in m["specific"])
    assert not any(s.startswith("q3->q6") for s in m["specific"])


def test_controls_circuits_keep_their_order_on_the_device_model():
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9, seed=1)
    exp = X.whisper_controls()
    pm = generate_preset_pass_manager(backend=model, seed_transpiler=7, **exp.transpile)
    isa = dict(zip([qc.name for qc in exp.circuits], pm.run(exp.circuits), strict=True))
    past = isa["whisper-past-q3-x-1"]
    order = [(i.operation.name, past.find_bit(i.qubits[0]).index) for i in past.data if i.operation.name == "measure"]
    assert order[-1] == ("measure", W.NEAR) and {q for _, q in order[:-1]} == set(W.RECEIVERS)
    bell = isa["whisper-bell-1-z"]
    assert sum(i.operation.name == "cz" for i in bell.data) == 3
    assert len(exp.circuits) == 36 and exp.max_batch == 4
    names = [qc.name for qc in exp.circuits]
    assert len(set(names)) == len(names)
    assert names[:4] == ["whisper-past-none-x-1", "whisper-past-q3-x-1", "whisper-past-q3-x-2", "whisper-past-none-x-2"]
    assert names[8:10] == ["whisper-map-none-x-start", "whisper-map-none-y-start"]
    assert names[-8:-6] == ["whisper-map-none-x-end", "whisper-map-none-y-end"]
    pairs = [(names[k], names[k + 1]) for k in range(8, len(names), 2)]
    assert all(k // 4 == (k + 1) // 4 for k in range(8, len(names), 2)), pairs  # each compared pair in one batch
    m = isa["whisper-map-q3-y"]
    ops = [i.operation.name for i in m.data]
    last_bar = max(k for k, o in enumerate(ops) if o == "barrier")
    assert all(o == "measure" for o in ops[last_bar + 1:]) and ops.count("measure") == 9


def test_circular_median_keeps_a_cluster_across_180():
    med, spread = W._circ_median([165, 170, 175, 178, -179, -176, -172, -170])
    assert abs(W._wrap(med - 177)) < 4 and spread < 30


def test_the_map_removes_a_slow_drift_and_does_not_judge_a_qubit_that_drifts_too_much():
    _, m = W.analyze_controls(_controls_counts(drift={1: 6.0}))
    assert m["qubits"]["q1"]["drift_deg"] == pytest.approx(6, abs=2)
    assert all(abs(m["map"][f"q{s}->q1"]["turn_deg"]) < 3 for s in W.ALL if s != 1)
    assert m["specific"] == [] and m["drifting"] == []
    _, m = W.analyze_controls(_controls_counts({(3, 1): 25.0}, drift={1: 20.0}))
    assert m["drifting"] == ["q1"] and not any(s.startswith("q3->q1") for s in m["specific"])


T = 1796954400  # 2026-12-11 02:00:00 UTC


def _loud_decoder():
    _, metrics = W.analyze_calibration(_run(W.calibration_plan()))
    return {r: metrics["decoder_loud"][f"q{r}"]["angle_deg"] for r in W.RECEIVERS}


def test_time_bits_and_the_fixed_order():
    assert W.bits_time(W.time_bits(T)) == T and W.utc(T) == "2026-12-11 02:00:00 UTC"
    assert sorted(W.BEACON_ORDER) == list(range(W.BEACON_BITS))
    import random

    o = list(range(W.BEACON_BITS))
    random.Random(20261211).shuffle(o)
    assert tuple(o) == W.BEACON_ORDER
    send = W.beacon_plan("send", T, {1: 0.0, 6: 0.0})
    bits = W.time_bits(T)
    for k, qc in enumerate(send):
        measured = [qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"][:-2]
        assert measured == ([W.LOUD] if bits[W.BEACON_ORDER[k]] else [])
    for kind in ("before", "after"):
        assert all(sum(i.operation.name == "measure" for i in qc.data) == 2 for qc in W.beacon_plan(kind, T, {1: 0, 6: 0}))


def test_the_beacon_gets_through_now_and_listening_before_hears_nothing():
    dec = _loud_decoder()
    sent = W.analyze_beacon(_run(W.beacon_plan("send", T, dec), shots=2000), T, "send")
    q1 = sent[1]["receivers"]["q1"]
    assert q1["sigma"] > 5 and q1["decoded_time"] == T and q1["agree"] == 32
    assert "the beacon got through now" in sent[0][1]
    lines, m = W.analyze_beacon(_run(W.beacon_plan("before", T, dec), shots=2000), T, "before")
    assert all(abs(v["sigma"]) <= 5 for v in m["receivers"].values())
    assert sum("message from the future NOT seen" in line for line in lines) == 2


def test_a_slow_drift_while_listening_is_not_a_message_from_the_future():
    """HELLO's lesson: a drift of q6 lined up with the bits looked like 14 shot-noise errors."""
    dec = _loud_decoder()
    circuits = []
    for k, qc in enumerate(W.beacon_plan("before", T, dec)):
        qc = qc.copy()
        second = [j for j, i in enumerate(qc.data) if i.operation.name == "barrier"][1]
        qc.data.insert(second, CircuitInstruction(RZGate(math.radians(15.0 * k / 31)), [qc.qubits[6]]))
        circuits.append(qc)
    sim = AerSimulator(seed_simulator=11)
    res = sim.run(transpile(circuits, sim, optimization_level=1), shots=8192).result()
    _, m = W.analyze_beacon([res.get_counts(i) for i in range(len(circuits))], T, "before")
    assert abs(m["receivers"]["q6"]["trend"]) > 0.05
    assert abs(m["receivers"]["q6"]["sigma"]) <= 5


def test_beacon_guards_and_cli(tmp_path, capsys):
    import json

    from qlab.cli import main

    dec = W.BEACON_DECODER
    assert T == W.BEACON_T
    with pytest.raises(ValueError, match="too late"):
        X.whisper_beacon("before", T, dec, now=T - 29 * 60)
    assert len(X.whisper_beacon("before", T, dec, now=T - 31 * 60).circuits) == 32
    with pytest.raises(ValueError, match="not before"):
        X.whisper_beacon("send", T, dec, now=T - 1)
    with pytest.raises(ValueError, match="new plan"):
        X.whisper_beacon("send", T + 60, dec, now=T + 120)
    with pytest.raises(ValueError, match="new plan"):
        X.whisper_beacon("send", T, {1: 150.0, 6: -120.0}, now=T + 60)
    exp = X.whisper_beacon("after", T, dec, now=T + 60)
    assert exp.meta["beacon"]["bits"] == W.time_bits(T) and len(exp.circuits) == 32
    assert exp.memory and exp.save_shots
    assert main(["whisper", "--beacon", "before", "-s", "10"]) == 2
    assert "--beacon needs --at" in capsys.readouterr().err
    assert main(["whisper", "--at", "2026-12-11T02:00:00Z", "-s", "10"]) == 2
    capsys.readouterr()
    assert main(["whisper", "--beacon", "send", "--at", "2026-12-11T02:00:00Z", "--controls", "-s", "10"]) == 2
    assert "runs of their own" in capsys.readouterr().err
    counts = _run(exp.circuits, shots=500)
    run = tmp_path / "beacon.json"
    run.write_text(json.dumps({"experiment": "whisper-beacon-after", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": exp.meta}))
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == W.analyze_beacon(counts, T, "after")[0]
    bad = dict(exp.meta, beacon=dict(exp.meta["beacon"], order=list(range(32))))
    run.write_text(json.dumps({"experiment": "whisper-beacon-after", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": bad}))
    assert main(["whisper", "--from-run", str(run)]) == 2
    assert "another bit order" in capsys.readouterr().err


def test_from_run_of_controls_refuses_other_circuits(tmp_path, capsys):
    import json

    from qlab.cli import main

    exp = X.whisper_controls()
    counts = _controls_counts()
    run = tmp_path / "controls.json"
    run.write_text(json.dumps({"experiment": "whisper-controls", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": exp.meta}))
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == W.analyze_controls(counts)[0]
    names = exp.meta["circuits"]
    run.write_text(json.dumps({"experiment": "whisper-controls", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": dict(exp.meta, circuits=names[1:] + names[:1])}))
    assert main(["whisper", "--from-run", str(run)]) == 2
    assert "other circuits" in capsys.readouterr().err


def _pair_counts(extra: float = 0.0, drift: float = 0.0, common: float = 0.0, blur: float = 0.0):
    """Both senders turn the receivers as q3 did in the probes (q6 also by `common`); q3 adds `extra` deg to q6, or
    shortens q6's vector by mixing turns of +-`blur` deg (half the shots each)."""
    plan, circuits, halves = W.pair_plan(), [], []
    for j, qc in enumerate(plan):
        sender = int(qc.name.split("-q")[1].split("-")[0])
        for sign in ((1, -1) if blur and sender == W.NEAR else (0,)):
            c = qc.copy()
            second = [k for k, i in enumerate(c.data) if i.operation.name == "barrier"][1]
            for r, deg in TURN.items():
                deg += drift * j / (len(plan) - 1) + (extra if r == 6 and sender == W.NEAR else 0.0)
                deg += (common + sign * blur) if r == 6 else 0.0
                c.data.insert(second, CircuitInstruction(RZGate(math.radians(deg)), [c.qubits[r]]))
            circuits.append(c)
            halves.append(j)
    sim = AerSimulator(seed_simulator=5)
    shots = [4096 if halves.count(j) == 2 else 8192 for j in halves]
    tqc = transpile(circuits, sim, optimization_level=1)
    out: list[dict[str, int]] = [{} for _ in plan]
    for c, j, n in zip(tqc, halves, shots, strict=True):
        for key, v in sim.run(c, shots=n).result().get_counts().items():
            out[j][key] = out[j].get(key, 0) + v
    return out


def _line(lines, head):
    return next(s for s in lines if s.startswith(head))


def test_pair_plan_alternates_q3_and_q5_inside_every_batch():
    plan = W.pair_plan()
    assert len(plan) == 4 * W.PAIR_BATCHES and X.whisper_pair().max_batch == 4
    for b in range(W.PAIR_BATCHES):
        names = [qc.name for qc in plan[4 * b:4 * b + 4]]
        senders = [int(n.split("-q")[1].split("-")[0]) for n in names]
        assert senders == ([3, 5, 5, 3] if b % 4 < 2 else [5, 3, 3, 5])
        assert all(n.endswith("-hello" if b % 2 else "-across") for n in names)
    for kind in W.PAIR_SETS:
        orders = [b % 4 < 2 for b in range(W.PAIR_BATCHES) if W.pair_set(b) == kind]
        assert len(orders) == 20 and sum(orders) == 10  # ABBA and BAAB balanced inside each set
    near, far = plan[0], plan[1]
    assert [i.operation.name for i in near.data] == [i.operation.name for i in far.data]


def test_pair_finds_the_predicted_turn_and_nothing_on_an_ideal_chip():
    lines, m = W.analyze_pair(_pair_counts())
    assert abs(m["across-q6"]["diff"]) < 3 * m["across-q6"]["se"]
    assert "is excluded" in _line(lines, "  across q6:") and "NOT replicated" in _line(lines, "  hello q6:")
    assert "descriptive" in _line(lines, "  across q1:") and "+0.004" in _line(lines, "  hello q1:")
    lines, m = W.analyze_pair(_pair_counts(extra=2.4))
    assert "CONFIRMED" in _line(lines, "  across q6:") and "REPLICATED" in _line(lines, "  hello q6:")
    assert m["across-q6"]["diff"] == pytest.approx(0.0208, abs=0.005)
    lines, _ = W.analyze_pair(_pair_counts(extra=-2.4))
    assert "OPPOSITE" in _line(lines, "  across q6:") and "OPPOSITE to HELLO" in _line(lines, "  hello q6:")


def test_pair_slow_drift_is_not_a_difference():
    lines, m = W.analyze_pair(_pair_counts(drift=-10.0))
    assert "is excluded" in _line(lines, "  across q6:") and abs(m["across-q6"]["sigma"]) < 4


def test_pair_a_length_difference_is_not_a_turn():
    lines, m = W.analyze_pair(_pair_counts(blur=19.1))
    assert "is excluded" in _line(lines, "  across q6:") and "REPLICATED" in _line(lines, "  hello q6:")


def test_pair_says_unclear_when_q6_is_not_across_the_reading():
    lines, m = W.analyze_pair(_pair_counts(blur=19.1, common=-20.0))
    assert m["across-q6"]["vector_off_deg"] < -W.PAIR_ALIGN_DEG
    assert "unclear: q6's vector" in _line(lines, "  across q6:")
    assert "CONFIRMED" not in _line(lines, "  across q6:")


def test_pair_cli_guards_and_from_run(tmp_path, capsys):
    import json

    from qlab.cli import main

    assert main(["whisper", "--pair", "--controls", "-s", "10"]) == 2
    assert "runs of their own" in capsys.readouterr().err
    exp, counts = X.whisper_pair(), _pair_counts()
    run = tmp_path / "pair.json"
    run.write_text(json.dumps({"experiment": "whisper-pair", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": exp.meta}))
    assert main(["whisper", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == W.analyze_pair(counts)[0]
    names = exp.meta["circuits"]
    run.write_text(json.dumps({"experiment": "whisper-pair", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": dict(exp.meta, circuits=names[::-1])}))
    assert main(["whisper", "--from-run", str(run)]) == 2
    angles = dict(exp.meta, read_deg={"across": {"q1": 0.0, "q6": 0.0}, "hello": exp.meta["read_deg"]["hello"]})
    run.write_text(json.dumps({"experiment": "whisper-pair", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": counts, "meta": angles}))
    assert main(["whisper", "--from-run", str(run)]) == 2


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
