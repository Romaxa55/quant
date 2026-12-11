import math

import pytest
from qiskit import transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate
from qiskit_aer import AerSimulator
from whisper_support import _run

from qlab import experiments as X
from qlab import whisper as W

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
