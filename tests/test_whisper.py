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
