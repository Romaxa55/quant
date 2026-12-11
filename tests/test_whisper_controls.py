import math

import pytest
from qiskit import transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from whisper_support import TUNA9

from qlab import experiments as X
from qlab import whisper as W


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
