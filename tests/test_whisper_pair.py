import math

import pytest
from qiskit import transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate
from qiskit_aer import AerSimulator
from whisper_support import TURN

from qlab import experiments as X
from qlab import whisper as W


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
