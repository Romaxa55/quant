import json
import math
import random

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from qlab import clock as C
from qlab import ladder as LD
from qlab import phone as P

Q = dict(zip(P.ROLES, P.DEFAULT_LAYOUT, strict=True))


def _ops(qc, on=None):
    out = []
    for i in qc.data:
        qs = tuple(qc.find_bit(q).index for q in i.qubits)
        if on is not None and not set(qs) & on:
            continue
        out.append((i.operation.name, qs if on is None else tuple(q for q in qs if q in on),
                    tuple(float(p) for p in i.operation.params)))
    return out


def _kind(name: str) -> tuple[str, int | None]:
    """'clock-n16-p26' -> ('clock', 16); 'clock-ramsey-n4-x' -> ('ramsey', 4); 'clock-late-z' -> ('clock', None)."""
    parts = name.split("-")
    if parts[1] in ("ramsey", "alone"):
        return parts[1], int(parts[2][1:])
    if parts[1] == "readout":
        return "readout", None
    return "clock", None if parts[1] == "late" else int(parts[1][1:])


def _model(qc: QuantumCircuit, rate: float, ghz_turn: float, zz: float = 0.0, ramsey_rate: float | None = None
           ) -> QuantumCircuit:
    """E turns by rate deg per cycle while it waits in |+> and by ghz_turn during the GHZ part (both put in as one
    rz on E before the first barrier, where only E has gates); zz: a ZZ coupling of Q and E during the GHZ part.
    ramsey_rate: the ramsey and alone circuits see another rate (a second clock)."""
    kind, n = _kind(qc.name)
    if kind == "readout":
        return qc
    r = ramsey_rate if (ramsey_rate is not None and kind != "clock") else rate
    turn = 0.0 if n is None else r * n + (ghz_turn if kind != "alone" else 0.0)
    new = qc.copy_empty_like()
    seen = 0
    for inst in qc.data:
        if inst.operation.name == "barrier":
            seen += 1
            if seen == 1 and turn:
                new.rz(math.radians(turn), Q["E"])
            if seen == 2 and zz and kind != "alone":
                new.rzz(math.radians(zz), Q["Q"], Q["E"])
        new.append(inst)
    return new


def _run(rate, ghz_turn, zz=0.0, ramsey_rate=None, shots=4000, seed=4):
    plan = C.plan()
    qcs = [_model(qc, rate, ghz_turn, zz, ramsey_rate) for qc in plan]
    sim = AerSimulator(seed_simulator=seed)
    res = sim.run(transpile(qcs, sim, optimization_level=1), shots=shots).result()
    return [qc.name for qc in plan], [res.get_counts(i) for i in range(len(qcs))]


def test_plan_shape_and_order():
    plan = C.plan()
    names = [qc.name for qc in plan]
    assert len(plan) == 12 + 12 * len(C.DELAYS) + 2 == 218 and len(set(names)) == len(names)
    assert all(qc.num_clbits == 7 for qc in plan)
    assert C.DELAYS == tuple(range(0, 65, 4)) and C.LONGEST * 20 == 1280
    starts = [names.index(f"clock-n{n}-z") for n in C.order()]
    assert starts == sorted(starts) and all(s % C.BATCH == 0 for s in starts)  # each group: three whole batches
    for n in C.DELAYS:
        grp = names[names.index(f"clock-n{n}-z"):][:12]
        assert sorted(grp) == sorted(qc.name for qc in C.group(n))
        assert {_kind(x) for x in grp} == {("clock", n), ("ramsey", n), ("alone", n)}
        for b in range(3):  # each batch has clock circuits and one ramsey or alone circuit
            kinds = [_kind(x)[0] for x in grp[4 * b: 4 * b + 4]]
            assert kinds.count("clock") == 3 - (b == 2) and len(kinds) == 4
    order = list(C.DELAYS)
    random.Random(C.SEED).shuffle(order)
    assert C.order() == order != sorted(order)


def test_ghz_part_is_step_3e_and_e_waits_as_written():
    e = {Q["E"]}
    ghz = {Q["Q"], Q["F"], Q["R"]}
    for phi in (None, *P.phases()):
        ladder = [op for op in _ops(LD.circuit("3e", P.DEFAULT_LAYOUT, phi), ghz) if op[0] != "barrier"]
        for n in C.DELAYS:
            mine = [op for op in _ops(C.circuit(n, phi=phi), ghz) if op[0] != "barrier"]
            assert mine == ladder  # Q, F, R: the same gates as step 3e at every delay
    for n in C.DELAYS:
        on_e = [op for op in _ops(C.circuit(n), e) if op[0] not in ("barrier", "measure")]
        want = ([("delay", (Q["E"],), (float(C.LONGEST - n),))] if n < C.LONGEST else []) + [("h", (Q["E"],), ())]
        want += ([("delay", (Q["E"],), (float(n),))] if n else []) + [("cx", (Q["E"],), ())]
        assert on_e == want
        for ghz_part in (True, False):
            r = [op for op in _ops(C.ramsey(n, "x", ghz_part), e) if op[0] not in ("barrier", "measure")]
            assert r == want[:-1] + [("h", (Q["E"],), ())]
        assert sum(op[0] == "cx" for op in _ops(C.ramsey(n, "y", True))) == 2  # no CX(Q,E)
        assert not [op for op in _ops(C.ramsey(n, "y", False)) if op[0] in ("cx", "h") and Q["E"] not in op[1]]
    late = [op for op in _ops(C.circuit(None), e) if op[0] not in ("barrier", "measure")]
    assert late == [("delay", (Q["E"],), (float(C.LONGEST),)), ("h", (Q["E"],), ()), ("cx", (Q["E"],), ())]
    with pytest.raises(ValueError):
        C.circuit(5)


def test_transpiled_for_tuna9_keeps_e_s_waits_around_its_h():
    from fdnc_support import TUNA9_EDGES
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_quantuminspire import cqasm

    from qlab.backends import _transpile
    from qlab.experiments import clock

    exp = clock()
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "rx", "ry", "x", "h"], coupling_map=TUNA9_EDGES,
                             seed=1)  # gates the QI cQASM writer knows
    for n in (0, 16, 64):
        isa = _transpile([C.circuit(n, phi=P.phases()[2]), C.ramsey(n, "y", True)], model, exp.transpile)
        for qc in isa:
            on_e = [op for op in _ops(qc, {Q["E"]}) if op[0] not in ("barrier", "measure")]
            delays = [(k, op[2][0]) for k, op in enumerate(on_e) if op[0] == "delay"]
            assert [d for _, d in delays] == [float(x) for x in (C.LONGEST - n, n) if x]
            first_gate = next(k for k, op in enumerate(on_e) if op[0] != "delay")
            if n < C.LONGEST:
                assert delays[0][0] < first_gate  # E waits in |0> first, then gets its H
            if n:
                assert delays[-1][0] > first_gate and on_e[delays[-1][0] + 1][0] != "delay"
            text = cqasm.dumps(qc)
            for x in (C.LONGEST - n, n):
                if x:
                    assert f"wait({x}) q[{Q['E']}]" in text


def test_e_turning_in_idle_switches_the_coherence_at_e_s_own_rate():
    names, counts = _run(rate=3.36, ghz_turn=88.0, zz=30.0)  # ~467 kHz, beta ~ 90 at n = 0 as in the ladder
    lines, m = C.analyze_counts(names, counts)
    assert m["verdicts"]["switch"].startswith("THE DELAY SWITCHES IT")
    assert m["verdicts"]["clock"].startswith("ONE CLOCK"), m["verdicts"]["clock"]
    assert m["turn"]["alone"]["f_khz"] == pytest.approx(3.36 / (360 * 20e-9) / 1e3, abs=10)
    assert m["turn"]["ramsey"]["intercept"] == pytest.approx(88.0, abs=3)
    assert m["descriptive"]["ghz_turn"] == pytest.approx(88.0, abs=3)
    assert m["descriptive"]["ghz_length_ratio"] == pytest.approx(math.cos(math.radians(30)), abs=0.03)
    assert m["delays"][0]["verdict"].startswith("E HIDES")
    for n in C.DELAYS:
        d = m["delays"][n]
        assert d["ratio"] == pytest.approx(abs(math.cos(math.radians(88 + 3.36 * n))), abs=0.05)
        assert d["halves"] == pytest.approx(0.5, abs=0.03)
    assert m["late"]["verdict"].startswith("E DOES NOT HIDE IT") and not m["flags"]
    assert not any(line.startswith("NO VERDICT") for line in lines)


def test_a_turn_from_the_gates_alone_cannot_be_clocked():
    names, counts = _run(rate=0.0, ghz_turn=90.0)
    _, m = C.analyze_counts(names, counts)
    assert m["verdicts"]["switch"] == "ALWAYS HIDDEN: E hides the coherence at every delay"
    assert m["verdicts"]["clock"].startswith("CANNOT: E turns by")
    assert m["descriptive"]["ghz_turn"] == pytest.approx(90, abs=3)


def test_two_clocks():
    names, counts = _run(rate=3.4, ghz_turn=60.0, ramsey_rate=1.7)
    _, m = C.analyze_counts(names, counts)
    assert m["verdicts"]["clock"].startswith("TWO CLOCKS"), m["verdicts"]["clock"]
    assert m["one_clock"]["halves_rate"] == pytest.approx(3.4, abs=0.1)


def test_a_broken_e_readout_blocks_the_verdict():
    names, counts = _run(rate=3.36, ghz_turn=88.0, shots=1500)
    broken = []
    for c in counts:
        out: dict[str, int] = {}
        for k, v in c.items():
            key = "1" + k.replace(" ", "").zfill(7)[1:]  # E is classical bit 6, the leftmost
            out[key] = out.get(key, 0) + v
        broken.append(out)
    lines, m = C.analyze_counts(names, broken)
    assert any("E's readout" in f for f in m["flags"]) and lines[-1].startswith("NO VERDICT: E's readout")
    with pytest.raises(ValueError, match="not the clock's plan"):
        C.analyze_counts(names[:-1], counts[:-1])


def test_unwrap_and_line():
    assert C.unwrap([170, -170, -150, 179]) == [170, 190, 210, 179 + 0]  # 179 is nearer 210 than 539
    assert C.unwrap([80, -80], 180.0) == [80, 100]
    a, b, b_se, rms = C.line([0, 1, 2, 3], [1, 3, 5, 7], [0.1] * 4)
    assert (a, b, rms) == pytest.approx((1, 2, 0)) and b_se > 0


def test_cli_runs_and_re_analyses_a_saved_run(tmp_path, capsys):
    from qlab.cli import main
    from qlab.experiments import clock

    assert main(["clock", "-s", "256"]) == 0
    assert "Switch: NEVER HIDDEN" in capsys.readouterr().out
    exp = clock()
    names, counts = _run(rate=3.36, ghz_turn=88.0, shots=1500)
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"experiment": "clock", "backend": "aer", "job_ids": [], "counts": counts,
                               "meta": json.loads(json.dumps(exp.meta))}))
    assert main(["clock", "--from-run", str(run)]) == 0
    assert "Switch: THE DELAY SWITCHES IT" in capsys.readouterr().out
    data = json.loads(run.read_text())
    data["meta"]["rules"]["turn_min"] = 30
    run.write_text(json.dumps(data))
    assert main(["clock", "--from-run", str(run)]) == 2
    assert "other rules" in capsys.readouterr().err
    assert exp.max_batch == C.BATCH and exp.meta["circuits"] == names
