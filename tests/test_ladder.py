import json
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from qlab import fdnc as F
from qlab import ladder as LD
from qlab import phone as P

Q = dict(zip(P.ROLES, P.DEFAULT_LAYOUT, strict=True))


def _ops(qc, measured=None):
    out = []
    for i in qc.data:
        qs = tuple(qc.find_bit(q).index for q in i.qubits)
        if i.operation.name == "measure" and measured is not None and qs[0] not in measured:
            continue
        out.append((i.operation.name, qs, tuple(float(p) for p in i.operation.params)))
    return out


def _with(qc: QuantumCircuit, extra) -> QuantumCircuit:
    """qc with extra(new) applied just before the readout rotations (before the final barrier in the Z basis)."""
    names = [i.operation.name for i in qc.data]
    at = names.index("rz") if "rz" in names else len(names) - 1 - names[::-1].index("barrier")
    new = qc.copy_empty_like()
    for k, inst in enumerate(qc.data):
        if k == at:
            extra(new)
        new.append(inst)
    return new


def _run(qcs, shots=8192, seed=5, memory=False):
    sim = AerSimulator(seed_simulator=seed)
    res = sim.run(transpile(qcs, sim, optimization_level=1), shots=shots, memory=memory).result()
    counts = [res.get_counts(i) for i in range(len(qcs))]
    return (counts, [res.get_memory(i) for i in range(len(qcs))]) if memory else counts


def test_plan_matches_the_phone_gate_for_gate():
    qcs = LD.plan()
    assert len(qcs) == len(LD.STEPS) * (1 + P.PHASES) + 2 == 98
    assert len({qc.name for qc in qcs}) == len(qcs) and all(qc.num_clbits == 7 for qc in qcs)
    six = {Q[r] for r in P.MEASURED}
    assert _ops(LD.circuit("6e", P.DEFAULT_LAYOUT), six) == _ops(P.circuit(P.CONTROL, P.DEFAULT_LAYOUT))
    for phi in P.phases():
        assert _ops(LD.circuit("phone", P.DEFAULT_LAYOUT, phi), six) == _ops(P.circuit("coherent", P.DEFAULT_LAYOUT, phi))
    for name in ("2", "3", "4", "5", "6", "3w", "phone-n"):  # E never touched: no gate on it but its measurement
        assert not [op for op in _ops(LD.circuit(name, P.DEFAULT_LAYOUT, 0.3)) if Q["E"] in op[1]
                    and op[0] not in ("measure", "barrier", "delay")]
    cz = {name: sum(op[0] == "cx" for op in _ops(LD.circuit(name, P.DEFAULT_LAYOUT))) for name in LD.STEPS}
    assert cz == {"2": 1, "3": 2, "3e": 3, "3w": 2, "3ew": 3, "4": 3, "5": 4, "6": 5, "6e": 6, "phone-n": 9, "phone": 10,
                  "phone-l": 10}
    late = _ops(LD.circuit("phone-l", P.DEFAULT_LAYOUT))
    on_e = [op for op in late if Q["E"] in op[1] and op[0] not in ("barrier", "measure")]
    assert [op[0] for op in on_e[:2]] == ["h", "cx"]  # E's first gate is the H just before CX(Q,E)
    delays = [i for i in LD.circuit("3ew", P.DEFAULT_LAYOUT).data if i.operation.name == "delay"]
    assert len(delays) == len(P.ROLES) and {i.operation.duration for i in delays} == {LD.WAIT}


def test_ideal_ladder_keeps_coherence_everywhere():
    res, lines, metrics = LD.analyze_counts(_run(LD.plan()))
    for name, r in res.items():
        assert abs(r.all.c) == pytest.approx(0.5, abs=0.01) and r.pop == 1, name
    for name in ("3e", "6e", "phone", "phone-l"):
        assert abs(res[name].dtheta[0]) < 5 * res[name].dtheta[1]
        assert 0.47 < res[name].e_one < 0.53
    v = metrics["verdicts"]
    assert v["chain"] == "Chain: coherence shown at every step 2..6 with E untouched"
    assert all(s.startswith("E DOES NOT HIDE IT") for s in v["e"].values())
    assert all(s.startswith("NO LOSS SHOWN") for s in v["time"].values())
    assert v["reading"].startswith("Reading: the coherent phone shows coherence this time")


def _zz(angle):
    def extra(qc):
        qc.rzz(angle, Q["Q"], Q["E"])
    return extra


def test_zz_with_e_hides_the_coherence_and_reading_e_brings_it_back():
    qcs = [_with(qc, _zz(math.pi / 2)) if not qc.name.startswith("ladder-readout") and LD.STEPS[_step_of(qc)].env
           else qc for qc in LD.plan()]
    res, lines, metrics = LD.analyze_counts(_run(qcs))
    ph = res["phone"]
    assert not ph.all.shown and ph.e0.shown and ph.e1.shown
    assert ph.split[0] == pytest.approx(0.5, abs=0.02) and abs(abs(ph.dtheta[0]) - 180) < 3
    assert res["phone-n"].all.shown and res["6"].all.shown
    assert all(metrics["verdicts"]["e"][s].startswith("E HIDES THE COHERENCE") for s in ("3e", "6e", "phone"))
    assert metrics["verdicts"]["reading"].startswith("Reading: the phone's coherence is not destroyed but hidden in E")
    assert "with E untouched the phone keeps it" in metrics["verdicts"]["reading"]
    assert metrics["verdicts"]["e"]["phone-l"].startswith("E HIDES THE COHERENCE")
    assert metrics["verdicts"]["mechanism"].startswith("Mechanism: A COUPLING OF E AFTER CX(Q,E)")


def _after_first_barrier(qc: QuantumCircuit, extra) -> QuantumCircuit:
    names = [i.operation.name for i in qc.data]
    at = names.index("barrier") + 1
    new = qc.copy_empty_like()
    for k, inst in enumerate(qc.data):
        if k == at:
            extra(new)
        new.append(inst)
    return new


def test_e_turning_before_cx_hides_the_coherence_and_putting_e_in_late_keeps_it():
    beta = math.radians(80)
    qcs = [_after_first_barrier(qc, lambda c: c.rz(beta, Q["E"])) if not qc.name.startswith("ladder-readout") else qc
           for qc in LD.plan()]
    res, _, metrics = LD.analyze_counts(_run(qcs))
    v = metrics["verdicts"]
    assert all(v["e"][s].startswith("E HIDES THE COHERENCE") for s in ("3e", "6e", "phone"))
    assert v["e"]["phone-l"].startswith("E DOES NOT HIDE IT") and res["phone-l"].all.shown
    assert v["mechanism"].startswith("Mechanism: E'S OWN PHASE BEFORE CX(Q,E)")
    # |cos 80 deg| = 0.17 of 0.5 is still shown over all shots; the reading keeps E's verdict
    assert v["reading"] == ("Reading: the coherent phone shows coherence this time (on 2026-12-10 it did not); "
                            "E: E HIDES THE COHERENCE")
    for s in ("3e", "3ew", "6e"):
        assert abs(res[s].dtheta[0]) == pytest.approx(160, abs=4)
    assert res["phone"].dtheta[0] == pytest.approx(-res["6e"].dtheta[0], abs=6)  # the branches swap after Wigner
    assert abs((res["3ew"].dtheta[0] - res["3e"].dtheta[0] + 180) % 360 - 180) < 5 * math.hypot(
        res["3e"].dtheta[1], res["3ew"].dtheta[1])  # the idle after CX(Q,E) does not move it


def _step_of(qc):
    return qc.name[len("ladder-"):].rsplit("-", 1)[0]


def test_weak_zz_does_not_hide_it():
    qcs = [_with(qc, _zz(0.3)) if not qc.name.startswith("ladder-readout") and LD.STEPS[_step_of(qc)].env else qc
           for qc in LD.plan()]
    _, _, metrics = LD.analyze_counts(_run(qcs))
    assert all(metrics["verdicts"]["e"][s].startswith("E DOES NOT HIDE IT") for s in ("3e", "6e", "phone", "phone-l"))


def test_a_qubit_that_loses_its_phase_breaks_the_chain_where_it_joins():
    plain = LD.plan()
    flipped = [_with(qc, lambda c: c.z(Q["A"])) if not qc.name.startswith("ladder-readout") else qc for qc in plain]
    a, b = _run(plain, 4096, 1), _run(flipped, 4096, 2)
    counts = [{k: x.get(k, 0) + y.get(k, 0) for k in set(x) | set(y)} for x, y in zip(a, b, strict=True)]
    res, _, metrics = LD.analyze_counts(counts)
    assert res["3"].all.shown and not res["4"].all.shown
    assert metrics["verdicts"]["chain"].startswith("Chain: coherence holds through 3 and is lost at 4")
    assert metrics["verdicts"]["e"]["phone"].startswith("NO COHERENCE GIVEN E")
    assert metrics["verdicts"]["reading"].startswith("Reading: the coherence is lost before Wigner")


def _formula(step, c, theta, n=100_000):
    """Parity counts with 2|c| cos(n phi + theta) on the step's roles (E = 0)."""
    s = LD.STEPS[step]
    one = "0" * 6 + "1"  # role Q = 1 flips the parity
    out = []
    for phi in P.phases():
        p = 2 * c * math.cos(len(s.roles) * phi + theta)
        out.append({"0000000": round(n * (1 + p) / 2), one: round(n * (1 - p) / 2)})
    return out


def test_time_rule():
    z = {"0000000": 50_000, "0000111": 50_000}
    base = LD.step_result(LD.STEPS["3"], z, _formula("3", 0.4, 0.5))
    assert abs(base.all.c) == pytest.approx(0.4, abs=0.003)
    assert LD.time_verdict(base, LD.step_result(LD.STEPS["3w"], z, _formula("3w", 0.2, -1.0))).startswith("TIME HURTS")
    assert LD.time_verdict(base, LD.step_result(LD.STEPS["3w"], z, _formula("3w", 0.4, 2.0))).startswith("NO LOSS SHOWN")
    assert LD.time_verdict(base, LD.step_result(LD.STEPS["3w"], z, _formula("3w", 0.0, 0.0))).startswith("TIME KILLS")
    weak = LD.step_result(LD.STEPS["3"], z, _formula("3", 0.012, 0.5, 20_000))  # about 6 errors
    assert weak.all.shown
    assert LD.time_verdict(weak, LD.step_result(LD.STEPS["3w"], z, _formula("3w", 0.006, 0.5, 20_000))).startswith(
        "CANNOT: not shown after the idle, but too weak")


def test_a_half_with_no_shots_and_the_partly_reading():
    z = {"0000000": 50_000, "0000111": 50_000}
    r = LD.step_result(LD.STEPS["3e"], z, _formula("3e", 0.4, 0.3))  # E always reads 0: the E = 1 half is empty
    assert r.e1.shots == 0 and math.isnan(r.split[0])
    assert LD.e_verdict(r).startswith("HALVES TOO WEAK TO READ")

    class R:
        def __init__(self, shown):
            self.all = type("C", (), {"shown": shown})()

    res = {"2": R(True), "6": R(True), "phone": R(False), "phone-n": R(True)}
    text = LD.reading(res, {"phone": "PARTLY: all shots keep 0.62 ..."})
    assert "PARTLY" in text and "does not bring it back" not in text
    assert LD.reading(res | {"2": R(False)}, {"phone": "PARTLY"}).startswith("Reading: none")


def test_mechanism_names_one_cause_only_when_phone_l_is_clear():
    def m(phone, late):
        return LD.mechanism({"phone": phone, "phone-l": late})

    assert m("E HIDES THE COHERENCE: ...", "E DOES NOT HIDE IT: ...").startswith("Mechanism: E'S OWN PHASE")
    assert m("E HIDES THE COHERENCE: ...", "E HIDES THE COHERENCE: ...").startswith("Mechanism: A COUPLING")
    assert m("PARTLY: ...", "PARTLY: ...").startswith("Mechanism: MIXED OR UNDECIDED")
    assert m("E HIDES THE COHERENCE: ...", "NO COHERENCE GIVEN E: ...").startswith("Mechanism: UNRESOLVED")
    assert m("E DOES NOT HIDE IT: ...", "E HIDES THE COHERENCE: ...").startswith("Mechanism: CANNOT")


def test_e_readout_check_for_the_second_run():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "ladder_e_ok.py"
    spec = importlib.util.spec_from_file_location("ladder_e_ok", path)
    ok = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ok)
    names = [qc.name for qc in LD.plan()]

    def run(stuck=(), readout0=None, drift=None):
        out = []
        for n in names:
            step = ok.step_of(n)
            if n in stuck:
                c = {"1000000": 1000}
            elif n == "ladder-readout-0":
                c = readout0 or {"0000000": 980, "1000000": 20}
            elif n == "ladder-readout-1":
                c = {"1111111": 970, "0111111": 30}
            elif LD.STEPS[step].env:
                c = {"1000000": 500, "0000000": 500}
            else:
                c = {"1000000": 10, "0000000": 990} if n != drift else {"1000000": 200, "0000000": 800}
            out.append(c)
        return out

    good, lines = ok.check(names, run(), P.PHASES)
    assert good and lines[-1] == "E's readout is good enough for rule 6"
    good, lines = ok.check(names, run(stuck={"ladder-phone-l-p26"}), P.PHASES)
    assert not good and lines[1].startswith("FAIL 2.") and "ladder-phone-l-p26: 1.000" in lines[2]
    good, lines = ok.check(names, run(readout0={"1000000": 1000}), P.PHASES)
    assert not good and lines[0].startswith("FAIL 1.")
    good, lines = ok.check(names, run(drift="ladder-5-p77"), P.PHASES)
    assert not good and any(x.startswith("FAIL 3.") for x in lines)
    good, lines = ok.check(names[:-1], run()[:-1], P.PHASES)
    assert not good and lines[0].startswith("FAIL: the run does not have the ladder's plan")


def test_parity_autocorrelation_sees_a_wandering_phase_only():
    rng = np.random.default_rng(3)
    n = 20_000
    step = LD.STEPS["2"]
    iid = [np.column_stack([rng.random(n) < 0.5, np.zeros((n, 6), bool)]) for _ in range(7)]
    a, se = LD.parity_acf(step, iid)
    assert abs(a) < 4 * se
    theta = np.repeat(rng.uniform(-math.pi, math.pi, n // 50), 50)  # the phase holds for 50 shots
    wander = []
    for phi in P.phases():
        p1 = (1 - 0.8 * np.cos(2 * phi + theta)) / 2  # P(parity = -1)
        wander.append(np.column_stack([rng.random(n) < p1, np.zeros((n, 6), bool)]))
    assert LD.parity_acf(step, wander)[0] > 0.2


def test_cli_re_analyses_a_saved_run(tmp_path, capsys):
    from qlab.cli import main
    from qlab.experiments import ladder

    exp = ladder()
    counts, memory = _run(exp.circuits, 2048, 9, memory=True)
    shots = [F.bits_from_strings(m, 7) for m in memory]
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"experiment": "ladder", "backend": "aer", "job_ids": [], "counts": counts,
                               "meta": json.loads(json.dumps(exp.meta)), "shots": [F.pack(s) for s in shots]}))
    assert main(["ladder", "--from-run", str(run)]) == 0
    out = capsys.readouterr().out
    assert "Chain: coherence shown at every step 2..6" in out and "Per-shot parity" in out
    data = json.loads(run.read_text())
    data["meta"]["rules"]["hide"] = 0.6
    run.write_text(json.dumps(data))
    assert main(["ladder", "--from-run", str(run)]) == 2
    assert "other rules" in capsys.readouterr().err
