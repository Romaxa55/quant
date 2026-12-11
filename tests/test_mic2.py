import json
from pathlib import Path

import numpy as np

from qlab import decompile as D
from qlab import experiments as X
from qlab import fdnc as F
from qlab import mic2 as M

N = 16384  # synthetic streams: the rules do not depend on the length, the run uses M.SHOTS


def _ops(qc):
    return [(i.operation.name, tuple(qc.find_bit(q).index for q in i.qubits),
             tuple(qc.find_bit(c).index for c in i.clbits), tuple(i.operation.params)) for i in qc.data]


def _markov(rng, n, stay):
    x = np.empty(n, bool)
    x[0] = rng.random() < 0.5
    u = rng.random(n)
    for t in range(1, n):
        x[t] = x[t - 1] if u[t] < stay else not x[t - 1]
    return x


def test_rng_plan_alternates_the_two_generators_on_all_nine_qubits():
    plan = M.rng_plan()
    assert [qc.name for qc in plan] == [f"listen-{k}-{c}" for c in range(1, 5) for k in M.RNG_KINDS]
    for qc in plan:
        names = [op for op, *_ in _ops(qc)]
        assert qc.num_clbits == qc.num_qubits == 9 and names.count("measure") == 9
        assert [(q, c) for op, q, c, _ in _ops(qc) if op == "measure"] == [((j,), (j,)) for j in range(9)]
        if "wait" in qc.name:
            delays = [(q, p) for op, q, _, p in _ops(qc) if op == "delay"]
            assert names.count("h") == 18 and delays == [((j,), (M.RNG_WAIT,)) for j in range(9)]
            assert names.count("barrier") == 2
        else:
            assert names.count("h") == 9 and "delay" not in names


def test_repeat_plan_runs_the_archive_programs_and_the_waited_note():
    plan = M.repeat_plan()
    assert len(plan) == 14
    by_name = {qc.name: qc for qc in plan}
    for c in (1, 2):
        for r in M.REPEATS:
            assert _ops(by_name[f"listen-repeat-{c}-{r.name}"]) == _ops(F.circuit(r.setting, M.REPEAT_TRIPLE))
    base = by_name["listen-repeat-1-fdnc-bellp-direct-ZZ"]
    assert _ops(base) == _ops(F.circuit(F.Setting("bellp-direct", 1, basis="ZZ"), M.REPEAT_TRIPLE))
    for c, w in ((1, 5), (2, 10), (2, 15)):
        ops = _ops(by_name[f"listen-repeat-{c}-fdnc-bellp-direct-ZZ-wait{w}"])
        i = [k for k, o in enumerate(ops) if o[0] == "delay"]
        assert [ops[k][1:] for k in i] == [((q,), (), (w,)) for q in (4, 2, 5)] and i == list(range(i[0], i[0] + 3))
        assert ops[i[-1] + 1][0] == "barrier"
        assert ops[: i[0]] + ops[i[-1] + 2:] == _ops(base)  # the base with a wait and one more barrier, nothing else
    assert {M._key(qc.name) for qc in plan} == {r.name for r in M.REPEATS} | {
        "fdnc-bellp-direct-ZZ", "fdnc-bellp-direct-ZZ-wait5", "fdnc-bellp-direct-ZZ-wait10",
        "fdnc-bellp-direct-ZZ-wait15"}


def test_decompile_predicts_a_named_quiet_bit_and_von_neumann_pairs_shots():
    rng = np.random.default_rng(3)
    S = np.column_stack([rng.random(N) < 0.5, rng.random(N) < 0.01])
    assert list(D.decompile(S)["bits"]) == [0]
    assert list(D.decompile(S, targets=[0, 1])["bits"]) == [0, 1]
    assert D.decompile(np.zeros((N, 1), bool), targets=[0]) is None
    bits, idx = D.von_neumann(np.array([1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1], bool))
    assert bits.tolist() == [True, False, True] and idx.tolist() == [0, 1, 4]


def _rng_shots(seed=5, plant=True):
    rng = np.random.default_rng(seed)
    out = []
    for qc in M.rng_plan():
        s = rng.random((N, 9)) < 0.5
        if plant and "rng-h" in qc.name:
            s[:, 0] = rng.random(N) < 0.45  # a share off 1/2
            copy = rng.random(N) < 0.6
            s[copy, 3] = s[copy, 2]  # q3 repeats q2 in 60% of the shots
        if plant and "rng-wait" in qc.name:
            s[:, 1] = _markov(rng, N, 0.7)  # q1 stays as it was in 70% of the shots
        out.append(s)
    return out


def test_rng_rules_find_what_was_planted():
    lines, m = M.analyze_rng(_rng_shots())
    h, w = m["rng-h"], m["rng-wait"]
    assert h["z"][0] < -M.BIAS_Z and not h["raw_key"] and "NOT A KEY" in h["raw_verdict"]
    assert h["parts"]["q3 chain"]["verdict"] == "FOUND"
    assert not h["vn"]["pass"] and h["vn"]["worst_pair"][:2] == [2, 3]  # the pair stays related after von Neumann
    assert w["parts"]["q1 memory"]["verdict"] == "FOUND" and "q1 memory" in w["temporal"]
    assert all(v < 0 for v in w["vn"]["memory_where_raw_remembers"]["q1"])  # von Neumann turns the memory around
    assert m["compare"]["verdict"] == "MORE"
    assert any("rng-wait against rng-h" in line and "MORE" in line for line in lines)


def test_fair_coins_give_nothing():
    _, m = M.analyze_rng(_rng_shots(seed=11, plant=False))
    for kind in M.RNG_KINDS:
        assert m[kind]["raw_key"] and m[kind]["vn"]["pass"] and not m[kind]["parts"], m[kind]["raw_verdict"]
    assert m["compare"]["verdict"] == "THE SAME"


def _repeat_shots(seed=7, chain_sign=(-1, +1), memory=True, notes=(6000, 1500), amp=0.1):
    """Coins everywhere; spam-k0-1+ with the archive's sign of the chain and direct-k1-1+ with the other one
    (chain_sign); mid-only-k8-0- with memory on bit 9; bellp-direct-ZZ bit 0 with a tone at notes[0] + k notes[1]."""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    out = []
    for qc in M.repeat_plan():
        key = M._key(qc.name)
        s = rng.random((N, qc.num_clbits)) < 0.5
        for name, sign in zip(("fdnc-spam-k0-1+", "fdnc-direct-k1-1+"), chain_sign, strict=True):
            if key == name:
                s[:, 0] = rng.random(N) < 0.8
                p = np.where(s[:, 0], 0.5 + 0.15 * sign, 0.5 - 0.15 * sign)
                s[:, 1] = rng.random(N) < p
        if key == "fdnc-mid-only-k8-0-" and memory:
            s[:, 9] = _markov(rng, N, 0.65)
        if key.startswith("fdnc-bellp-direct-ZZ") and notes:
            k = 0 if key.endswith("ZZ") else int(key.rsplit("wait", 1)[1]) // M.WAITS[0]
            f = (notes[0] + k * notes[1]) / N
            s[:, 0] = rng.random(N) < 0.5 + amp * np.cos(2 * np.pi * f * t + 0.3)
        out.append(s)
    return out


def test_repeat_rules_and_the_waited_note():
    lines, m = M.analyze_repeat(_repeat_shots())
    v = {name: r["verdict"] for name, r in m["repeats"].items()}
    assert v == {"fdnc-spam-k0-1+": "CONFIRMED", "fdnc-direct-k1-1+": "OPPOSITE", "fdnc-spam-k0-0-": "NOT CONFIRMED",
                 "fdnc-direct-k4-0-": "NOT CONFIRMED", "fdnc-mid-only-k8-0-": "CONFIRMED"}
    notes = m["notes"]
    assert notes["kind"] == "linear" and notes["base"] == 6000 and abs(notes["step"]) == 1500
    assert any(line.startswith("  notes: LINEAR") for line in lines)


def test_a_wait_that_does_not_move_the_note_and_a_missing_line():
    _, m = M.analyze_repeat(_repeat_shots(notes=(6000, 0), memory=False))
    assert m["notes"]["kind"] == "did not move" and m["repeats"]["fdnc-mid-only-k8-0-"]["verdict"] == "NOT CONFIRMED"
    _, m = M.analyze_repeat(_repeat_shots(notes=None))
    assert m["notes"]["kind"] is None and m["notes"]["verdict"].startswith("CANNOT")


def test_a_copy_without_the_part_is_mixed():
    rule = M.REPEATS[0]
    rows = [{"gain": 40.0, "stat": -0.1}, {"gain": 3.0, "stat": -0.01}]
    assert M.rule_verdict(rule, rows) == "MIXED"
    assert M.rule_verdict(rule, [{"gain": None, "stat": None}] * 2) == "NOT CONFIRMED"


def test_listen_cli_picks_one_record_with_its_shots(tmp_path, capsys):
    from qlab.cli import main

    for argv in (["listen", "--rng", "--repeat"], ["listen", "--rng", "--replay"]):
        assert main(argv) == 2
        assert "pick one record" in capsys.readouterr().err
    assert main(["listen", "--rng", "-s", "8192"]) == 2
    assert str(M.SHOTS) in capsys.readouterr().err
    shots, exp = _rng_shots(), X.listen_rng()
    run = tmp_path / "rng.json"
    run.write_text(json.dumps({"experiment": "listen-rng", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": exp.meta, "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--rng", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == M.analyze_rng(shots)[0]
    assert main(["listen", "--repeat", "--from-run", str(run)]) == 2
    assert "not a run of these microphone circuits" in capsys.readouterr().err


def test_von_neumann_cannot_be_tested_on_a_constant_qubit():
    shots = _rng_shots(seed=11, plant=False)
    for s in shots:
        s[:, 4] = False  # q4 never reads 1: von Neumann gives it no output at all
    _, m = M.analyze_rng(shots)
    vn = m["rng-h"]["vn"]
    assert not vn["pass"] and vn["verdict"].startswith("CANNOT") and "q4 copy 1 (0)" in vn["verdict"]


def test_a_counted_part_without_a_sign_is_mixed_and_targets_name_the_rule_bits():
    rule = M.REPEATS[0]
    for stat in (0.0, float("nan"), None):
        assert M.rule_verdict(rule, [{"gain": 40.0, "stat": stat}] * 2) == "MIXED"
    s = np.zeros((N, 3), bool)
    s[: N // 4, 2] = True  # bit 2 varies on the first half; bits 0 and 1 are constant there
    assert M._targets(s, rule) == [0, 1, 2]
    assert M._targets(s, M.REPEATS[4]) == [2, 9]


def test_from_run_refuses_a_run_recorded_with_other_rules(tmp_path, capsys):
    from qlab.cli import main

    shots, exp = _rng_shots(), X.listen_rng()
    meta = json.loads(json.dumps(exp.meta))
    meta["rules"]["rule_bits"] += 1
    run = tmp_path / "rng.json"
    run.write_text(json.dumps({"experiment": "listen-rng", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": meta, "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--rng", "--from-run", str(run)]) == 2
    assert "other rules" in capsys.readouterr().err


def test_record_2_on_tuna9_gives_the_doc_numbers():
    """The committed runs of record 2 (docs/noise/microphone-2.md, «Результат»): a code change must not move these."""
    runs = Path(__file__).resolve().parents[1] / "runs"
    rng = json.loads((runs / "20261211-141955-listen-rng-qi_Tuna-9.json").read_text())
    _, m = M.analyze_rng([F.unpack(s) for s in rng["shots"]])
    h, wt = m["rng-h"], m["rng-wait"]
    assert sum(p < 0.5 and abs(z) >= M.BIAS_Z for p, z in zip(h["share"], h["z"], strict=True)) == 7
    assert [sum(abs(z) >= M.BIAS_Z for z in g["z"]) for g in (h, wt)] == [9, 8]
    assert round(h["share"][4], 4) == 0.4877
    assert {k: v["verdict"] for k, v in h["parts"].items()} == {"q3 tones": "FOUND", "q8 tones": "FOUND",
                                                                "q1 tones": "SOMETIMES"}
    assert not h["raw_key"] and not wt["raw_key"]
    for g in (h, wt):
        assert g["vn"]["verdict"].startswith("STRUCTURE LEFT") and g["vn"]["worst_pair"][:2] == [2, 4]
        assert not g["vn"]["parts"]
    assert m["compare"]["verdict"] == "MORE" and (m["compare"]["rng-wait"], m["compare"]["rng-h"]) == (18, 3)
    assert all(wt["parts"][f"q{j} memory"]["verdict"] == "FOUND" for j in (2, 4, 5, 8))
    rep = json.loads((runs / "20261211-143529-listen-repeat-qi_Tuna-9.json").read_text())
    _, m = M.analyze_repeat([F.unpack(s) for s in rep["shots"]])
    assert {r["verdict"] for r in m["repeats"].values()} == {"CONFIRMED"}
    notes = m["notes"]
    assert (notes["kind"], notes["base"], notes["mismatch"], notes["step"]) == ("linear", 52103, 1, 11594)
    assert [notes[f"{M.NOTE_BASE}-wait{w}"]["bin"] for w in M.WAITS] == [63697, 55782, 44188]
