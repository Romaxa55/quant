import json
from pathlib import Path

import numpy as np

from qlab import experiments as X
from qlab import fdnc as F
from qlab import listen as L

SIGNED = {  # the archive's notes with the signs that make the parallelogram: mediated - direct = +10898 in every basis
    ("fdnc-bellp-direct-ZZ", 0): 52103, ("fdnc-bellp-direct-ZZ", 1): 52103,
    ("fdnc-bellp-direct-XX", 0): 33914, ("fdnc-bellp-direct-XX", 1): 33914,
    ("fdnc-bellp-direct-YY", 0): -12808, ("fdnc-bellp-direct-YY", 1): -12808,
    ("fdnc-bellp-mediated-ZZ", 1): 63001, ("fdnc-bellp-mediated-ZZ", 2): 63001,
    ("fdnc-bellp-mediated-XY", 0): 42180, ("fdnc-bellp-mediated-XY", 1): -1910,
    ("fdnc-bellp-mediated-XX", 0): 33334, ("fdnc-bellp-mediated-XX", 1): 44812,
}


def _replay_shots(notes=True, pads=(5000, 10000, 15000), offset=0, override=None, amp=0.03, seed=2):
    """Bernoulli(1/2) streams; the archive's notes (true, signed) moved by `offset` bins if `notes`; the padded ZZ at
    the moved direct-ZZ note plus pads[i] on both bits; `override` {(program, bit): signed bin}."""
    rng = np.random.default_rng(seed)
    n = L.REPLAY_SHOTS
    t = np.arange(n)
    true = {key: b + offset for key, b in SIGNED.items()} | (override or {})
    out = []
    for qc in L.replay_plan():
        name = qc.name.split("-", 3)[3]
        want = {bit: b for (prog, bit), b in true.items() if prog == name}
        if "-pad" in name:
            shift = dict(zip(L.PADS, pads, strict=True))[int(name.rsplit("pad", 1)[1])]
            b = true[("fdnc-bellp-direct-ZZ", 0)] + shift
            want = {0: b, 1: b}
        cols = []
        for j in range(qc.num_clbits):
            p = np.full(n, 0.5)
            if notes and j in want:
                p = p + amp * np.cos(2 * np.pi * (want[j] % n) * t / n + rng.uniform(0, 2 * np.pi))
            cols.append(rng.random(n) < p)
        out.append(np.stack(cols, axis=1))
    return out


def test_the_archive_notes_make_the_parallelogram():
    n = L.REPLAY_SHOTS
    for (prog, bit), b in SIGNED.items():
        assert L.fold(b, n) == L.NOTES[prog][bit]
    lines = {prog: L.NOTES[prog][bit] for pair in L.PARALLEL_PAIRS
             for prog, bit in zip(pair, L.PARALLEL_BITS, strict=True)}
    assert L.parallelogram(lines, n) == (L.ARCHIVE_D, 0)
    assert L.predicted_pads(52103, n) == {"X = one layer": [15725, 20653, 57031],
                                          "X = half a layer": [33914, 15725, 2464]}


def test_replay_programs_are_the_archive_programs_renamed():
    plan = L.replay_plan()
    assert len(plan) == (len(L.NOTES) + len(L.PADS)) * L.REPLAY_COPIES == 18
    assert sum(len(v) for v in L.NOTES.values()) == 12
    assert [qc.name.split("-", 3)[3] for qc in plan[:len(L.NOTES)]] == list(L.NOTES)
    base = next(qc for qc in plan if qc.name.endswith("-fdnc-bellp-direct-ZZ"))
    for pad in L.PADS:
        qc = next(qc for qc in plan if qc.name.endswith(f"-pad{pad}"))
        assert sum(i.operation.name == "x" for i in qc.data) == pad
        assert [i.operation.name for i in base.data if i.operation.name != "barrier"] == \
               [i.operation.name for i in qc.data if i.operation.name not in ("barrier", "x")]
    exp = X.listen_replay()
    assert exp.shots == 131072 and exp.memory and exp.save_shots and exp.transpile["routing_method"] == "none"


def test_replay_hears_the_notes_the_parallelogram_and_a_linear_shift():
    lines, m = L.analyze_replay(_replay_shots())
    assert m["repeated"] == 12 and len(m["programs_repeated"]) == 6
    assert m["parallelogram"]["holds"] and m["parallelogram"]["D"] == L.ARCHIVE_D
    assert "HOLDS" in lines[-3] and "D as in the archive" in lines[-3] and "implied by the repeated notes" in lines[-3]
    assert "LINEAR" in lines[-2] and "NOT" not in lines[-2] and "REPEATED" in lines[-1]
    assert any("prediction from the base 52103" in s for s in lines)
    json.dumps(m)


def test_without_notes_nothing_can_be_tested():
    lines, m = L.analyze_replay(_replay_shots(notes=False))
    assert m["repeated"] == 0 and "CANNOT" in lines[-3] and "CANNOT" in lines[-2] and "NOT repeated" in lines[-1]
    assert "no line to compare either" in lines[-1] and len(m["parallelogram"]["missing"]) == 6


def test_moved_notes_keep_the_parallelogram():
    lines, m = L.analyze_replay(_replay_shots(offset=777))
    assert m["repeated"] == 0 and "NOT repeated" in lines[-1] and "structure stayed" in lines[-1]
    assert "HOLDS" in lines[-3] and "D as in the archive" in lines[-3] and "implied" not in lines[-3]
    assert "LINEAR" in lines[-2] and "NOT" not in lines[-2]
    assert any("predictions skipped" in s for s in lines) and m["pads"]["predicted"] == {}


def test_a_moved_d_is_reported_and_a_broken_parallelogram_is_caught():
    shift = {key: b + (500 if key[0].startswith("fdnc-bellp-mediated") else 0) for key, b in SIGNED.items()}
    lines, m = L.analyze_replay(_replay_shots(override=shift))
    assert m["parallelogram"]["holds"] and m["parallelogram"]["D"] == L.ARCHIVE_D + 500 and "D moved" in lines[-3]
    lines, m = L.analyze_replay(_replay_shots(override={("fdnc-bellp-mediated-XX", 1): 44812 + 500}))
    assert m["parallelogram"]["holds"] is False and "BROKEN" in lines[-3]
    assert "PARTLY: 5 of 6 programs" in lines[-1] and m["repeated"] == 11


def test_padding_outcomes():
    lines, _ = L.analyze_replay(_replay_shots(pads=(5000, 7000, 15000)))
    assert "NOT LINEAR" in lines[-2]
    lines, _ = L.analyze_replay(_replay_shots(pads=(0, 0, 0)))
    assert "DID NOT MOVE" in lines[-2]
    lines, _ = L.analyze_replay(_replay_shots(pads=tuple(p * L.LAYER_SHIFT for p in L.PADS)))
    assert "LINEAR" in lines[-2] and "NOT" not in lines[-2] and "UNRESOLVED" not in lines[-2]
    assert any("X = one layer" in s and "MATCHES" in s for s in lines)
    assert not any("X = half a layer" in s and "MATCHES" in s for s in lines)


def test_pad_rule_edge_cases():
    n, b = L.REPLAY_SHOTS, 52103
    for shifts in ((0, 0, 3), (3, 3, 3), (4, 4, 4), (1, 2, 4), (3, 0, 0), (-3, 0, 3), (3, -3, 3), (2, 0, -3)):
        assert L.pad_shifts(b, {p: b + d for p, d in zip(L.PADS, shifts, strict=True)}, n)[0] == "unresolved"
    through = {p: L.fold(b + d, n) for p, d in zip(L.PADS, (20000, 40000, 60000), strict=True)}  # past Nyquist
    assert L.pad_shifts(b, through, n) == ("linear", 0)
    minus = {p: L.fold(-b + d, n) for p, d in zip(L.PADS, (7000, 14000, 21000), strict=True)}  # the base read as -b
    assert L.pad_shifts(b, minus, n)[0] == "linear"
    assert L.pad_shifts(b, {2: b + 5000, 4: b + 5000, 6: b + 5000}, n)[0] == "not linear"


def test_parallelogram_is_symmetric_in_the_pairs():
    n = L.REPLAY_SHOTS
    base = {"fdnc-bellp-direct-YY": 12808, "fdnc-bellp-direct-XX": 33914, "fdnc-bellp-direct-ZZ": 52103}
    for ds in ((10895, 10898, 10901), (10898, 10895, 10901), (10901, 10898, 10895)):
        lines = dict(base)
        for (direct, mediated), d in zip(L.PARALLEL_PAIRS, ds, strict=True):
            lines[mediated] = L.fold(-12808 + d, n) if direct.endswith("YY") else base[direct] + d
        assert L.parallelogram(lines, n) == (10898, 6)
    assert L.spread((5, 5, 10), n) == (5, 7) and L.spread((n - 2, 1, 3), n) == (5, 0)


def test_moved_notes_with_one_q4_line_missing():
    shots = _replay_shots(offset=777)
    rng = np.random.default_rng(11)
    for i, qc in enumerate(L.replay_plan()):
        if qc.name.endswith("-fdnc-bellp-mediated-XY"):
            shots[i][:, 1] = rng.random(shots[i].shape[0]) < 0.5
    lines, _ = L.analyze_replay(shots)
    assert "CANNOT" in lines[-3] and "fdnc-bellp-mediated-XY bit 1" in lines[-3]
    assert "parallelogram cannot be tested (no line in fdnc-bellp-mediated-XY bit 1)" in lines[-1]


def test_a_pad_without_a_line_cannot_be_tested():
    shots = _replay_shots()
    plan = L.replay_plan()
    rng = np.random.default_rng(9)
    for i, qc in enumerate(plan):
        if qc.name.endswith("-pad4"):
            shots[i] = rng.random(shots[i].shape) < 0.5
    lines, m = L.analyze_replay(shots)
    assert "CANNOT be tested: no line in pad4" in lines[-2] and m["pads"]["kind"] is None
    assert "HOLDS" in lines[-3] and "REPEATED" in lines[-1]


def test_replay_from_run_and_record_2_is_refused(tmp_path, capsys):
    from qlab.cli import main

    shots, exp = _replay_shots(), X.listen_replay()
    run = tmp_path / "replay.json"
    run.write_text(json.dumps({"experiment": "listen-replay", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": exp.meta, "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--replay", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == L.analyze_replay(shots)[0]
    for argv in (["listen", "--from-run", str(run)], ["listen"]):
        assert main(argv) == 2
        assert "withdrawn" in capsys.readouterr().err
    assert main(["listen", "--replay", "-s", "8192"]) == 2
    assert "131072" in capsys.readouterr().err


def test_from_run_refuses_a_run_recorded_with_other_notes(tmp_path, capsys):
    from qlab.cli import main

    shots, exp = _replay_shots(), X.listen_replay()
    meta = json.loads(json.dumps(exp.meta))
    meta["notes"]["fdnc-bellp-direct-ZZ"]["0"] += 1
    run = tmp_path / "replay.json"
    run.write_text(json.dumps({"experiment": "listen-replay", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": meta, "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--replay", "--from-run", str(run)]) == 2
    assert "other notes" in capsys.readouterr().err


def test_record_1_on_tuna9_gives_the_readme_numbers():
    """The committed run of record 1 (docs/noise/microphone.md, «Запись 1: результат»): a code change must not move these numbers."""
    path = Path(__file__).resolve().parents[1] / "runs" / "20261211-063847-listen-replay-qi_Tuna-9.json"
    data = json.loads(path.read_text())
    _, m = L.analyze_replay([F.unpack(s) for s in data["shots"]])
    assert sum(v["repeated"] for v in m["notes"].values()) == 12
    assert all(v["bin"] == v["archive_bin"] for v in m["notes"].values())
    par = m["parallelogram"]
    assert (par["holds"], par["D"], par["spread"], par["implied_by_notes"]) == (True, 10898, 0, True)
    pads = m["pads"]
    assert (pads["kind"], pads["mismatch"], pads["base"]) == ("linear", 1, 52103)
    assert [pads["lines"][str(p)]["bin"] for p in L.PADS] == [21903, 35164, 38842]
