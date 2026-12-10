import json

import numpy as np

from qlab import experiments as X
from qlab import fdnc as F
from qlab import listen as L

N = 65536
F0 = 0.1234


def _shots(tone=None, seed=1):
    """tone: {(kind, qubit): amplitude or (amplitude, modulation depth)}: P(1) = p + a (1 + m cos) cos(2 pi F0 n + phi)."""
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    out = []
    for qc in L.plan():
        kind = qc.name.split("-", 1)[1].rsplit("-", 1)[0]
        cols = []
        for q in L.ALL:
            p = np.full(N, 0.5 if q in L.active(kind) else 0.02)
            a = (tone or {}).get((kind, q))
            if a is not None:
                amp, depth = a if isinstance(a, tuple) else (a, 0.0)
                env = 1 + depth * np.cos(2 * np.pi * n / (8 * L.WINDOW))
                p = p + amp * env * np.cos(2 * np.pi * F0 * n + rng.uniform(0, 2 * np.pi))
            cols.append(rng.random(N) < p)
        out.append(np.stack(cols, axis=1))
    return out


def test_plan_interleaves_four_kinds_and_reads_y_only_where_asked():
    plan = L.plan()
    assert [qc.name for qc in plan[:5]] == ["listen-y-all-1", "listen-z-all-1", "listen-y-q4-1", "listen-y-q2-1",
                                            "listen-y-all-2"]
    assert len(plan) == len(L.KINDS) * L.COPIES
    ops = {qc.name: [(i.operation.name, qc.find_bit(i.qubits[0]).index) for i in qc.data
                     if i.operation.name in ("h", "sdg")] for qc in plan}
    assert sorted(q for g, q in ops["listen-y-all-1"] if g == "sdg") == list(L.ALL)
    assert not any(g == "sdg" for g, _ in ops["listen-z-all-1"])
    assert {q for _, q in ops["listen-y-q4-1"]} == {4}
    exp = X.listen()
    assert exp.memory and exp.save_shots and exp.shots == L.SHOTS == 131072


def test_white_noise_has_no_line_and_no_text():
    lines, m = L.analyze(_shots())
    assert m["lines"] == [] and "NOT reproduced" in lines[-1]
    assert m["text"]["global_p"] > 1e-3


def test_a_phase_tone_is_confirmed_and_steady():
    lines, m = L.analyze(_shots({("y-all", 4): 0.03}))
    tones = [r for r in m["lines"] if r["kind"] == "y-all"]
    assert len(tones) == 1 and tones[0]["qubit"] == 4 and abs(tones[0]["freq"] - F0) < 2 / N
    assert any("PHASE TONE" in s for s in lines) and "CONFIRMED" in lines[-1]
    assert tones[0]["envelope_p"] > L.MODULATION_P and any("steady carrier" in s for s in lines)


def test_the_same_tone_in_z_is_the_readout_chain():
    lines, m = L.analyze(_shots({("y-all", 4): 0.03, ("z-all", 4): 0.03}))
    assert not any("PHASE TONE" in s for s in lines) and "READOUT" in lines[-1]


def test_a_tone_in_a_qubit_left_in_zero_is_the_readout_chain_and_mixed_with_a_phase_tone():
    lines, _ = L.analyze(_shots({("y-all", 4): 0.03, ("y-q4", 7): 0.01}))
    assert any("y-q4 q7" in s and "READOUT TONE" in s for s in lines) and "MIXED" in lines[-1]


def test_an_amplitude_modulated_tone_is_flagged():
    lines, m = L.analyze(_shots({("y-all", 4): (0.04, 0.9)}))
    tone = next(r for r in m["lines"] if r["kind"] == "y-all")
    assert tone["envelope_p"] < L.MODULATION_P and any("MODULATED" in s for s in lines)


def test_from_run_round_trip_and_guard(tmp_path, capsys):
    from qlab.cli import main

    shots = _shots({("y-all", 4): 0.03})
    exp = X.listen()
    run = tmp_path / "listen.json"
    run.write_text(json.dumps({"experiment": "listen", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": exp.meta,
                               "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--from-run", str(run)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == L.analyze(shots)[0]
    bad = dict(exp.meta, circuits=exp.meta["circuits"][::-1])
    run.write_text(json.dumps({"experiment": "listen", "backend": "Tuna-9", "job_ids": ["1"],
                               "counts": [{} for _ in shots], "meta": bad, "shots": [F.pack(s) for s in shots]}))
    assert main(["listen", "--from-run", str(run)]) == 2
