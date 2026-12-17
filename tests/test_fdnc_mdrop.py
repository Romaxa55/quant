"""Run 12 (docs/kalai/run-12.md): run 11's circuits named rd-*, the verdict as in run 11, but a circuit of rd-z0 or
rd-z1 with few clean shots is dropped with its copy in the other preparation instead of blocking its family."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from fdnc_support import A0, TRIPLE, TUNA_LIKE

from qlab import fdnc as F
from qlab.fdnc import mclean

ROUNDS = (2, 4)
COPIES = 10  # one copy dropped at a k is 10%, the most the rule allows
PLAN = F.plan_mstate(ROUNDS, COPIES, drop=True)


def test_plan_names_and_the_same_circuits_as_run_11():
    kinds = Counter(s.variant for s in PLAN)
    assert kinds == {"spam": 2 * COPIES, **{v: len(ROUNDS) * 2 * COPIES for v in F.MSTATE_DROP}}
    for s in PLAN:
        assert F.setting_from_name(s.name) == s
    assert F.Setting("rd-z1", 2, 0, 1, instance=3).name == "fdnc-rd-z1-k2-0--t3"
    with pytest.raises(ValueError, match="run 12's families"):
        F.Setting("rd-z2", 2, instance=0)
    with pytest.raises(ValueError, match="not an fdnc circuit name"):
        F.setting_from_name("fdnc-rd-z0-k2-0+")  # always one of its copies
    with pytest.raises(ValueError, match="pick one"):
        F.plan_mstate(ROUNDS, COPIES, clean=True, drop=True)
    for v in F.MSTATE_DROP:  # rd-* is rc-*, op for op, record and echo alike
        for k in ROUNDS:
            for sa, sb in A0:
                new, old = F.Setting(v, k, sa, sb, instance=1), F.Setting("rc-" + v[3:], k, sa, sb, instance=1)
                assert F.build_ops(new, TRIPLE) == F.build_ops(old, TRIPLE)
                assert (new.m_pattern, new.e_pattern, new.n_mid, new.n_clbits, new.m_read) == \
                    (old.m_pattern, old.e_pattern, old.n_mid, old.n_clbits, old.m_read)
                assert new.mstate and new.readout and not new.mid_measured
                assert F.one_sided_faults(new, TRIPLE) == []


def _bits(shots=1500, seed=4):
    return F.simulate(PLAN, TRIPLE, TUNA_LIKE, shots, seed=seed)


def _no_clean(bits, k, instances, sb=1):
    """rd-z1 copies with M's first reading off its state in every shot: no clean shot."""
    for s, b in zip(PLAN, bits, strict=True):
        if s.variant == "rd-z1" and s.rounds == k and s.instance in instances and s.sb == sb:
            b[:, 0] = False


def test_a_circuit_with_few_clean_shots_is_dropped_with_its_pair():
    bits = _bits()
    _no_clean(bits, 4, {0})
    res = F.analyze(PLAN, bits, TRIPLE, window=512)
    d = res.metrics["dropped"]
    assert d["rd-z1"]["copies"] == ["k=4 t0 (0 in 0-)"] and d["rd-z1"]["share"] == {2: 0.0, 4: 0.1}
    assert d["rd-z0"]["copies"] == []
    assert res.metrics["rd-z1"]["instances"][4] == COPIES - 1  # the copy t0 of 0+ left out too: the pairs hold
    assert res.metrics["rd-z1"]["instances"][2] == COPIES
    assert res.metrics["every_shot"]["rd-z1"]["instances"][4] == COPIES  # every shot keeps every circuit
    assert "copies dropped" in "\n".join(res.lines) and not res.metrics["verdict"].startswith("NO VERDICT")


def test_the_floor_is_100_clean_shots():
    from qlab.fdnc.mclean import DROP_MIN, _drops

    sets = [s for s in PLAN if s.variant == "rd-z0"]
    clean = [np.zeros((DROP_MIN, 2)) for _ in sets]
    first = next(i for i, s in enumerate(sets) if s.rounds == 2 and s.instance == 3)
    clean[first] = np.zeros((DROP_MIN - 1, 2))
    dropped, share, desc = _drops(sets, clean, "rd-z0", ROUNDS)
    prep = "0-" if sets[first].sb else "0+"
    assert dropped == {(2, 3)} and share == {2: 0.1, 4: 0.0} and desc == [f"k=2 t3 ({DROP_MIN - 1} in {prep})"]
    both = next(i for i, s in enumerate(sets) if s.rounds == 2 and s.instance == 3 and i != first)
    clean[both] = np.zeros((5, 2))  # few clean shots in both preparations: still one copy
    dropped, share, desc = _drops(sets, clean, "rd-z0", ROUNDS)
    assert dropped == {(2, 3)} and share[2] == 0.1 and len(desc) == 2


def test_more_than_the_share_blocks_the_family():
    bits = _bits()
    _no_clean(bits, 4, {0, 1})
    res = F.analyze(PLAN, bits, TRIPLE, window=512)
    assert res.metrics["dropped"]["rd-z1"]["share"][4] == pytest.approx(0.2)
    assert res.metrics["verdict"].startswith("NO VERDICT"), res.metrics["verdict"]
    assert "rd-z1" not in res.metrics and "not analysed, 2 of 10 copies (20.0%) dropped at k=4" in "\n".join(res.lines)
    assert "value" in res.metrics["every_shot"]["parts"]["state"]  # every shot keeps every circuit


def test_without_drops_run_12_reads_as_run_11(monkeypatch):
    bits = _bits(seed=6)
    r12 = F.analyze(PLAN, bits, TRIPLE, window=512)
    as11 = [replace(s, variant="rc-" + s.variant[3:]) if s.variant.startswith("rd-") else s for s in PLAN]
    monkeypatch.setattr(mclean, "CLEAN_MIN", 0)  # few shots here; run 11's floor is not what is compared
    r11 = F.analyze(as11, bits, TRIPLE, window=512)
    assert all(not d["copies"] for d in r12.metrics["dropped"].values())
    for v in F.MSTATE_DROP:
        assert r12.metrics[v]["lam"] == r11.metrics["rc-" + v[3:]]["lam"]
        assert r12.metrics[v]["lam_se"] == r11.metrics["rc-" + v[3:]]["lam_se"]
    assert r12.metrics["parts"] == r11.metrics["parts"]
    assert r12.metrics["every_shot"]["event_check"] == r11.metrics["every_shot"]["event_check"]
    assert r12.lines[1].startswith("Run 12:") and r11.lines[1].startswith("Run 11:")


def test_analysis_rejects_mixed_runs():
    bits = F.simulate(PLAN, TRIPLE, F.Noise(), 50)
    run11 = F.plan_mstate(ROUNDS, COPIES, clean=True)
    mixed = PLAN + [s for s in run11 if s.variant == "rc-z0"]
    with pytest.raises(ValueError, match="run 12 has no rc-z0"):
        F.analyze(mixed, F.simulate(mixed, TRIPLE, F.Noise(), 50), TRIPLE)
    keep = [(s, b) for s, b in zip(PLAN, bits, strict=True) if s.variant != "rd-w1"]
    with pytest.raises(ValueError, match="missing rd-w1"):
        F.analyze([s for s, _ in keep], [b for _, b in keep], TRIPLE)


def test_experiment():
    from qlab import experiments as X

    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_drop=True)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    assert Counter(s.variant for s in sets) == Counter(s.variant for s in PLAN)
    assert exp.meta["m_state"]["clean_record"] is True
    assert exp.meta["m_state"]["drop"] == {"min_clean": mclean.DROP_MIN, "max_share": mclean.DROP_SHARE}
    assert exp.meta["witness"].startswith("run 12:") and "is dropped with its copy" in exp.meta["witness"]
    run11 = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_record=True)
    assert [n.replace("-rd-", "-rc-") for n in exp.meta["settings"]] != run11.meta["settings"]  # its own shuffle
    with pytest.raises(ValueError, match="--clean-drop goes with --m-state"):
        X.fdnc(TRIPLE, list(ROUNDS), preps=A0, clean_drop=True)
    with pytest.raises(ValueError, match="pick one"):
        X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_record=True, clean_drop=True)


def test_cli_stim_and_from_run(tmp_path, monkeypatch, capsys):
    from qlab import cli
    from qlab import experiments as X
    from qlab.backends import Execution, RunResult

    args = ["fdnc", "--triple", ",".join(map(str, TRIPLE)), "--rounds", "2,4", "--preps", "0+,0-", "--m-state", "10",
            "--clean-drop", "--stim", "-s", "2000"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Run 12:" in out and "copies dropped" in out and "M read in Z in |1>, clean shots (rd-z1)" in out

    monkeypatch.setenv("QLAB_RUNS_DIR", str(tmp_path))
    exp = X.fdnc(TRIPLE, list(ROUNDS), preps=A0, m_state=COPIES, clean_drop=True)
    sets = [F.setting_from_name(n) for n in exp.meta["settings"]]
    strings = []
    for b in F.simulate(sets, TRIPLE, TUNA_LIKE, 2000, seed=2):
        raw = (b[:, ::-1].astype(np.uint8) + ord("0")).tobytes().decode()
        strings.append([raw[i:i + b.shape[1]] for i in range(0, len(raw), b.shape[1])])
    ex = Execution("qi:Tuna-9", "Tuna-9", True, [RunResult(dict(Counter(st)), st) for st in strings], ["1"])
    path = cli._save(exp, ex, None)
    capsys.readouterr()
    assert cli.main(["fdnc", "--from-run", str(path)]) == 0
    assert "Run 12:" in capsys.readouterr().out
    assert cli.main(["fdnc", "--from-run", str(path), "--clean-drop"]) == 2
    assert "--clean-drop" in capsys.readouterr().err


def _send_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "fdnc_run12_send.py"
    spec = importlib.util.spec_from_file_location("fdnc_run12_send", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_send_script_keeps_the_earlier_batch_and_writes_clean_ids(tmp_path):
    from qlab.backends import QIJobRecord

    send = _send_script()
    files = {"a": "A", "b": "B", "c": "C", "d": "D"}

    def rec(batch, name, status="completed", content=None):
        return QIJobRecord(batch, 0, name, status, files[name] if content is None else content)

    names = set(files)
    assert send.duplicates([rec(1, "a"), rec(1, "b"), rec(2, "c"), rec(3, "a"), rec(3, "b")], names, files) == [3]
    assert send.duplicates([rec(2, "a"), rec(1, "a")], names, files) == [2]  # by batch id, not by record order
    assert send.duplicates([rec(1, "a"), rec(2, "a", "failed"), rec(3, "a", content="x")], names, files) == []
    assert send.duplicates([rec(1, "a"), rec(2, "a"), rec(2, "d"), rec(3, "d")], names, files) == [2]
    ids = tmp_path / "ids.txt"
    assert send.read_ids(str(ids)) == []  # no file yet
    send.append_id(str(ids), "1004001")
    send.append_id(str(ids), "1004002")
    assert ids.read_text() == "1004001,1004002\n" and send.read_ids(str(ids)) == [1004001, 1004002]
