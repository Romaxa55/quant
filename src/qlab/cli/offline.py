"""Re-analysis of saved runs (--from-run) and the local stim model: nothing is submitted."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from qlab import clock as CL
from qlab import experiments as X
from qlab import fdnc as F
from qlab import ladder as LD
from qlab import listen as L
from qlab import mic2 as M
from qlab import phone as P
from qlab import whisper as W
from qlab.cli.build import DEFAULT_WINDOW, _ints, _window
from qlab.cli.runs import _write_json


def _phone_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved phone run from its counts: no network, nothing submitted."""
    path = Path(args.from_run)
    try:
        data = json.loads(path.read_text())
        names = data.get("meta", {}).get("circuits")
        if data.get("experiment") != "phone" or names != [qc.name for qc in exp.circuits]:
            raise ValueError(f"{path.name} is not a run of these phone circuits")
        if len(data["counts"]) != len(names):
            raise ValueError(f"{path.name} has {len(data['counts'])} counts for {len(names)} circuits")
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if data.get("note"):
        print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
    print(f"== re-analysis of {path.name} ({data.get('backend')}, jobs {','.join(map(str, data.get('job_ids', [])))})")
    if data["meta"].get("layout"):
        print("Layout: " + ", ".join(f"{r}=q{q}" for r, q in data["meta"]["layout"].items()))
    _, lines, _ = P.analyze_counts(data["counts"], data["meta"].get("phases", P.PHASES))
    print("\n".join(lines))
    return 0


def _ladder_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved ladder run from its counts and packed shots: no network."""
    path = Path(args.from_run)
    try:
        data = json.loads(path.read_text())
        meta = data.get("meta", {})
        names = meta.get("circuits")
        if data.get("experiment") != "ladder" or names != [qc.name for qc in exp.circuits]:
            raise ValueError(f"{path.name} is not a run of these ladder circuits")
        if len(data["counts"]) != len(names):
            raise ValueError(f"{path.name} has {len(data['counts'])} counts for {len(names)} circuits")
        if meta.get("rules") != json.loads(json.dumps(exp.meta["rules"])):
            raise ValueError(f"{path.name} was recorded with other rules than the code has now")
        shots = ([F.unpack(s) for s in data["shots"]]
                 if len(data.get("shots") or []) == len(names) and all("bits_b64" in s for s in data["shots"]) else None)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if data.get("note"):
        print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
    print(f"== re-analysis of {path.name} ({data.get('backend')}, jobs {','.join(map(str, data.get('job_ids', [])))})")
    print("Layout: " + ", ".join(f"{r}=q{q}" for r, q in meta["layout"].items()))
    _, lines, _ = LD.analyze_counts(data["counts"], meta.get("phases", P.PHASES), shots)
    print("\n".join(lines))
    return 0


def _clock_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved clock run from its counts: no network."""
    path = Path(args.from_run)
    try:
        data = json.loads(path.read_text())
        meta = data.get("meta", {})
        names = meta.get("circuits")
        if data.get("experiment") != "clock" or names != [qc.name for qc in exp.circuits]:
            raise ValueError(f"{path.name} is not a run of these clock circuits")
        if len(data["counts"]) != len(names):
            raise ValueError(f"{path.name} has {len(data['counts'])} counts for {len(names)} circuits")
        if meta.get("rules") != json.loads(json.dumps(exp.meta["rules"])):
            raise ValueError(f"{path.name} was recorded with other rules than the code has now")
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if data.get("note"):
        print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
    print(f"== re-analysis of {path.name} ({data.get('backend')}, jobs {','.join(map(str, data.get('job_ids', [])))})")
    print("Layout: " + ", ".join(f"{r}=q{q}" for r, q in meta["layout"].items()))
    lines, _ = CL.analyze_counts(names, data["counts"])
    print("\n".join(lines))
    return 0


LISTEN_OFFLINE = {  # experiment -> (meta keys that must match the code, analysis of the packed shots)
    "listen-replay": (("triple", "notes", "pads", "copies"), L.analyze_replay),
    "listen-rng": (("copies", "wait_cycles", "width", "rules"), M.analyze_rng),
    "listen-repeat": (("triple", "copies", "waits", "repeats", "rules"), M.analyze_repeat),
}


def _listen_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved microphone run from its packed shots: no network."""
    path = Path(args.from_run)
    keys, analyze = LISTEN_OFFLINE[exp.name]
    try:
        data = json.loads(path.read_text())
        names = data.get("meta", {}).get("circuits")
        if data.get("experiment") != exp.name or names != [qc.name for qc in exp.circuits]:
            raise ValueError(f"{path.name} is not a run of these microphone circuits")
        if len(data.get("shots", [])) != len(names) or not all("bits_b64" in s for s in data["shots"]):
            raise ValueError(f"{path.name} has no per-shot data for every circuit")
        for key in keys:
            if data["meta"].get(key) != json.loads(json.dumps(exp.meta[key])):
                raise ValueError(f"{path.name} was recorded with other {key} than the code has now; re-analysing it "
                                 "with the current rules would compare it against the wrong reference")
        shots = [F.unpack(s) for s in data["shots"]]
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if data.get("note"):
        print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
    print(f"== re-analysis of {path.name} ({data.get('backend')}, jobs {','.join(map(str, data.get('job_ids', [])))})")
    lines, _ = analyze(shots)
    print("\n".join(lines))
    return 0


def _whisper_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved whisper run (calibration or message) from its counts and shots: no network."""
    path = Path(args.from_run)
    try:
        data = json.loads(path.read_text())
        meta = data.get("meta", {})
        if (data.get("experiment") not in ("whisper", "whisper-cal", "whisper-controls", "whisper-pair", "whisper-pause",
                                           "whisper-pause-k", "whisper-idle",
                                           *(f"whisper-beacon-{k}" for k in W.BEACON_KINDS))
                or "whisper" not in meta):
            raise ValueError(f"{path.name} is not a whisper run")
        if len(data["counts"]) != len(meta.get("circuits", [])):
            raise ValueError(f"{path.name} has {len(data['counts'])} counts for {len(meta.get('circuits', []))} circuits")
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if data.get("note"):
        print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
    print(f"== re-analysis of {path.name} ({data.get('backend')}, jobs {','.join(map(str, data.get('job_ids', [])))})")
    if data["experiment"] == "whisper-cal":
        lines, _ = W.analyze_calibration(data["counts"])
    elif data["experiment"] == "whisper-controls":
        if meta.get("circuits") != [qc.name for qc in W.controls_plan()]:
            print(f"error: {path.name} was built with other circuits or another order than this code", file=sys.stderr)
            return 2
        lines, _ = W.analyze_controls(data["counts"])
    elif data["experiment"] == "whisper-pair":
        read = {kind: {f"q{r}": a for r, a in angles.items()} for kind, angles in W.PAIR_SETS.items()}
        if meta.get("circuits") != [qc.name for qc in W.pair_plan()] or meta.get("read_deg") != read:
            print(f"error: {path.name} was built with other circuits, order or angles than this code", file=sys.stderr)
            return 2
        lines, _ = W.analyze_pair(data["counts"])
        if data.get("is_hardware") and len(data.get("job_ids", [])) != W.PAIR_BATCHES:
            lines.append(f"warning: {len(data.get('job_ids', []))} batches instead of {W.PAIR_BATCHES}: the ABBA groups "
                         "may be split between batches; the verdicts are unclear until the grouping is checked")
    elif data["experiment"] == "whisper-idle":
        if (meta.get("circuits") != [qc.name for qc in W.idle_plan()] or meta.get("idle") != W.idle_meta()
                or any(sum(c.values()) != W.IDLE_SHOTS for c in data["counts"])):
            print(f"error: {path.name} was built with other circuits, order, waits, rules or shots than this code",
                  file=sys.stderr)
            return 2
        lines, _ = W.analyze_idle(data["counts"])
        warning = W.idle_batch_warning(len(data.get("job_ids", []))) if data.get("is_hardware") else None
        if warning:
            lines.append(warning)
    elif data["experiment"] in ("whisper-pause", "whisper-pause-k"):
        k = data["experiment"] == "whisper-pause-k"
        if (meta.get("circuits") != [qc.name for qc in W.pause_plan(k)] or meta.get("pause") != W.pause_meta(k)
                or any(sum(c.values()) != W.PAUSE_SHOTS for c in data["counts"])):
            print(f"error: {path.name} was built with other circuits, order, waits, rules or shots than this code",
                  file=sys.stderr)
            return 2
        lines, _ = W.analyze_pause_k(data["counts"]) if k else W.analyze_pause(data["counts"])
        warning = W.pause_batch_warning(len(data.get("job_ids", [])), k) if data.get("is_hardware") else None
        if warning:
            lines.append(warning)
    elif data["experiment"].startswith("whisper-beacon-"):
        b = meta["beacon"]
        plan = [qc.name for qc in W.beacon_plan(b["kind"], b["time"], W.BEACON_DECODER)]
        if b.get("order") != list(W.BEACON_ORDER) or meta.get("circuits") != plan:
            print(f"error: {path.name} was built with another bit order or other circuits than this code", file=sys.stderr)
            return 2
        lines, _ = W.analyze_beacon(data["counts"], b["time"], b["kind"])
    else:
        shots = None
        if data.get("shots") and all("bits_b64" in s for s in data["shots"]):
            shots = [["".join(str(int(b)) for b in row[::-1]) for row in F.unpack(s)] for s in data["shots"]]
        lines, _ = W.analyze_message(data["counts"], meta["bits"], shots)
    print("\n".join(lines))
    return 0


def _fdnc_from_run(args) -> int:
    """Re-analyse a saved run (open data); with --use-rounds, only those k of the witness are used."""
    path = Path(args.from_run)
    try:
        if args.phase_robust_bell or args.mid_barrier or args.mid_only or args.twirl or args.copies is not None \
                or args.twirl_window_a != "IXYZ" or args.probe is not None or args.probe_rounds or args.factorial \
                or args.reading or args.reading_qubits or args.m_state or args.clean_record \
                or getattr(args, "clean_drop", False):
            raise ValueError("--phase-robust-bell, --mid-barrier, --mid-only, --twirl, --copies, --twirl-window-a, "
                             "--probe, --probe-rounds, --factorial, --reading, --reading-qubits, --m-state, "
                             "--clean-record and --clean-drop choose the circuits of a new run; a saved run is "
                             "analysed with the circuits it has")
        settings, bits, triple, data = F.load_run(path)
        window = _window(args, data["meta"].get("window", DEFAULT_WINDOW))
        note = None
        if args.use_rounds:
            rounds = sorted(set(_ints(args.use_rounds)))
            have = sorted({s.rounds for s in settings if s.variant in (*F.WITNESSES, *F.FACTORIAL) or s.readout})
            if not set(rounds) <= set(have):
                raise ValueError(f"--use-rounds {rounds}: this run has k in {have}")
            settings, bits = F.select_rounds(settings, bits, rounds)
            note = f"witness restricted to k in {rounds}"
        preps = None
        if args.preps:
            preps = F.parse_preps(args.preps)
            have = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
            if not set(preps) <= set(have):
                raise ValueError(f"--preps {args.preps}: this run has {', '.join(F._prep_key(*p) for p in have)}")
            if set(preps) != set(have):
                chosen = "preparations restricted to " + ", ".join(F._prep_key(*p) for p in preps)
                note = f"{note}; {chosen}" if note else chosen
        if data.get("note"):
            print(f"warning: the run file carries a note: {data['note']}", file=sys.stderr)
            if args.write_metrics:
                raise ValueError("not writing metrics into a run file that carries a note; remove the note first "
                                 "if the run is valid for this analysis")
        res = F.analyze(settings, bits, triple, window, preps=preps)
    except (OSError, KeyError, ValueError) as exc:
        print(f"error: {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"\n== re-analysis of {path.name} ({data.get('backend', '?')}, jobs {','.join(data.get('job_ids', []))})"
          + (f"; {note}" if note else "") + " ==")
    for line in res.lines:
        print(line)
    if args.shape:
        for v in ("mediated", "mediated-barrier", "mid-only"):
            if any(s.variant == v for s in settings):
                try:
                    lines = F.growth_shape(settings, bits, v, window, preps=preps).lines
                except ValueError as exc:
                    lines = [f"Growth with k ({v}): not computed: {exc}"]
                print()
                for line in lines:
                    print(line)
    if args.write_metrics:
        data["metrics"] = res.metrics
        data["analysis"] = {"use_rounds": rounds if args.use_rounds else None, "window": window, "note": note}
        if preps is not None:
            data["analysis"]["preps"] = [F._prep_key(*p) for p in preps]
        _write_json(path, data)
        print(f"metrics written to {path}")
    return 0


def _fdnc_stim(args, exp: X.Experiment, shots: int) -> int:
    """Same circuits on a local stim model: independent faults plus an optional joint (Kalai) term."""
    noise = F.Noise(p2=args.p2, p1=args.p1, readout=args.readout, prep=args.prep, idle=args.idle,
                    joint=args.joint)
    settings = [F.setting_from_name(name) for name in exp.meta["settings"]]  # exactly the circuits of a real run
    triple = exp.meta["triple"]
    bits = F.simulate(settings, triple, noise, shots, seed=args.seed or 0)
    res = F.analyze(settings, bits, triple, _window(args))
    print(f"\n== stim model: {noise} ==  [{len(settings)} circuits x {shots} shots, simulator]")
    for line in res.lines:
        print(line)
    return 0
