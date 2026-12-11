"""qlab command line."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from qlab import experiments as X
from qlab import fdnc as F
from qlab import listen as L
from qlab import phone as P
from qlab import whisper as W
from qlab.backends import (
    Execution,
    RunResult,
    TargetError,
    fake_backends,
    fetch_ibm_job,
    fetch_qi_batches,
    ibm_service,
    make_target,
    qi_circuit_files,
    qi_provider,
)



DEFAULT_WINDOW = 4096


def runs_dir() -> Path:
    """$QLAB_RUNS_DIR, else <repo>/runs for a source checkout, else ./runs."""
    if env := os.environ.get("QLAB_RUNS_DIR"):
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    return root / "runs" if (root / "pyproject.toml").exists() else Path("runs")


def _build(args) -> X.Experiment:
    match args.experiment:
        case "bell":
            return X.bell()
        case "ghz":
            return X.ghz(args.n)
        case "chsh":
            return X.chsh()
        case "grover":
            return X.grover(args.marked, args.iterations)
        case "qrng":
            return X.qrng(args.bytes, args.qubits)
        case "phone":
            return X.phone(tuple(_ints(args.layout, len(P.ROLES))))
        case "listen":
            if not args.replay:
                raise ValueError("record 2 (y/z readouts) is withdrawn: its lines cannot be compared across programs of "
                                 "different length, and z-all is no control of the readout chain (docs/noise/microphone.md, "
                                 "'Квантовый микрофон'); run record 1 with --replay")
            if args.shots and args.shots != L.REPLAY_SHOTS:
                raise ValueError(f"record 1 compares bins of {L.REPLAY_SHOTS} shots: run it with that many, not "
                                 f"{args.shots}")
            return X.listen_replay()
        case "whisper":
            runs = (args.message, args.controls, args.beacon, args.pair, args.pause, args.pause_k, args.idle)
            if sum(map(bool, runs)) > 1:
                raise ValueError("--message, --controls, --pair, --pause, --pause-k, --idle and --beacon are runs of "
                                 "their own: give one of them")
            if args.decoder and not (args.message or args.beacon):
                raise ValueError("--decoder goes with --message or --beacon; without them whisper runs the calibration")
            if bool(args.at) != bool(args.beacon):
                raise ValueError("--beacon needs --at (the time it carries, e.g. 2026-12-11T02:00:00Z) and --at needs "
                                 "--beacon")
            if args.controls:
                return X.whisper_controls()
            if args.pair:
                return X.whisper_pair()
            if args.idle:
                if args.shots and args.shots != W.IDLE_SHOTS:
                    raise ValueError(f"step 6's plan fixes {W.IDLE_SHOTS} shots per circuit, not {args.shots}")
                return X.whisper_idle()
            if args.pause or args.pause_k:
                if args.shots and args.shots != W.PAUSE_SHOTS:
                    raise ValueError(f"step 5's plan fixes {W.PAUSE_SHOTS} shots per circuit, not {args.shots}")
                return X.whisper_pause(k=args.pause_k)
            if args.beacon:
                if not args.decoder:
                    raise ValueError("--beacon needs --decoder (near vs none, from the calibration)")
                return X.whisper_beacon(args.beacon, _utc_seconds(args.at), _decoder(args.decoder))
            return X.whisper(args.message, _decoder(args.decoder) if args.decoder else None)
        case "fdnc":
            if args.copies is not None and not args.twirl:
                raise ValueError("--copies goes with --twirl")
            return X.fdnc(_ints(args.triple, 3), _ints(args.rounds), _window(args), _preps(args),
                          args.phase_robust_bell, args.mid_barrier, args.mid_only, args.twirl or 0,
                          16 if args.copies is None else args.copies)
    raise SystemExit(f"unknown experiment {args.experiment}")


def _window(args, default: int = DEFAULT_WINDOW) -> int:
    return args.window if args.window is not None else default


def _ints(text: str, n: int | None = None) -> list[int]:
    try:
        vals = [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"expected comma-separated integers, got {text!r}") from None
    if n is not None and len(vals) != n:
        raise ValueError(f"expected {n} comma-separated integers, got {text!r}")
    return vals


def _finite(x):
    """NaN and infinities become null: strict JSON, readable by jq and browsers."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_finite(data), indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _save(exp: X.Experiment, ex: Execution, report: X.Report | None, path: Path | None = None) -> Path:
    """Write the run; called once before the analysis (raw data is never lost) and again with metrics."""
    if path is None:
        out_dir = runs_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = out_dir / f"{stamp}-{exp.name}-{re.sub(r'[^A-Za-z0-9_-]+', '_', ex.target)}.json"
    _write_json(path, {
        "time": datetime.now().isoformat(timespec="seconds"),
        "experiment": exp.name,
        "target": ex.target,
        "backend": ex.backend,
        "is_hardware": ex.is_hardware,
        "job_ids": ex.job_ids,
        "quantum_seconds": ex.quantum_seconds,
        "counts": [r.counts for r in ex.results],
        "metrics": report.metrics if report else None,
        **({"meta": exp.meta} if exp.meta else {}),
        **({"shots": [_shots_record(r, qc) for r, qc in zip(ex.results, exp.circuits, strict=True)]}
           if exp.save_shots else {}),
    })
    return path


def _shots_record(r: RunResult, qc) -> dict:
    """Packed shots; if they cannot be packed, the raw strings are kept with the reason."""
    if not r.bitstrings:
        return {"error": "the backend returned no per-shot data"}
    try:
        return F.pack(F.bits_from_strings(r.bitstrings, qc.num_clbits))
    except ValueError as exc:
        return {"error": str(exc), "raw": list(r.bitstrings)}


def cmd_experiment(args) -> int:
    if args.job_id and args.target.split(":")[0] in ("qi", "noisy"):
        print("error: --job-id works only with IBM jobs", file=sys.stderr)
        return 2
    if getattr(args, "shape", False) and not getattr(args, "from_run", None):
        print("error: --shape re-analyses a saved run: use it with --from-run", file=sys.stderr)
        return 2
    try:
        exp = _build(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    shots = args.shots or exp.shots
    if getattr(args, "stim", False):
        return _fdnc_stim(args, exp, shots)
    if getattr(args, "from_run", None):
        if args.experiment == "phone":
            return _phone_from_run(args, exp)
        if args.experiment == "whisper":
            return _whisper_from_run(args, exp)
        if args.experiment == "listen":
            return _listen_from_run(args, exp)
        return _fdnc_from_run(args)
    if args.draw:
        for qc in exp.circuits:
            print(f"--- {qc.name}")
            print(qc.draw(output="text"))

    submitted: list[str] = []
    is_cloud = args.target.split(":")[0] in ("ibm", "qi")

    def on_submit(job_id: str) -> None:
        submitted.append(job_id)
        if is_cloud:
            print(f"submitted job {job_id}; waiting in the provider queue "
                  "(Ctrl+C stops waiting, the job keeps running)", flush=True)

    try:
        if args.job_id:
            ex = fetch_ibm_job(args.job_id, exp.circuits, memory=exp.memory)
        else:
            min_q = max(qc.num_qubits for qc in exp.circuits)
            target = make_target(args.target, seed=args.seed, min_qubits=min_q)
            # QI emulators return each qubit's last measurement instead of the classical bits: fdnc, phone and whisper
            # read mid-circuit outcomes or roles mapped to other bits, so all three would come out wrong there.
            if ("triple" in exp.meta or "layout" in exp.meta or "whisper" in exp.meta) and args.target.startswith("qi:") \
                    and not target.is_hardware:
                raise TargetError("Quantum Inspire emulators return each qubit's last measurement instead of the "
                                  "classical bits; run " + exp.name.split("_")[0] + " on a QI QPU or ideal"
                                  + (", or --stim" if "triple" in exp.meta else ""))
            if "layout" in exp.meta:
                cmap = getattr(target.backend, "coupling_map", None)
                P.check_layout(list(exp.meta["layout"].values()), cmap.get_edges() if cmap is not None else None)
            if "whisper" in exp.meta:
                cmap = getattr(target.backend, "coupling_map", None)
                W.check_layout(cmap.get_edges() if cmap is not None else None)
            if "triple" in exp.meta:
                cmap = getattr(target.backend, "coupling_map", None)
                F.check_triple(exp.meta["triple"], cmap.get_edges() if cmap is not None else None)
            shots = min(shots, getattr(target.backend, "max_shots", None) or shots)
            print(f"target {args.target} -> backend {target.backend.name} ({target.num_qubits} qubits), "
                  f"{len(exp.circuits)} circuit(s) x {shots} shots", flush=True)
            if args.qi_batches:
                ex = _resume_qi(args, exp, target, shots, on_submit)
                if ex is None:
                    return 3
            else:
                ex = target.run(exp.circuits, shots, memory=exp.memory, tags=[exp.name, *exp.tags],
                                on_submit=on_submit, transpile_options=exp.transpile, max_batch=exp.max_batch)
    except (TargetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if submitted and args.target.startswith("ibm"):
            print(f"\nstopped waiting. Fetch later: qlab {args.experiment} ... --job-id {submitted[-1]}")
        elif args.target.startswith("qi:") and (submitted or args.qi_batches):
            earlier = [b.strip() for b in (args.qi_batches or "").split(",") if b.strip()]
            batches = ",".join([*earlier, *submitted])
            print(f"\nstopped waiting; the batches keep running on the provider side. "
                  f"Resume later: qlab {args.experiment} ... --qi-batches {batches}")
        elif submitted:
            print(f"\nstopped waiting; job(s) {', '.join(submitted)} keep running on the provider side")
        return 130

    path, save_failed = None, False
    if ex.is_hardware and not args.no_save:
        try:
            path = _save(exp, ex, None)
        except Exception as exc:
            save_failed = True
            print(f"error: could not save the run ({type(exc).__name__}: {exc}); jobs {','.join(ex.job_ids)} "
                  "keep their results on the provider side", file=sys.stderr)
    try:
        report = exp.analyze(ex)
    except Exception as exc:
        kept = f"; raw data kept in {path}" if path else ""
        print(f"error: analysis failed: {type(exc).__name__}: {exc}{kept}", file=sys.stderr)
        return 1
    print(f"\n== {report.title} ==  [{ex.backend}{', real QPU' if ex.is_hardware else ', simulator'}]")
    for line in report.lines:
        print(line)
    if ex.quantum_seconds is not None:
        print(f"QPU time used: {ex.quantum_seconds:.1f} s")
    if path:
        try:
            print(f"saved: {_save(exp, ex, report, path)}")
        except Exception as exc:
            print(f"error: metrics not added to {path} ({type(exc).__name__}: {exc}); raw data is there",
                  file=sys.stderr)
            return 1
    return 1 if save_failed else 0


def _resume_qi(args, exp: X.Experiment, target, shots: int, on_submit) -> Execution | None:
    """Collect finished circuits from earlier QI batch jobs, submit only the ones that never ran."""
    if not args.target.startswith("qi:"):
        raise TargetError("--qi-batches works only with a Quantum Inspire target")
    ids = _ints(args.qi_batches)
    names = [qc.name for qc in exp.circuits]
    if len(set(names)) != len(names):
        raise TargetError("circuit names are not unique; cannot match earlier results")
    got = fetch_qi_batches(ids, exp.circuits, expected=qi_circuit_files(exp.circuits, target.backend, exp.transpile),
                           backend_type_id=getattr(target.backend, "id", None))
    found = got.found
    exp.meta["qi_resumed_from"] = dict(got.source)  # circuit -> earlier batch; the rest ran in this invocation
    for note in got.notes:
        print(f"  {note}", flush=True)
    if got.pending:
        print(f"{len(got.pending)} circuit(s) still queued or running; rerun the same command later", flush=True)
        return None
    missing = [qc for qc in exp.circuits if qc.name not in found]
    print(f"found {len(found)} finished circuit(s) in batches {','.join(map(str, ids))}; "
          f"submitting {len(missing)} missing", flush=True)
    job_ids = [str(i) for i in ids]
    is_hw = target.is_hardware
    if missing:
        new = target.run(missing, shots, memory=exp.memory, tags=[exp.name, *exp.tags], on_submit=on_submit,
                         transpile_options=exp.transpile, earlier_batches=job_ids,
                         max_batch=exp.max_batch)
        found.update({qc.name: r for qc, r in zip(missing, new.results, strict=True)})
        job_ids += new.job_ids
    shot_counts = {r.shots for r in found.values()}
    if len(shot_counts) != 1:
        print(f"note: circuits ran with different shot counts {sorted(shot_counts)}", flush=True)
    return Execution(args.target, target.backend.name, is_hw, [found[n] for n in names], job_ids)


def _preps(args) -> tuple[tuple[int, int], ...]:
    return F.parse_preps(args.preps) if getattr(args, "preps", None) else F.SIGNS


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


def _utc_seconds(text: str) -> int:
    from datetime import datetime, timezone

    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"--at {text!r} needs a time zone, e.g. 2026-12-11T02:00:00Z")
    if t.microsecond:
        raise ValueError("--at is whole seconds")
    return int(t.astimezone(timezone.utc).timestamp())


def _decoder(text: str) -> dict[int, float]:
    """'1:120.5,6:-31' -> {1: 120.5, 6: -31.0}: decoder angle in degrees per receiver qubit."""
    out = {}
    for part in text.split(","):
        q, _, a = part.partition(":")
        if not a:
            raise ValueError(f"--decoder {text!r}: expected qubit:degrees pairs, e.g. 1:120.5,6:-31")
        out[int(q)] = float(a)
    return out


def _listen_from_run(args, exp: X.Experiment) -> int:
    """Re-analyse a saved microphone run from its packed shots: no network."""
    path = Path(args.from_run)
    try:
        data = json.loads(path.read_text())
        names = data.get("meta", {}).get("circuits")
        if data.get("experiment") != exp.name or names != [qc.name for qc in exp.circuits]:
            raise ValueError(f"{path.name} is not a run of these microphone circuits")
        if len(data.get("shots", [])) != len(names) or not all("bits_b64" in s for s in data["shots"]):
            raise ValueError(f"{path.name} has no per-shot data for every circuit")
        for key in ("triple", "notes", "pads", "copies"):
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
    lines, _ = L.analyze_replay(shots)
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
        if args.phase_robust_bell or args.mid_barrier or args.mid_only or args.twirl or args.copies is not None:
            raise ValueError("--phase-robust-bell, --mid-barrier, --mid-only, --twirl and --copies choose the circuits "
                             "of a new run; a saved run is analysed with the circuits it has")
        settings, bits, triple, data = F.load_run(path)
        window = _window(args, data["meta"].get("window", DEFAULT_WINDOW))
        note = None
        if args.use_rounds:
            rounds = sorted(set(_ints(args.use_rounds)))
            have = sorted({s.rounds for s in settings if s.variant in F.WITNESSES})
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


def cmd_status(_args) -> int:
    import qiskit
    import qiskit_aer

    fakes = sorted((b.num_qubits, b.name.removeprefix("fake_")) for b in fake_backends())
    big = [name for nq, name in fakes if nq >= 100]
    print(f"Local: qiskit {qiskit.__version__}, aer {qiskit_aer.__version__}")
    print("  ideal              noiseless simulator")
    print(f"  noisy:<chip>       noise of a real IBM chip; 100+ qubit models: {', '.join(big)}")

    print("\nIBM Quantum (ibm, ibm:<name>):")
    try:
        service = ibm_service()
        for b in service.backends(simulator=False):
            st = b.status()
            state = "online" if st.operational else f"offline ({st.status_msg})"
            print(f"  {b.name:18s} {b.num_qubits:4d} qubits  {state:10s} queue {st.pending_jobs}")
        try:
            usage = service.usage()
            keep = {k: v for k, v in usage.items() if not isinstance(v, (list, dict))}
            print(f"  usage: {keep}")
        except Exception as exc:
            print(f"  usage: unavailable ({type(exc).__name__})")
    except TargetError as exc:
        print(f"  not configured: {exc}")
    except Exception as exc:
        print(f"  error: {type(exc).__name__}: {exc}")

    print("\nQuantum Inspire (qi:<name>):")
    try:
        for b in qi_provider().backends():
            bt = b.get_backend_type()
            kind = "QPU" if bt.is_hardware else "emulator"
            print(f"  {b.name:18s} {b.num_qubits:4d} qubits  {kind:8s} {b.status.value:12s} "
                  f"{'available' if b.available else 'unavailable'}")
    except TargetError as exc:
        print(f"  not configured: {exc}")
    except Exception as exc:
        print(f"  error: {type(exc).__name__}: {exc}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qlab", description="First experiments on qubits")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="what is reachable: simulators, IBM Quantum, Quantum Inspire")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-t", "--target", default="ideal",
                        help="ideal | noisy:<chip> | ibm | ibm:<name> | qi:<name> (default: ideal)")
    common.add_argument("-s", "--shots", type=int, help="shots per circuit")
    common.add_argument("--seed", type=int, help="simulator seed for reproducible runs")
    common.add_argument("--job-id", help="analyze an already submitted IBM job instead of submitting")
    common.add_argument("--qi-batches", help="Quantum Inspire: comma-separated batch job ids of an interrupted run; "
                                             "finished circuits are fetched, missing ones submitted")
    common.add_argument("--draw", action="store_true", help="print the circuits before running")
    common.add_argument("--no-save", action="store_true",
                        help="do not write runs/*.json (only real-QPU runs are saved)")

    sub.add_parser("bell", parents=[common], help="entangle two qubits")
    g = sub.add_parser("ghz", parents=[common], help="entangle n qubits")
    g.add_argument("-n", type=int, default=5)
    sub.add_parser("chsh", parents=[common], help="Bell inequality test: is it really quantum?")
    gr = sub.add_parser("grover", parents=[common], help="quantum search")
    gr.add_argument("--marked", default="101", help="bitstring to find (default 101)")
    gr.add_argument("--iterations", type=int)
    q = sub.add_parser("qrng", parents=[common], help="quantum random number generator")
    q.add_argument("--bytes", type=int, default=32)
    q.add_argument("--qubits", type=int, default=4)
    ph = sub.add_parser("phone", parents=[common],
                        help="Violaris's inter-branch message transfer (a Wigner's-friend 'Everett phone') with a "
                             "decoherence control")
    ph.add_argument("--layout", default=",".join(map(str, P.DEFAULT_LAYOUT)),
                    help="physical qubits for " + ",".join(P.ROLES) + " (default: Tuna-9 around q4)")
    ph.add_argument("--from-run", help="re-analyse a saved runs/*.json from its counts instead of running anything")
    li = sub.add_parser("listen", parents=[common],
                        help="quantum microphone: the notes in Tuna-9's per-shot noise (record 1: --replay)")
    li.add_argument("--replay", action="store_true",
                    help="record 1: replay the archive's Bell programs (4-2-5) and the padded ZZ, check the "
                         "parallelogram, the padding and the archived notes (18 circuits x 131072 shots)")
    li.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    wh = sub.add_parser("whisper", parents=[common],
                        help="a message to qubits nobody touches, carried by measurement crosstalk (no --message: "
                             "the calibration)")
    wh.add_argument("--message", help="ASCII text to send, one circuit per bit; needs --decoder")
    wh.add_argument("--decoder", help="decoder angle per receiver from the calibration, e.g. 1:120.5,6:-31")
    wh.add_argument("--controls", action="store_true",
                    help="step 3: the chip's hearing map, a whisper to the past, a whisper through entanglement")
    wh.add_argument("--pair", action="store_true",
                    help="step 3b: does measuring q3 leave q6 elsewhere than measuring q5 does (160 circuits, batches of 4)")
    wh.add_argument("--pause", action="store_true",
                    help="step 5: does a measurement of q3 turn the receivers, or only the 800 ns it takes (wait on every "
                         "qubit instead; 128 circuits, batches of 4)")
    wh.add_argument("--idle", action="store_true",
                    help="step 6: the receivers' idle frequency from pauses of 100 ... 800 ns (step 5's pauses leave it "
                         "known only up to multiples of 1.25 MHz; 128 circuits, batches of 4)")
    wh.add_argument("--pause-k", action="store_true",
                    help="step 5, second run (descriptive): do the turns of two and three measurements of q3 in a row "
                         "add up (64 circuits, batches of 4)")
    wh.add_argument("--beacon", choices=W.BEACON_KINDS,
                    help="step 4: listen before the time --at, send that time at that time, listen after; "
                         "needs --at and --decoder (near vs none)")
    wh.add_argument("--at", help="the beacon's time, UTC, e.g. 2026-12-11T02:00:00Z")
    wh.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    f = sub.add_parser("fdnc", parents=[common],
                       help="Kalai's conjecture: joint noise on a pair entangled only through a mediator")
    f.add_argument("--triple", default="0,1,3", help="A,M,B physical qubits: A-M, M-B coupled, A-B not (default 0,1,3)")
    f.add_argument("--rounds", default="1,2,4", help="numbers of CNOT rounds k (default 1,2,4; k=0 always runs)")
    f.add_argument("--window", type=int, default=None,
                   help=f"shots per covariance window, >= 2 (drift guard); default {DEFAULT_WINDOW}, "
                        "or the run's own with --from-run")
    f.add_argument("--stim", action="store_true", help="run the stim noise model locally instead of --target")
    f.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    f.add_argument("--use-rounds", help="--from-run: use only these k of the witness, e.g. 1,2")
    f.add_argument("--write-metrics", action="store_true", help="--from-run: store the metrics in the run file")
    f.add_argument("--shape", action="store_true",
                   help="--from-run: also print how y_k grows with k for each witness whose target is B, k=0 from "
                        "the spam circuits: line vs k^2 and the next-shot slope (exploratory, not in the metrics)")
    f.add_argument("--preps", help="witness preparations, e.g. 0+,0- (A=|0> only); default all four. With "
                                   "--from-run: analyse only these (a choice made at re-analysis is noted)")
    f.add_argument("--phase-robust-bell", action="store_true",
                   help="entanglement check in ZZ, XX, YY, XY, YX with a barrier before M's measurement: "
                        "fidelity with the closest (|00>+e^(i theta)|11>)/sqrt2, robust to a fixed phase")
    f.add_argument("--mid-barrier", action="store_true",
                   help="needs --phase-robust-bell: the mediated witness also with a barrier before M's measurement "
                        "(B's last gate then runs before M is read); that one is the verdict's witness, the one "
                        "without the barrier a control, and the barrier check compares them; no direct gate")
    f.add_argument("--mid-only", action="store_true",
                   help="needs --phase-robust-bell and A=|0> preparations (--preps 0+,0-): the mediated witness with the barrier (the verdict's) and the same "
                        "rounds with no CX, M measured only; the measurement-only line reads the latter, the gate "
                        "check compares the two; no direct gate")
    f.add_argument("--twirl", type=int, default=0, metavar="N",
                   help="needs --phase-robust-bell: the verdict's witness is the mediated one with the barrier, "
                        f"Pauli-twirled in N random instances per k and preparation (N >= {F.TWIRL_MIN}), analysed as "
                        "their mixture; identical untwirled copies run next to it; no direct gate")
    f.add_argument("--copies", type=int, default=None, metavar="M",
                   help=f"--twirl: untwirled copies of the witness and of the no-gate circuits per cell (default 16, "
                        f">= {F.COPIES_MIN}): drift between circuits and the untwirled reading")
    for name, default, text in (("p2", 0.06, "two-qubit depolarizing per CX"), ("p1", 0.001, "per 1q gate"),
                                ("readout", 0.05, "readout flip"), ("prep", 0.01, "preparation/reset flip"),
                                ("idle", 0.02, "idle depolarizing during the mid-circuit measurement"),
                                ("joint", 0.0, "Kalai's joint depolarizing weight per round")):
        f.add_argument(f"--{name}", type=float, default=default, help=f"--stim: {text} (default {default})")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "status":
        return cmd_status(args)
    args.experiment = args.command
    return cmd_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
