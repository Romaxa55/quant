"""`qlab <experiment>`: build, run on the target, save, analyse. Resuming Quantum Inspire batches."""

from __future__ import annotations

import sys

from qlab import experiments as X
from qlab import fdnc as F
from qlab import phone as P
from qlab import whisper as W
from qlab.backends import (
    Execution,
    TargetError,
    fetch_ibm_job,
    fetch_qi_batches,
    make_target,
    qi_circuit_files,
)
from qlab.cli.build import _build, _ints
from qlab.cli.offline import (
    _clock_from_run,
    _fdnc_from_run,
    _fdnc_stim,
    _ladder_from_run,
    _listen_from_run,
    _phone_from_run,
    _whisper_from_run,
)
from qlab.cli.runs import _save


def cmd_experiment(args) -> int:
    if args.job_id and args.target.split(":")[0] in ("qi", "noisy"):
        print("error: --job-id works only with IBM jobs", file=sys.stderr)
        return 2
    if getattr(args, "from_run", None) and (getattr(args, "twirl_window_a", "IXYZ") != "IXYZ"
                                            or getattr(args, "probe", None) is not None
                                            or getattr(args, "probe_rounds", None)):
        print("error: --twirl-window-a, --probe and --probe-rounds choose the circuits of a new run; a saved run is "
              "analysed with the circuits it has", file=sys.stderr)
        return 2
    if getattr(args, "from_run", None) and (getattr(args, "reading", 0) or getattr(args, "reading_qubits", "")
                                            or getattr(args, "m_state", 0) or getattr(args, "clean_record", False)
                                            or getattr(args, "clean_drop", False)):
        print("error: --reading, --reading-qubits, --m-state, --clean-record and --clean-drop choose the circuits of a "
              "new run; a "
              "saved run is "
              "analysed with the circuits it has", file=sys.stderr)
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
        if args.experiment == "ladder":
            return _ladder_from_run(args, exp)
        if args.experiment == "clock":
            return _clock_from_run(args, exp)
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
    if got.foreign:
        raise TargetError(f"{len(got.foreign)} job(s) in --qi-batches ran circuits this command does not build (e.g. "
                          f"{got.foreign[0]}): other flags than the run had (--twirl-window-a?) or other batches; "
                          "not mixing two plans in one run")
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
