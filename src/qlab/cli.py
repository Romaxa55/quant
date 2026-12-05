"""qlab command line."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from qlab import experiments as X
from qlab.backends import (
    Execution,
    TargetError,
    fake_backends,
    fetch_ibm_job,
    ibm_service,
    make_target,
    qi_provider,
)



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
    raise SystemExit(f"unknown experiment {args.experiment}")


def _save(exp: X.Experiment, ex: Execution, report: X.Report) -> Path:
    out_dir = runs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-{exp.name}-{re.sub(r'[^A-Za-z0-9_-]+', '_', ex.target)}.json"
    path.write_text(json.dumps({
        "time": datetime.now().isoformat(timespec="seconds"),
        "experiment": exp.name,
        "target": ex.target,
        "backend": ex.backend,
        "is_hardware": ex.is_hardware,
        "job_ids": ex.job_ids,
        "quantum_seconds": ex.quantum_seconds,
        "counts": [r.counts for r in ex.results],
        "metrics": report.metrics,
    }, indent=2, ensure_ascii=False))
    return path


def cmd_experiment(args) -> int:
    if args.job_id and args.target.split(":")[0] in ("qi", "noisy"):
        print("error: --job-id works only with IBM jobs", file=sys.stderr)
        return 2
    try:
        exp = _build(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    shots = args.shots or exp.shots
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
            print(f"target {args.target} -> backend {target.backend.name} ({target.num_qubits} qubits), "
                  f"{len(exp.circuits)} circuit(s) x {shots} shots", flush=True)
            ex = target.run(exp.circuits, shots, memory=exp.memory, tags=[exp.name, *exp.tags],
                            on_submit=on_submit)
    except TargetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if submitted and args.target.startswith("ibm"):
            print(f"\nstopped waiting. Fetch later: qlab {args.experiment} ... --job-id {submitted[-1]}")
        elif submitted:
            print(f"\nstopped waiting; job(s) {', '.join(submitted)} keep running on the provider side")
        return 130

    report = exp.analyze(ex)
    print(f"\n== {report.title} ==  [{ex.backend}{', real QPU' if ex.is_hardware else ', simulator'}]")
    for line in report.lines:
        print(line)
    if ex.quantum_seconds is not None:
        print(f"QPU time used: {ex.quantum_seconds:.1f} s")
    if ex.is_hardware and not args.no_save:
        print(f"saved: {_save(exp, ex, report)}")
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
    common.add_argument("--draw", action="store_true", help="print the circuits before running")
    common.add_argument("--no-save", action="store_true", help="do not write runs/*.json (only real-QPU runs are saved)")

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
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "status":
        return cmd_status(args)
    args.experiment = args.command
    return cmd_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
