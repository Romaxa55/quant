"""`qlab status`: what is reachable."""

from __future__ import annotations

from qlab.backends import TargetError, fake_backends, ibm_service, qi_provider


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
