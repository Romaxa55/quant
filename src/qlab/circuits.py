"""Circuit builders.

Bit order follows Qiskit: in a counts key the rightmost character is qubit 0.
"""

import math

from qiskit import QuantumCircuit

CHSH_ALICE = (0.0, math.pi / 2)
CHSH_BOB = (math.pi / 4, -math.pi / 4)


def bell() -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell")
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def ghz(n: int) -> QuantumCircuit:
    if n < 2:
        raise ValueError("GHZ needs at least 2 qubits")
    qc = QuantumCircuit(n, name=f"ghz{n}")
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure_all()
    return qc


def chsh(alice_angle: float, bob_angle: float, name: str = "chsh") -> QuantumCircuit:
    """Bell pair measured along cos(t)Z + sin(t)X for each side.

    Ry(-t) before a Z measurement turns it into a measurement of cos(t)Z + sin(t)X,
    so for |Phi+> the correlator is E(a, b) = cos(a - b).
    """
    qc = QuantumCircuit(2, name=name)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(-alice_angle, 0)
    qc.ry(-bob_angle, 1)
    qc.measure_all()
    return qc


def chsh_set() -> list[QuantumCircuit]:
    """Four CHSH settings in order (a0,b0), (a0,b1), (a1,b0), (a1,b1)."""
    return [
        chsh(a, b, name=f"chsh_a{i}b{j}")
        for i, a in enumerate(CHSH_ALICE)
        for j, b in enumerate(CHSH_BOB)
    ]


def grover_iterations(n: int) -> int:
    return max(1, math.floor(math.pi / 4 * math.sqrt(2**n)))


def _mcz(qc: QuantumCircuit, n: int) -> None:
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)


def grover(marked: str, iterations: int | None = None) -> QuantumCircuit:
    """Grover search for one marked bitstring (Qiskit order, qubit 0 is rightmost)."""
    n = len(marked)
    if n < 2 or set(marked) - {"0", "1"}:
        raise ValueError("marked must be a bitstring of length >= 2")
    k = grover_iterations(n) if iterations is None else iterations
    zero_qubits = [q for q in range(n) if marked[n - 1 - q] == "0"]

    qc = QuantumCircuit(n, name=f"grover_{marked}")
    qc.h(range(n))
    for _ in range(k):
        if zero_qubits:
            qc.x(zero_qubits)
        _mcz(qc, n)
        if zero_qubits:
            qc.x(zero_qubits)
        qc.h(range(n))
        qc.x(range(n))
        _mcz(qc, n)
        qc.x(range(n))
        qc.h(range(n))
    qc.measure_all()
    return qc


def grover_success_probability(n: int, iterations: int) -> float:
    theta = math.asin(1 / math.sqrt(2**n))
    return math.sin((2 * iterations + 1) * theta) ** 2


def qrng(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"qrng{n}")
    qc.h(range(n))
    qc.measure_all()
    return qc
