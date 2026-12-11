"""Shared helpers of the whisper tests: the Tuna-9 edges, a crosstalk model and the simulator run."""

import math

from qiskit import transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate
from qiskit_aer import AerSimulator

from qlab import whisper as W

TUNA9 = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]


TURN = {1: 133.0, 6: -35.0}  # what measuring q3 did to q1 and q6 in the probes of 2026-12-06


def _with_crosstalk(qc):
    """The circuit plus the turn Tuna-9 gives the receivers while q3 is measured (the simulator has no crosstalk)."""
    qc = qc.copy()
    if not any(i.operation.name == "measure" and qc.find_bit(i.qubits[0]).index == W.NEAR for i in qc.data):
        return qc
    second = [k for k, i in enumerate(qc.data) if i.operation.name == "barrier"][1]
    for r, deg in TURN.items():
        qc.data.insert(second, CircuitInstruction(RZGate(math.radians(deg)), [qc.qubits[r]]))
    return qc


def _run(circuits, shots=20000, memory=False):
    sim = AerSimulator(seed_simulator=3)
    res = sim.run(transpile([_with_crosstalk(c) for c in circuits], sim, optimization_level=1), shots=shots,
                  memory=memory).result()
    counts = [res.get_counts(i) for i in range(len(circuits))]
    return (counts, [res.get_memory(i) for i in range(len(circuits))]) if memory else counts
