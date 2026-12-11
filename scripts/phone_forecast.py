"""Forecast of `qlab phone` on Tuna-9 (docs/everett-phone.md), from a simple noise model; not part of any analysis.

uv run python scripts/phone_forecast.py [SHOTS]

Tuna-9's couplings and native gates (CZ, RZ, SX, X) via GenericBackendV2, the experiment's own transpile options,
then Aer with: depolarizing p2 on every CZ (3% and 6%), 0.1% on every SX and X, readout P(1|0) = 2%, P(0|1) = 3%.
No crosstalk, relaxation, leakage or coherent errors: the forecast is an optimistic sketch of the scale.
"""

import sys

from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from qlab import experiments as X
from qlab import phone as P

TUNA9 = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]


def main(shots: int) -> None:
    exp = X.phone()
    model = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9, seed=1)
    isa = generate_preset_pass_manager(backend=model, seed_transpiler=7, **exp.transpile).run(exp.circuits)
    for p2 in (0.03, 0.06):
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cz"])
        nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["sx", "x"])
        nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.03, 0.97]]))
        res = AerSimulator(noise_model=nm, seed_simulator=3).run(isa, shots=shots).result()
        _, lines, _ = P.analyze_counts([res.get_counts(i) for i in range(len(isa))])
        print(f"== CZ depolarizing {p2}, {shots} shots per circuit")
        print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8192)
