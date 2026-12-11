"""Shared fixtures of the fdnc tests: the triple, the Tuna-9 model and the plans used by several files."""

from pathlib import Path

import numpy as np
from qiskit.providers.fake_provider import GenericBackendV2

from qlab import fdnc as F

TRIPLE = (0, 1, 3)


TUNA9_EDGES = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]


TUNA_LIKE = F.Noise(p2=0.06, p1=0.001, readout=0.05, prep=0.01, idle=0.02)


def tuna9():
    return GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=TUNA9_EDGES, seed=1)


RUNS = Path(__file__).resolve().parent.parent / "runs"


A0 = ((0, 0), (0, 1))


MID_BARRIER_PLAN = F.plan((1, 2, 4), variants=("mediated", "mediated-barrier"), preps=((0, 0), (0, 1)),
                          phase_bell=True)


def _extra_b_flips(sets, bits, variant, p_round, seed, both=False):
    """Flip X_B (and with both=True also Z_A) in the B=|-> witness cells of one variant, 1-(1-p)^k of the shots."""
    rng = np.random.default_rng(seed)
    out = [arr.copy() for arr in bits]
    for i, s in enumerate(sets):
        if s.variant == variant and s.sb == 1:
            hit = rng.random(len(out[i])) < 1 - (1 - p_round) ** s.rounds
            out[i][hit, s.n_mid + 1] ^= True
            if both:
                out[i][hit, s.n_mid] ^= True
    return out


# ---------------------------------------------------------------- Pauli twirl

TWIRL_PLAN = F.plan_twirl((1, 2, 4), 8, 4, preps=A0)
