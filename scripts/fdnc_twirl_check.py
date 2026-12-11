"""Model checks of the Pauli-twirled FDNC witness (docs/kalai/run-6-twirl.md, the sixth run's plan).

uv run python scripts/fdnc_twirl_check.py coherent [eps]                  # aer: coherent CZ errors, ~10 s
uv run python scripts/fdnc_twirl_check.py calibrate TWIRL COPIES SHOTS REPS  # stim: are the errors right? slow
uv run python scripts/fdnc_twirl_check.py drift TWIRL COPIES SHOTS Q REPS     # stim: does the drift guard catch drift?

coherent: the qiskit circuits of a twirl run, transpiled to a model gate set (cz, rz, sx, x) with the run's own
options, on aer with one fixed random coherent error exp(-i eps H / 4) after every CZ of A-M and of M-B and no other
noise. Prints y_k of the untwirled copies and of the mixture of twirled instances.

calibrate: REPS independent runs of the twirl plan on the stim model with independent Pauli noise only (no joint
part, so every lam is 0 in truth). Compares the jackknife errors with the spread over runs, and counts how often
the twirled sigma passes 2 and 3 and how often the 95% interval of the difference holds 0.

drift: REPS runs of the twirl plan on the same stim model with drift between circuits injected: each twirled circuit
and each untwirled copy runs, with probability 1/2, in a bad stretch where A's and B's outcomes flip independently
with probability Q * k more. Prints, per run, the drift guard's sigma, the twirled witness's sigma (which the drift
alone moves) and whether the verdict was withheld.

Seeds are fixed; stim's random stream depends on the machine's SIMD width, so another machine gives other
numbers within the errors.
"""

import itertools
import sys

import numpy as np

from qlab import experiments as X
from qlab import fdnc as F

T = (0, 1, 4)
A0 = ((0, 0), (0, 1))
KS = (1, 2, 4, 8)
NOISE = F.Noise(p2=0.03, p1=0.001, readout=0.03, prep=0.01, idle=0.01)  # independent Pauli noise only
EDGES = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 8), (7, 8)]


def coherent(eps: float) -> None:
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.quantum_info import Pauli
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, coherent_unitary_error
    from scipy.linalg import expm

    rng = np.random.default_rng(3)
    nm = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    for pair in ((T[0], T[1]), (T[1], T[2])):
        h = sum(rng.normal() * Pauli("".join(p)).to_matrix() for p in itertools.product("IXYZ", repeat=2)
                if "".join(p) != "II")
        for qs in (pair, pair[::-1]):
            nm.add_quantum_error(coherent_unitary_error(expm(-1j * eps * h / 4)), "cz", list(qs))
    exp = X.fdnc(T, list(KS), preps=A0, phase_bell=True, twirl=16, copies=8)
    settings = [F.setting_from_name(n) for n in exp.meta["settings"]]
    backend = GenericBackendV2(num_qubits=9, basis_gates=["cz", "rz", "sx", "x"], coupling_map=EDGES, seed=1)
    isa = generate_preset_pass_manager(backend=backend, seed_transpiler=7, **exp.transpile).run(exp.circuits)
    res = AerSimulator(noise_model=nm).run(isa, shots=2000, memory=True, seed_simulator=11).result()
    bits = [F.bits_from_strings(res.get_memory(i), s.n_clbits) for i, s in enumerate(settings)]
    m = F.analyze(settings, bits, T).metrics
    print(f"coherent error eps = {eps} on every CZ of A-M and M-B, {len(isa)} circuits x 2000 shots, aer")
    for name, label in (("mediated-barrier", "untwirled copies"), ("twirled", "twirled mixture ")):
        print(f"  {label}: " + "  ".join(f"k={k}: {m[name]['y'][k]:+.4f} +- {m[name]['y_se'][k]:.4f}" for k in KS))
    print(f"  twirled verdict sigma {m['lam_sigma']:+.2f}, flags {m['flags']}; copies notes {m['copies_notes']}")
    d = m.get("untwirled_minus_twirled")
    print(f"  untwirled minus twirled: {d['diff']:+.5f}, 95% [{d['lower95']:+.5f}, {d['upper95']:+.5f}]: {d['outcome']}"
          if d else f"  difference withheld: {m['copies_no_fit']}")


def calibrate(twirl: int, copies: int, shots: int, reps: int) -> None:
    plan = F.plan_twirl(KS, twirl, copies, preps=A0)
    rows = []
    for r in range(reps):
        m = F.analyze(plan, F.simulate(plan, T, NOISE, shots, seed=100000 * (r + 1)), T).metrics
        tw, cp, d = m["twirled"], m.get("mediated-barrier"), m.get("untwirled_minus_twirled")
        rows.append([tw["lam"], tw["lam_se"], m["lam_sigma"], *((cp["lam"], cp["lam_se"]) if cp else (np.nan,) * 2),
                     *((d["lower95"], d["upper95"]) if d else (np.nan, np.nan)), bool(m["flags"])])
    a = np.array(rows, float)
    print(f"{reps} runs of {len(plan)} circuits x {shots} shots, {twirl} twirl instances, {copies} copies; "
          "independent Pauli noise only")
    for i, name in ((0, "twirled"), (3, "copies ")):
        print(f"  {name} lam: mean {a[:, i].mean():+.5f}, SD over runs {a[:, i].std(ddof=1):.5f}, "
              f"jackknife error: root mean square {np.sqrt(np.mean(a[:, i + 1] ** 2)):.5f}")
    sig = a[:, 2]
    print(f"  twirled sigma: SD {sig.std(ddof=1):.2f}; |sigma| > 2 in {np.mean(abs(sig) > 2):.3f} (normal 0.046), "
          f"> 3 in {np.mean(sig > 3):.3f} (normal 0.001)")
    ok = ~np.isnan(a[:, 5])
    print(f"  difference: 95% interval holds 0 in {np.mean((a[ok, 5] <= 0) & (a[ok, 6] >= 0)):.3f} of {ok.sum()} runs "
          f"with a reading; runs with NO VERDICT: {a[:, 7].mean():.3f}")


def drift(twirl: int, copies: int, shots: int, q: float, reps: int) -> None:
    plan = F.plan_twirl(KS, twirl, copies, preps=A0)
    print(f"{reps} runs of {len(plan)} circuits x {shots} shots, {twirl} twirl instances, {copies} copies; drift: half "
          f"of the twirled and copy circuits flip A and B with {q} * k more")
    caught = 0
    for r in range(reps):
        rng = np.random.default_rng(r)
        bits = []
        for s, arr in zip(plan, F.simulate(plan, T, NOISE, shots, seed=200000 * (r + 1)), strict=True):
            if s.variant in ("twirled", "mediated-barrier") and rng.random() < 0.5:
                arr = arr.copy()
                arr[rng.random(len(arr)) < q * s.rounds, s.n_mid] ^= True
                arr[rng.random(len(arr)) < q * s.rounds, s.n_mid + 1] ^= True
            bits.append(arr)
        m = F.analyze(plan, bits, T).metrics
        hit = any(f.startswith("identical copies drift together") for f in m["flags"])
        caught += hit
        print(f"  run {r}: drift guard {m['drift_between_copies']['sigma']:+.1f} sigma, twirled witness "
              f"{m['lam_sigma']:+.1f} sigma, verdict {'withheld by the guard' if hit else 'not withheld by the guard'}"
              f"; other flags: {[f for f in m['flags'] if not f.startswith('identical copies')]}")
    print(f"  the guard withheld the verdict in {caught} of {reps} runs")


if __name__ == "__main__":
    if sys.argv[1:2] == ["coherent"]:
        coherent(float(sys.argv[2]) if len(sys.argv) > 2 else 0.2)
    elif sys.argv[1:2] == ["calibrate"] and len(sys.argv) == 6:
        calibrate(*map(int, sys.argv[2:]))
    elif sys.argv[1:2] == ["drift"] and len(sys.argv) == 7:
        drift(*map(int, sys.argv[2:5]), float(sys.argv[5]), int(sys.argv[6]))
    else:
        sys.exit(__doc__)
