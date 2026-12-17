"""Test of Kalai's fully depolarizing noise conjecture (FDNC) on a cloud QPU.

Kalai (arXiv:2609.33508) conjectures that the noise on entangled physical qubits always contains a joint
fully depolarizing part D_AB(rho) = I/4 (x) Tr_AB(rho) whose weight is comparable to a two-qubit gate
error. The sharp case (his §2.2) is a pair entangled only through a mediator: independent faults give such
a pair a joint part of order t^2, the conjecture gives order t.

Mediated CNOT (A-M and M-B coupled, A-B not), M starting the round in a computational state |c>:

    CX(A,M); CX(M,B); H(M); measure M -> m   =   CNOT(A->B), then Z_A^m and X_B^c (fixed in software)

After the measurement M is left in |m>, which is the c of the next round, so M is never reset. (On QI
Tuna-9 `reset` of one qubit re-initialises every qubit: probe job 977796. Do not use it mid-circuit.)

Witness (Kalai's own example, §2.2 footnote 2). A starts in a Z eigenstate, the target in an X eigenstate:
fixed points of the CNOT and untouched by both frame corrections. After k rounds measure Z_A and X_target.
No single fault in any round flips both outcomes (single_fault_signature; both_flip_mechanisms), so
independent faults leave the outcomes uncorrelated, while a joint depolarizing part of weight lam per round
gives <z x> (1 - lam)^k = <z><x>. Preparation and readout errors cancel in the ratio; the slope over k >= 1
removes anything that does not grow with the number of rounds.

Variants:
    mediated   witness, CNOT A->B through M: the case the conjecture is about
    direct     witness, CNOT on the coupled pair A->M: the joint weight of an ordinary gate (Kalai's t)
    spam       no gates: preparation/readout diagnostics of A, M and B (not used in the fit)
    bell-*     one round on A=|+>, target=|0>, measured in ZZ and XX: proves the gate entangles (§5.1)
    bellp-*    the same in ZZ, XX, YY, XY, YX, with a barrier before M's measurement: fidelity with the closest
               (|00> + e^{i theta}|11>)/sqrt2, so a fixed phase the pair picks up while M is measured (on Tuna-9
               q1 gains +133 deg while q3 is measured) does not hide entanglement
    mediated-barrier
               the mediated witness with the same barrier between CX(M,B) and M's measurement, so the target's last
               gate runs before M is read (QI may otherwise run it after: the target then waits out the measurement
               in |0> or |1>, depending on the preparation). In a run that has it, it is the verdict's witness (the
               gate bellp-mediated certifies) and `mediated` is a control that blocks nothing
    mid-only   the same rounds with no CX: M is measured every round exactly as in mediated-barrier, A and B wait.
               With A=|0> and the target in an X eigenstate the two CX are logically idle (CX(A,M) does nothing,
               CX(M,B) only puts a phase on M), so M enters each measurement in the same state in both; what differs is
               the physical gates. A covariance here needs no gate at all, so it is not what the conjecture is about
    twirled    mediated-barrier with Pauli twirling. Each instance puts random Paulis on A, M and B before each CX
               cycle and their images through it after (the idle qubit gets the same Pauli twice), and a random
               Pauli on A and on B before M's measurement window, undone after it; the ideal circuit is unchanged.
               Averaged over instances every cycle acts as a Pauli channel, so the sign theorem (one_sided_faults,
               location_term) also covers coherent errors of the gates and of idling. The covariance is taken over
               the mixture of instances (_analyze_twirl); identical untwirled copies of mediated-barrier and spam
               run next to it (plan_twirl). The Paulis follow from the circuit's name
    probe      a twirled "-iz" instance (window_a="IZ") with A's window Pauli I -> X, Z -> Y and nothing else changed:
               A waits for each of M's measurements in |1>. With its instance it measures how B's error in M's window
               depends on A's state (probe.py, docs/kalai/run-7c.md); its Paulis follow from the instance's name
    fx-*       run 8 (docs/kalai/run-8.md, plan_factorial, factorial.py): untwirled copies, A=|0>, with or without
               CX(A,M), CX(M,B) (fx-gate*, fx-mid / fx-idle) and with M measured or A, M, B waiting as long instead (fx-*mid /
               fx-gate, fx-idle); fx-gate-mid is mediated-barrier. Setting.m_pattern, fixed per copy, gives M its state
               where it is not measured; where there is no CX, Setting.e_pattern gives B a fixed echo, X in rounds 2,
               4, 6. lam of the full round is split into idle, measurement, gates, together
    rx-*       run 9 (docs/kalai/run-9.md, plan_readout, readout.py): run 8's rounds without the CX, even k only, the
               window between the barriers varied: rx-idle (A, M, B wait; fx-idle), rx-hm (M read in X; fx-mid), rx-zm
               (M read in Z in the state its pattern gave it, no H), rx-zq<Q> (another qubit Q, left in |0>, read in Z
               while A, M and B wait at the barriers). Which part of reading a qubit gives A and B a joint flip
    rs-*       run 10 (docs/kalai/run-10.md, plan_mstate, mstate.py): run 9's rounds with M in one state in every round,
               waiting (rs-w0, rs-w1) or read in Z (rs-z0, rs-z1), in |0> or |1>: does reading M add the same joint
               part in both states
    rc-*       run 11 (docs/kalai/run-11.md, plan_mstate(clean=True), mclean.py): run 10's circuits, op for op; the
               verdict on the shots whose record of M equals its state at every reading (rc-z0, rc-z1)
    rd-*       run 12 (docs/kalai/run-12.md, plan_mstate(drop=True), mclean.py): the same circuits again, the verdict
               as in run 11, but a circuit of rd-z0 or rd-z1 with few clean shots is dropped with its copy in the
               other preparation instead of blocking the family

Preparations: all four (A in |0>,|1> x target in |+>,|->) by default; `preps` restricts both the circuits and the
analysis, e.g. to A=|0>, which cannot relax.

This package re-exports every name of its submodules. To patch a name (tests, scripts), patch it in the submodule
that uses it, e.g. qlab.fdnc.checks.bell_fidelity_any_phase or qlab.cli.run.make_target: assigning to the
package attribute, or to a constant another submodule imported by value, does not reach the code.
"""

from __future__ import annotations

# ruff: noqa: F401

from qlab.fdnc.analysis import (
    analyze,
    analyze_strings,
)
from qlab.fdnc.checks import (
    BARRIER_RATIO,
    BARRIER_REPLICATED_SIGMA,
    RAYLEIGH_975,
    _barrier_check,
    _flip_rate,
    _mid_only_check,
    _phase_bell_check,
    bell_fidelity_any_phase,
)
from qlab.fdnc.data import (
    _prep_key,
    bits_from_strings,
    load_run,
    pack,
    parse_preps,
    select_rounds,
    setting_from_name,
    unpack,
)
from qlab.fdnc.factorial import (
    CARRIED_SHARE,
    IDENTICAL,
    LABELS,
    PART_SIGMA,
    PARTS,
    _analyze_factorial,
    _echo_count,
    _given_record,
    _longest_run,
    _longest_run_iid,
    _record_design,
    _memory_one,
    _record_memory,
    _stuck_split,
    stuck_run,
)
from qlab.fdnc.fmt import (
    _down,
    _sigma,
    _up,
)
from qlab.fdnc.noise import (
    Noise,
    both_flip_mechanisms,
    location_term,
    one_sided_faults,
    simulate,
    single_fault_signature,
    to_stim,
)

from qlab.fdnc.probe import (
    MOVE_MAX,
    PROBE_MIN,
    ProbeReading,
    excess_windows,
    fit_chain,
    flipped,
    pairs_of,
    probe_reading,
    ratio_slope,
)
from qlab.fdnc.mclean import _analyze_mclean, clean_shots
from qlab.fdnc.mstate import _analyze_mstate, _verdict_mstate
from qlab.fdnc.readout import (
    BASE_LABELS,
    CONTRASTS,
    _analyze_readout,
    _between_lines,
    _run8_line,
    _verdict_readout,
)
from qlab.fdnc.schemas import (
    BELL_PHASE_BASES,
    COPIES_MIN,
    FACTORIAL,
    GATE_FILL,
    MEAS_CYCLES,
    MEASURE,
    MSTATE,
    MSTATE_CLEAN,
    MSTATE_DROP,
    READOUT_BASE,
    READOUT_Q,
    SIGNS,
    TWIRL_MIN,
    VARIANTS,
    WINDOWS_A,
    WITNESSES,
    Op,
    Setting,
    _image_through_cx,
    _paulis,
    build_ops,
    check_triple,
    circuit,
    plan,
    plan_factorial,
    plan_mstate,
    plan_readout,
    plan_twirl,
    transpile_options,
    width,
)
from qlab.fdnc.shape import (
    SHAPE_MODELS,
    growth_shape,
)
from qlab.fdnc.stats import (
    P_FLAG,
    T_DOF_MAX,
    Z95,
    Z95_ONE,
    Fit,
    Stats,
    _ibeta,
    _stats,
    _windowed_cov,
    _wls,
    _wls_poly,
    chi2_sf,
    satterthwaite,
    t_quantile,
    t_sf,
    t_sigma,
)
from qlab.fdnc.twirl import (
    DRIFT_RELEVANT,
    TWIRL_FAMILIES,
    Mixture,
    _analyze_twirl,
    _cell_zx,
    _family,
    _fit_fixed,
    _homogeneity,
    _lag,
    _mixture_curve,
    _mixture_point,
    _reading,
    _slope_coeffs,
    _slope_dof,
    _sums,
    _t_sig,
    _y,
)
from qlab.fdnc.witness import (
    Result,
    Variant,
    _bell_parity,
    _decayed,
    _lam_fit,
    _per_round,
    _variant,
    _zx,
)
