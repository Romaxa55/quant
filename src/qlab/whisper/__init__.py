"""Whisper: a message to qubits nobody touches, carried by Tuna-9's measurement crosstalk.

On Tuna-9, measuring q3 mid-circuit turns its neighbour q1 about Z by about +133 deg with almost no loss of coherence,
and q6 by about -35 deg (probes QI 978590-978593, 2026-12-06). Here that side effect is the channel. The receivers q1
and q6 start in |+>; then the sender measures either q3 (bit 1: the receivers' common neighbour) or q5 (bit 0: next to
neither receiver); then the receivers are read. No gate acts on a receiver between its preparation and its readout
rotation, and both bits take the same time: they differ only in which qubit is measured.

calibration: for each sender (none, near = q3, far = q5) the receivers in X and in Y, giving each receiver's Bloch
vector r e^(i a) after that sender.
decoder: for each receiver the basis beta = arg(r_near e^(i a_near) - r_far e^(i a_far)), the direction that separates
the two bits best; outcome 0 there (eigenvalue +1) reads as bit 1. Expected error per shot 1/2 - |difference| / 4.
message: one circuit per bit, the receivers read in their decoder bases; every shot is one transmission of that bit.

This package re-exports every name of its submodules. To patch a name (tests, scripts), patch it in the submodule
that uses it, e.g. qlab.fdnc.checks.bell_fidelity_any_phase or qlab.cli.run.make_target: assigning to the
package attribute, or to a constant another submodule imported by value, does not reach the code.
"""

from __future__ import annotations

# ruff: noqa: F401

from qlab.whisper.beacon import (
    BEACON_BITS,
    BEACON_DECODER,
    BEACON_KINDS,
    BEACON_MARGIN_S,
    BEACON_ORDER,
    BEACON_T,
    LOUD,
    _detrend,
    _mean_var,
    _two_groups,
    analyze_beacon,
    beacon_plan,
    bits_time,
    time_bits,
    utc,
)
from qlab.whisper.controls import (
    ALL,
    BASES3,
    BELL_FAR_END,
    BELL_HELPER,
    CONTROL_SIGMA,
    CONTROLS_BATCH,
    DRIFT_DEG,
    MAP_ROWS,
    PAST_MIN,
    PAST_NORM,
    PAST_SENDERS,
    SPECIFIC_DEG,
    _basis,
    analyze_controls,
    controls_plan,
    entangled_circuit,
    hearing_circuit,
    past_circuit,
)
from qlab.whisper.core import (
    CAL_BASES,
    CHANNEL_SIGMA,
    FAR,
    NEAR,
    RECEIVERS,
    SENDERS,
    WIDTH,
    Vector,
    _bit,
    _expectation,
    analyze_calibration,
    analyze_message,
    calibration,
    calibration_plan,
    check_layout,
    circuit,
    decoder,
    from_bits,
    message_plan,
    p0,
    to_bits,
)

from qlab.whisper.helpers import (
    _bitk,
    _circ_median,
    _exp,
    _pause_mean,
    _wrap,
)
from qlab.whisper.idle import (
    IDLE_ALIAS_KHZ,
    IDLE_CYCLES,
    IDLE_LONGEST,
    IDLE_REPEATS,
    IDLE_RULES,
    IDLE_SHOTS,
    IDLE_STEP5_800,
    IDLE_STEP5_PHI0,
    STEP5_K,
    _idle_variant,
    _idle_vector,
    _line,
    analyze_idle,
    idle_batch_warning,
    idle_batches,
    idle_circuit,
    idle_meta,
    idle_plan,
    idle_verdict,
)
from qlab.whisper.pair import (
    PAIR_ALIGN_DEG,
    PAIR_BATCHES,
    PAIR_HELLO_P0,
    PAIR_LENGTH,
    PAIR_PREDICT,
    PAIR_SETS,
    PAIR_SIGMA,
    _offset,
    analyze_pair,
    pair_plan,
    pair_set,
)
from qlab.whisper.pause import (
    PAUSE_CLBITS,
    PAUSE_CYCLES,
    PAUSE_GAP,
    PAUSE_K_PAIRS,
    PAUSE_K_REPEATS,
    PAUSE_MEAS,
    PAUSE_PAIRS,
    PAUSE_REPEATS,
    PAUSE_RULES,
    PAUSE_SENDER,
    PAUSE_SHOTS,
    PAUSE_VARIANTS,
    _pause_design,
    _pause_pairs,
    _pause_table,
    _pause_vector,
    analyze_pause,
    analyze_pause_k,
    pause_batch_warning,
    pause_batches,
    pause_circuit,
    pause_meta,
    pause_plan,
    pause_verdict,
)
