"""The argument parser."""

from __future__ import annotations

import argparse

from qlab import fdnc as F
from qlab import phone as P
from qlab import whisper as W
from qlab.cli.build import DEFAULT_WINDOW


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
    common.add_argument("--qi-batches", help="Quantum Inspire: comma-separated batch job ids of an interrupted run; "
                                             "finished circuits are fetched, missing ones submitted")
    common.add_argument("--draw", action="store_true", help="print the circuits before running")
    common.add_argument("--no-save", action="store_true",
                        help="do not write runs/*.json (only real-QPU runs are saved)")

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
    ph = sub.add_parser("phone", parents=[common],
                        help="Violaris's inter-branch message transfer (a Wigner's-friend 'Everett phone') with a "
                             "decoherence control")
    ph.add_argument("--layout", default=",".join(map(str, P.DEFAULT_LAYOUT)),
                    help="physical qubits for " + ",".join(P.ROLES) + " (default: Tuna-9 around q4)")
    ph.add_argument("--from-run", help="re-analyse a saved runs/*.json from its counts instead of running anything")
    la = sub.add_parser("ladder", parents=[common],
                        help="coherence ladder for the phone: GHZ coherence after each step of the protocol, with E "
                             "read in Z (docs/everett-ladder.md)")
    la.add_argument("--layout", default=",".join(map(str, P.DEFAULT_LAYOUT)),
                    help="physical qubits for " + ",".join(P.ROLES) + " (default: the phone's, Tuna-9 around q4)")
    la.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    ck = sub.add_parser("clock", parents=[common],
                        help="E's clock: E gets its H n cycles before step 3e's GHZ part; does the delay switch the "
                             "coherence on and off at E's own idle rate? (docs/everett-clock.md)")
    ck.add_argument("--layout", default=",".join(map(str, P.DEFAULT_LAYOUT)),
                    help="physical qubits for " + ",".join(P.ROLES) + " (default: the phone's, Tuna-9 around q4)")
    ck.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    li = sub.add_parser("listen", parents=[common],
                        help="quantum microphone: Tuna-9's per-shot noise (record 1: --replay; record 2: --rng, --repeat)")
    li.add_argument("--replay", action="store_true",
                    help="record 1: replay the archive's Bell programs (4-2-5) and the padded ZZ, check the "
                         "parallelogram, the padding and the archived notes (18 circuits x 131072 shots)")
    li.add_argument("--rng", action="store_true",
                    help="record 2: two random number generators on all nine qubits (H; H, wait 20 us, H), "
                         "8 circuits x 131072 shots: the decompiler's parts, von Neumann, min-entropy")
    li.add_argument("--repeat", action="store_true",
                    help="record 2: the archive's circuits whose rules the exploration found, and "
                         "bellp-direct-ZZ with a wait before the readout (4-2-5, 14 circuits x 131072 shots)")
    li.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    wh = sub.add_parser("whisper", parents=[common],
                        help="a message to qubits nobody touches, carried by measurement crosstalk (no --message: "
                             "the calibration)")
    wh.add_argument("--message", help="ASCII text to send, one circuit per bit; needs --decoder")
    wh.add_argument("--decoder", help="decoder angle per receiver from the calibration, e.g. 1:120.5,6:-31")
    wh.add_argument("--controls", action="store_true",
                    help="step 3: the chip's hearing map, a whisper to the past, a whisper through entanglement")
    wh.add_argument("--pair", action="store_true",
                    help="step 3b: does measuring q3 leave q6 elsewhere than measuring q5 does (160 circuits, batches of 4)")
    wh.add_argument("--pause", action="store_true",
                    help="step 5: does a measurement of q3 turn the receivers, or only the 800 ns it takes (wait on every "
                         "qubit instead; 128 circuits, batches of 4)")
    wh.add_argument("--idle", action="store_true",
                    help="step 6: the receivers' idle frequency from pauses of 100 ... 800 ns (step 5's pauses leave it "
                         "known only up to multiples of 1.25 MHz; 128 circuits, batches of 4)")
    wh.add_argument("--pause-k", action="store_true",
                    help="step 5, second run (descriptive): do the turns of two and three measurements of q3 in a row "
                         "add up (64 circuits, batches of 4)")
    wh.add_argument("--beacon", choices=W.BEACON_KINDS,
                    help="step 4: listen before the time --at, send that time at that time, listen after; "
                         "needs --at and --decoder (near vs none)")
    wh.add_argument("--at", help="the beacon's time, UTC, e.g. 2026-12-11T02:00:00Z")
    wh.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    f = sub.add_parser("fdnc", parents=[common],
                       help="Kalai's conjecture: joint noise on a pair entangled only through a mediator")
    f.add_argument("--triple", default="0,1,3", help="A,M,B physical qubits: A-M, M-B coupled, A-B not (default 0,1,3)")
    f.add_argument("--rounds", default="1,2,4", help="numbers of CNOT rounds k (default 1,2,4; k=0 always runs)")
    f.add_argument("--window", type=int, default=None,
                   help=f"shots per covariance window, >= 2 (drift guard); default {DEFAULT_WINDOW}, "
                        "or the run's own with --from-run")
    f.add_argument("--stim", action="store_true", help="run the stim noise model locally instead of --target")
    f.add_argument("--from-run", help="re-analyse a saved runs/*.json instead of running anything")
    f.add_argument("--use-rounds", help="--from-run: use only these k of the witness, e.g. 1,2")
    f.add_argument("--write-metrics", action="store_true", help="--from-run: store the metrics in the run file")
    f.add_argument("--shape", action="store_true",
                   help="--from-run: also print how y_k grows with k for each witness whose target is B, k=0 from "
                        "the spam circuits: line vs k^2 and the next-shot slope (exploratory, not in the metrics)")
    f.add_argument("--preps", help="witness preparations, e.g. 0+,0- (A=|0> only); default all four. With "
                                   "--from-run: analyse only these (a choice made at re-analysis is noted)")
    f.add_argument("--phase-robust-bell", action="store_true",
                   help="entanglement check in ZZ, XX, YY, XY, YX with a barrier before M's measurement: "
                        "fidelity with the closest (|00>+e^(i theta)|11>)/sqrt2, robust to a fixed phase")
    f.add_argument("--mid-barrier", action="store_true",
                   help="needs --phase-robust-bell: the mediated witness also with a barrier before M's measurement "
                        "(B's last gate then runs before M is read); that one is the verdict's witness, the one "
                        "without the barrier a control, and the barrier check compares them; no direct gate")
    f.add_argument("--mid-only", action="store_true",
                   help="needs --phase-robust-bell and A=|0> preparations (--preps 0+,0-): the mediated witness with the barrier (the verdict's) and the same "
                        "rounds with no CX, M measured only; the measurement-only line reads the latter, the gate "
                        "check compares the two; no direct gate")
    f.add_argument("--twirl", type=int, default=0, metavar="N",
                   help="needs --phase-robust-bell: the verdict's witness is the mediated one with the barrier, "
                        f"Pauli-twirled in N random instances per k and preparation (N >= {F.TWIRL_MIN}), analysed as "
                        "their mixture; identical untwirled copies run next to it; no direct gate")
    f.add_argument("--copies", type=int, default=None, metavar="M",
                   help=f"--twirl: untwirled copies of the witness and of the no-gate circuits per cell (default 16, "
                        f">= {F.COPIES_MIN}): drift between circuits and the untwirled reading")
    f.add_argument("--twirl-window-a", choices=F.WINDOWS_A, default="IXYZ",
                   help="--twirl: the Paulis A may get in M's measurement window; IZ keeps A in its prepared state "
                        "there, as in the untwirled copies (docs/kalai/run-7b-iz.md)")
    f.add_argument("--probe", type=int, default=None, metavar="N",
                   help="--twirl with --twirl-window-a IZ: probes of N twirled instances per k in --probe-rounds and "
                        "preparation, A's window Pauli flipped (A waits for M's measurement in |1>): how B's error "
                        "depends on A's state (docs/kalai/run-7c.md)")
    f.add_argument("--probe-rounds", help="--probe: the k of the probes, e.g. 4")
    f.add_argument("--factorial", type=int, default=0, metavar="N",
                   help="run 8 (docs/kalai/run-8.md), needs --phase-robust-bell and --preps 0+,0-: N untwirled copies "
                        f"per k and preparation (>= {F.COPIES_MIN}) of four families: with or without CX(A,M), "
                        "CX(M,B), and with M measured or A, M, B waiting as long; lam of the full round split into idle, "
                        "measurement, gates and together")
    f.add_argument("--reading", type=int, default=0, metavar="N",
                   help="run 9 (docs/kalai/run-9.md), needs --preps 0+,0- and even --rounds: N untwirled copies per k "
                        f"and preparation (>= {F.COPIES_MIN}, a multiple of 2^(k-1)) of run 8's rounds without the CX, "
                        "the window between the barriers varied: A, M and B wait; M read in X; M read in Z; each "
                        "--reading-qubits qubit read in Z")
    f.add_argument("--reading-qubits", default="", metavar="Q,...",
                   help="--reading: other qubits, not A, M or B, to read in Z, one family each, e.g. 7,3")
    f.add_argument("--m-state", type=int, default=0, metavar="N",
                   help="run 10 (docs/kalai/run-10.md), needs --preps 0+,0- and even --rounds: N identical copies per k "
                        f"and preparation (>= {F.COPIES_MIN}) of run 9's rounds with M in |0> or in |1> in every round, "
                        "waiting or read in Z")
    f.add_argument("--clean-record", action="store_true",
                   help="run 11 (docs/kalai/run-11.md), with --m-state: the same circuits named rc-*, the verdict on the "
                        "shots whose record of M equals its state at every reading")
    f.add_argument("--clean-drop", action="store_true",
                   help="run 12 (docs/kalai/run-12.md), with --m-state: the same circuits named rd-*, the verdict "
                        "as in run 11, but a circuit with few clean shots is dropped with its pair instead of "
                        "blocking its family")
    for name, default, text in (("p2", 0.06, "two-qubit depolarizing per CX"), ("p1", 0.001, "per 1q gate"),
                                ("readout", 0.05, "readout flip"), ("prep", 0.01, "preparation/reset flip"),
                                ("idle", 0.02, "idle depolarizing during the mid-circuit measurement"),
                                ("joint", 0.0, "Kalai's joint depolarizing weight per round")):
        f.add_argument(f"--{name}", type=float, default=default, help=f"--stim: {text} (default {default})")
    return p
