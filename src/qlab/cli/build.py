"""From command-line arguments to an experiment: --window, comma lists, --at, --decoder."""

from __future__ import annotations

from datetime import datetime

from qlab import experiments as X
from qlab import fdnc as F
from qlab import listen as L
from qlab import mic2 as M
from qlab import phone as P
from qlab import whisper as W

DEFAULT_WINDOW = 4096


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
        case "phone":
            return X.phone(tuple(_ints(args.layout, len(P.ROLES))))
        case "ladder":
            return X.ladder(tuple(_ints(args.layout, len(P.ROLES))))
        case "clock":
            return X.clock(tuple(_ints(args.layout, len(P.ROLES))))
        case "listen":
            picked = [flag for flag in ("replay", "rng", "repeat") if getattr(args, flag)]
            if len(picked) != 1:
                raise ValueError("pick one record: --replay (record 1), --rng or --repeat (record 2); the y/z readouts "
                                 "of the first record 2 plan are withdrawn (docs/noise/microphone.md, "
                                 "'Квантовый микрофон')")
            want = L.REPLAY_SHOTS if args.replay else M.SHOTS
            if args.shots and args.shots != want:
                raise ValueError(f"this record's rules are written for {want} shots per circuit: run it with that "
                                 f"many, not {args.shots}")
            return {"replay": X.listen_replay, "rng": X.listen_rng, "repeat": X.listen_repeat}[picked[0]]()
        case "whisper":
            runs = (args.message, args.controls, args.beacon, args.pair, args.pause, args.pause_k, args.idle)
            if sum(map(bool, runs)) > 1:
                raise ValueError("--message, --controls, --pair, --pause, --pause-k, --idle and --beacon are runs of "
                                 "their own: give one of them")
            if args.decoder and not (args.message or args.beacon):
                raise ValueError("--decoder goes with --message or --beacon; without them whisper runs the calibration")
            if bool(args.at) != bool(args.beacon):
                raise ValueError("--beacon needs --at (the time it carries, e.g. 2026-12-11T02:00:00Z) and --at needs "
                                 "--beacon")
            if args.controls:
                return X.whisper_controls()
            if args.pair:
                return X.whisper_pair()
            if args.idle:
                if args.shots and args.shots != W.IDLE_SHOTS:
                    raise ValueError(f"step 6's plan fixes {W.IDLE_SHOTS} shots per circuit, not {args.shots}")
                return X.whisper_idle()
            if args.pause or args.pause_k:
                if args.shots and args.shots != W.PAUSE_SHOTS:
                    raise ValueError(f"step 5's plan fixes {W.PAUSE_SHOTS} shots per circuit, not {args.shots}")
                return X.whisper_pause(k=args.pause_k)
            if args.beacon:
                if not args.decoder:
                    raise ValueError("--beacon needs --decoder (near vs none, from the calibration)")
                return X.whisper_beacon(args.beacon, _utc_seconds(args.at), _decoder(args.decoder))
            return X.whisper(args.message, _decoder(args.decoder) if args.decoder else None)
        case "fdnc":
            if args.copies is not None and not args.twirl:
                raise ValueError("--copies goes with --twirl (--factorial N sets its own copies)")
            return X.fdnc(_ints(args.triple, 3), _ints(args.rounds), _window(args), _preps(args),
                          args.phase_robust_bell, args.mid_barrier, args.mid_only, args.twirl or 0,
                          16 if args.copies is None else args.copies, args.twirl_window_a, args.probe or 0,
                          tuple(_ints(args.probe_rounds)) if args.probe_rounds else (), args.factorial or 0,
                          args.reading or 0, tuple(_ints(args.reading_qubits)) if args.reading_qubits else (),
                          args.m_state or 0, bool(args.clean_record), bool(getattr(args, "clean_drop", False)))
    raise SystemExit(f"unknown experiment {args.experiment}")


def _window(args, default: int = DEFAULT_WINDOW) -> int:
    return args.window if args.window is not None else default


def _ints(text: str, n: int | None = None) -> list[int]:
    try:
        vals = [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"expected comma-separated integers, got {text!r}") from None
    if n is not None and len(vals) != n:
        raise ValueError(f"expected {n} comma-separated integers, got {text!r}")
    return vals


def _preps(args) -> tuple[tuple[int, int], ...]:
    return F.parse_preps(args.preps) if getattr(args, "preps", None) else F.SIGNS


def _utc_seconds(text: str) -> int:
    from datetime import timezone

    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"--at {text!r} needs a time zone, e.g. 2026-12-11T02:00:00Z")
    if t.microsecond:
        raise ValueError("--at is whole seconds")
    return int(t.astimezone(timezone.utc).timestamp())


def _decoder(text: str) -> dict[int, float]:
    """'1:120.5,6:-31' -> {1: 120.5, 6: -31.0}: decoder angle in degrees per receiver qubit."""
    out = {}
    for part in text.split(","):
        q, _, a = part.partition(":")
        if not a:
            raise ValueError(f"--decoder {text!r}: expected qubit:degrees pairs, e.g. 1:120.5,6:-31")
        out[int(q)] = float(a)
    return out
