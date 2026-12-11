"""Quantum microphone, record 2: the decompiler's rules on fresh data, fixed before the run.

Plan, predictions and result: docs/noise/microphone-2.md. The decompiler (qlab.decompile) predicts each bit of a shot
stream from a bias, the earlier bits of the same shot (chain), the 1-3 previous shots (memory), a causal running mean
(drift) and up to three spectral lines (tones). It is fitted on the first half of a stream and scored on the second;
a part counts if leaving it out costs at least RULE_BITS bits there. Two runs:

listen-rng: all nine qubits pinned, RNG_COPIES copies of each generator, alternating.
  rng-h     H on every qubit, read every qubit: a quantum random number generator
  rng-wait  H, a wait of RNG_WAIT cycles (20 us) on every qubit, H, read: the outcome now depends on the phase each
            qubit gained during the wait, so the noise in its frequency decides the coin
  rules: per qubit the share of ones (z against 1/2); per qubit and part FOUND if it counts in at least FOUND_MIN
  copies, SOMETIMES in fewer, NOT FOUND in none; the raw bits are no key as they are if a share is off by BIAS_Z or
  more or a part is found or seen sometimes; von Neumann's extractor per qubit (shots 2i, 2i+1), then on its output
  the same parts, the share of ones (MONOBIT_Z) and the qubits against each other on common pairs (CROSS_Z); rng-wait
  against rng-h: more, the same or fewer (qubit, part) with structure in time (memory, drift, tones).
listen-repeat: the triple 4-2-5 pinned as in the fdnc runs.
  REPEATS  the archive's circuits whose rules the exploration found (docs/noise/decompile.md), the same cQASM,
           REPEAT_COPIES copies: CONFIRMED if the rule's part counts in every copy (with the archive's sign where it
           has one), OPPOSITE if it counts in every copy with the other sign, NOT CONFIRMED if it counts in none,
           MIXED otherwise
  notes    bellp-direct-ZZ and the same with a wait of WAITS cycles on the three qubits before the readout: does a
           pause without pulses move the note, as the X pulses of record 1 did (docs/noise/microphone.md)?
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qlab import decompile as D
from qlab import fdnc as F
from qlab import listen as L

SHOTS = 131072
MIN_SHOTS = 8192  # the analysis refuses shorter streams (the CLI submits SHOTS)
WIDTH = 9
RNG_COPIES = 4
RNG_WAIT = 1000  # cycles of 20 ns (Quantum Inspire's documentation; whisper step 6 saw the turn grow with the wait)
RNG_KINDS = ("rng-h", "rng-wait")
FOUND_MIN = 3  # of RNG_COPIES copies
BIAS_Z = 5.0
MONOBIT_Z = 4.0
CROSS_Z = 4.5
VN_MIN = 1024  # fewer output bits than this on a qubit in a copy: von Neumann cannot be tested there
TEMPORAL = ("memory", "drift", "tones")  # structure in time: what the two generators are compared on
REPEAT_TRIPLE = (4, 2, 5)
REPEAT_COPIES = 2
NOTE_BASE = "fdnc-bellp-direct-ZZ"
NOTE_BIT = 0  # q4: the bit of bellp-direct-ZZ whose note record 1 and the archive followed
WAITS = (5, 10, 15)  # cycles of 20 ns before the readout
NOTE_ROUNDS = ((0, 5), (10, 15))  # the note circuits in round 1 and round 2 (0: the base)
CYCLE_NS = 20


def rules() -> dict:
    """The thresholds the verdicts use: kept in the run file, so a re-analysis with other rules is refused."""
    return {"rule_bits": D.RULE_BITS, "min_var": D.MIN_VAR, "lags": D.LAGS, "drift_alpha": D.DRIFT_ALPHA,
            "tone_line_p": D.LINE_P, "max_tones": D.MAX_TONES, "tone_min": D.TONE_MIN, "lockin": D.LOCKIN,
            "found_min": FOUND_MIN, "bias_z": BIAS_Z, "monobit_z": MONOBIT_Z, "cross_z": CROSS_Z, "vn_min": VN_MIN,
            "note_bit": NOTE_BIT, "note_line_p": L.LINE_P, "note_bins": L.NOTE_BINS, "drift_band": L.DRIFT_BAND}


@dataclass(frozen=True)
class Rule:
    setting: F.Setting
    bit: int
    part: str
    sign: int  # the archive's sign: chain, P(1) when bit 0 is 1 minus when it is 0; memory, the lag-1 correlation
    #            beyond the running mean; 0: the part has no sign (drift)
    archive: str

    @property
    def name(self) -> str:
        return self.setting.name


REPEATS = (
    Rule(F.Setting("spam", 0, 1, 0), 1, "chain", -1,
         "Dec 6: -13.5 and -12.4 points, 170 and 122 bits of 32768"),
    Rule(F.Setting("direct", 1, 1, 0), 1, "chain", -1,
         "Dec 6: -15.9 and -15.1 points, 349 and 264 bits of 32768"),
    Rule(F.Setting("spam", 0, 0, 1), 1, "drift", 0,
         "Dec 6: 449, -20 and 1244 bits (of 32768, 32768, 65536); Dec 9 and 10, q2 nearly fixed and predicted only "
         "when named: 210 and -435 bits of 65536"),
    Rule(F.Setting("direct", 4, 0, 1), 1, "drift", 0,
         "Dec 6: 1491, 1208 and 2478 bits (of 32768, 32768, 65536)"),
    Rule(F.Setting("mid-only", 8, 0, 1), 9, "memory", 1,
         "Dec 10: lag-1 correlation +0.189, 3418 bits of 65536"),
)


# ---- circuits ----

def rng_circuit(wait: int, name: str) -> QuantumCircuit:
    """H on every qubit; with a wait: H, barrier, wait on every qubit, barrier, H; then every qubit read (bit j = qj)."""
    qc = QuantumCircuit(WIDTH, WIDTH, name=name)
    qc.h(range(WIDTH))
    if wait:
        qc.barrier()
        qc.delay(wait, list(range(WIDTH)), unit="dt")
        qc.barrier()
        qc.h(range(WIDTH))
    qc.measure(range(WIDTH), range(WIDTH))
    return qc


def rng_plan() -> list[QuantumCircuit]:
    """The two generators alternating, RNG_COPIES copies of each: listen-rng-h-1, listen-rng-wait-1, ..."""
    return [rng_circuit(RNG_WAIT if kind == "rng-wait" else 0, f"listen-{kind}-{c}")
            for c in range(1, RNG_COPIES + 1) for kind in RNG_KINDS]


def waited(cycles: int) -> QuantumCircuit:
    """bellp-direct-ZZ with a wait on A, M and B between barriers before the readout: record 1's pads, no pulses."""
    a, m, b = REPEAT_TRIPLE
    qc = QuantumCircuit(QuantumRegister(max(REPEAT_TRIPLE) + 1, "q"), ClassicalRegister(2, "c"),
                        name=f"{NOTE_BASE}-wait{cycles}")
    qc.h(a)
    qc.barrier(a, m, b)
    qc.cx(a, m)
    qc.barrier(a, m, b)
    qc.delay(cycles, [a, m, b], unit="dt")
    qc.barrier(a, m, b)
    qc.measure(a, 0)
    qc.measure(m, 1)
    return qc


def repeat_plan() -> list[QuantumCircuit]:
    """Round c: every REPEATS circuit (the archive's cQASM), then that round's note circuits; listen-repeat-c-<name>."""
    out = []
    for c, notes in enumerate(NOTE_ROUNDS[:REPEAT_COPIES], start=1):
        batch = [F.circuit(r.setting, REPEAT_TRIPLE) for r in REPEATS]
        for qc, r in zip(batch, REPEATS, strict=True):
            qc.name = r.name
        for w in notes:
            if w:
                batch.append(waited(w))
            else:
                base = F.circuit(F.Setting("bellp-direct", 1, basis="ZZ"), REPEAT_TRIPLE)
                base.name = NOTE_BASE
                batch.append(base)
        for qc in batch:
            qc.name = f"listen-repeat-{c}-{qc.name}"
            out.append(qc)
    return out


def _key(name: str) -> str:
    """listen-repeat-1-fdnc-spam-k0-1+ -> fdnc-spam-k0-1+; listen-rng-wait-3 -> rng-wait."""
    if name.startswith("listen-repeat-"):
        return name.split("-", 3)[3]
    return name[len("listen-"):].rsplit("-", 1)[0]


def _groups(plan: Sequence[QuantumCircuit], shots: Sequence[np.ndarray]) -> tuple[dict[str, list[np.ndarray]], int]:
    if len(shots) != len(plan):
        raise ValueError(f"expected {len(plan)} circuits, got {len(shots)}")
    for qc, s in zip(plan, shots, strict=True):
        if s.ndim != 2 or s.shape[1] != qc.num_clbits:
            raise ValueError(f"{qc.name}: expected shots x {qc.num_clbits} bits, got shape {s.shape}")
    n = min(int(s.shape[0]) for s in shots)
    if n < MIN_SHOTS:
        raise ValueError(f"at least {MIN_SHOTS} shots per circuit are needed, this run has {n}")
    groups: dict[str, list[np.ndarray]] = {}
    for qc, s in zip(plan, shots, strict=True):
        groups.setdefault(_key(qc.name), []).append(s[:n])
    return groups, n


# ---- the generators ----

def _count_verdict(k: int) -> str:
    return "FOUND" if k >= FOUND_MIN else ("SOMETIMES" if k else "NOT FOUND")


def _rng_kind(kind: str, streams: list[np.ndarray]) -> tuple[list[str], dict]:
    out: list[str] = []
    big_n = sum(s.shape[0] for s in streams)
    pooled = np.concatenate(streams)
    p1 = pooled.mean(axis=0)
    z = (p1 - 0.5) / math.sqrt(0.25 / big_n)
    hmin = [max(0.0, -math.log2(max(p, 1 - p))) for p in p1]
    words = pooled.astype(np.int64) @ (1 << np.arange(WIDTH))
    wc = np.bincount(words, minlength=1 << WIDTH)
    top = int(np.argmax(wc))
    h_word = max(0.0, -math.log2(wc[top] / big_n))
    top_s = "".join("1" if top >> j & 1 else "0" for j in range(WIDTH))
    out.append(f"  share of ones over {len(streams)} x {streams[0].shape[0]} shots (z against 1/2; min-entropy per bit):")
    out.append("    " + ", ".join(f"q{j} {p1[j]:.4f} ({z[j]:+.1f}; {hmin[j]:.3f})" for j in range(WIDTH)))
    below = int(np.sum((p1 < 0.5) & (np.abs(z) >= BIAS_Z)))
    out.append(f"    below 1/2 by {BIAS_Z:g} sigma or more: {below} of {WIDTH} qubits; the most frequent nine-bit word "
               f"(q0 first) {top_s}, {wc[top]} of {big_n}: min-entropy {h_word:.3f} bits per word of {WIDTH}")

    # raw bits: the decompiler per copy, every qubit predicted
    found: dict[tuple[int, str], list[float]] = {}
    best: dict[tuple[int, str], tuple[float, str]] = {}
    for s in streams:
        r = D.decompile(s, targets=range(WIDTH))
        if r is None:
            continue
        for j, b in r["bits"].items():
            for part, g in D.gains(b).items():
                found.setdefault((j, part), []).append(g)
                if g >= D.RULE_BITS and g > best.get((j, part), (-math.inf, ""))[0]:
                    best[(j, part)] = (g, D.describe(part, j, b, r["tones"][j]))
    counts = {key: sum(g >= D.RULE_BITS for g in gs) for key, gs in found.items()}
    seen = sorted((key for key, k in counts.items() if k), key=lambda key: (-counts[key], key))
    out.append(f"  raw bits, parts that save at least {D.RULE_BITS} bits on the held-out half (copies of "
               f"{len(streams)}; FOUND in {FOUND_MIN} or more):")
    for key in seen:
        j, part = key
        g, what = best[key]
        out.append(f"    q{j} {part}: {_count_verdict(counts[key])} ({counts[key]} of {len(found[key])}); strongest: "
                   f"{what}, {g:.0f} bits of {streams[0].shape[0] - streams[0].shape[0] // 2}")
    if not seen:
        out.append("    none")
    off = [j for j in range(WIDTH) if abs(z[j]) >= BIAS_Z]
    if off or seen:
        why = []
        if off:
            why.append("the share of ones is off on " + ", ".join(f"q{j}" for j in off))
        if seen:
            why.append(f"{len(seen)} (qubit, part) beyond the share: " + ", ".join(f"q{j} {p}" for j, p in seen))
        raw_verdict = "NOT A KEY AS IT IS: " + "; ".join(why)
    else:
        raw_verdict = "NOTHING FOUND in the raw bits by these tests (which is no proof of randomness)"
    out.append(f"  raw verdict: {raw_verdict}")

    # von Neumann per qubit
    vn_parts: list[str] = []
    mono: list[tuple[int, int, float, int]] = []
    cross: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
    vn_bits: dict[int, list[np.ndarray]] = {j: [] for j in range(WIDTH)}
    vn_mem: dict[int, list[float]] = {j: [] for j in range(WIDTH)}
    short: list[tuple[int, int, int]] = []  # (copy, qubit, output bits) below VN_MIN
    for c, s in enumerate(streams, start=1):
        outs = {}
        for j in range(WIDTH):
            bits, idx = D.von_neumann(s[:, j])
            outs[j] = (bits, idx)
            vn_bits[j].append(bits)
            if bits.size < VN_MIN:
                short.append((c, j, int(bits.size)))
                continue
            mono.append((c, j, (bits.mean() - 0.5) / math.sqrt(0.25 / bits.size), bits.size))
            r = D.decompile(bits[:, None], targets=[0])
            if r is not None and 0 in r["bits"]:
                b = r["bits"][0]
                vn_mem[j].append(b["mem"])
                for part, g in D.gains(b).items():
                    if g >= D.RULE_BITS:
                        vn_parts.append(f"copy {c} q{j} {part}: {D.describe(part, j, b, r['tones'][0])}, {g:.0f} bits")
        for j in range(WIDTH):
            for k in range(j + 1, WIDTH):
                (bj, ij), (bk, ik) = outs[j], outs[k]
                _, a_i, b_i = np.intersect1d(ij, ik, assume_unique=True, return_indices=True)
                if a_i.size > 2 and 0 < bj[a_i].mean() < 1 and 0 < bk[b_i].mean() < 1:
                    phi = float(np.corrcoef(bj[a_i].astype(float), bk[b_i].astype(float))[0, 1])
                    cross.setdefault((j, k), []).append((phi, phi * math.sqrt(a_i.size), int(a_i.size)))
    pooled_mono = []
    for j in range(WIDTH):
        allb = np.concatenate([b for b in vn_bits[j] if b.size >= VN_MIN] or [np.zeros(0, bool)])
        pooled_mono.append((j, (allb.mean() - 0.5) / math.sqrt(0.25 / allb.size) if allb.size else math.nan,
                            int(allb.size)))
    bad_mono = [m for m in mono if abs(m[2]) >= MONOBIT_Z] + [(0, j, zz, nn) for j, zz, nn in pooled_mono
                                                              if nn and abs(zz) >= MONOBIT_Z]
    bad_cross = [(j, k, phi, zz, nn) for (j, k), rows in cross.items() for phi, zz, nn in rows if abs(zz) >= CROSS_Z]
    worst = max(((j, k, phi, zz, nn) for (j, k), rows in cross.items() for phi, zz, nn in rows),
                key=lambda t: abs(t[3]), default=None)
    kept = sum(m[3] for m in mono) / max(1, len(streams))
    out.append(f"  von Neumann per qubit (shots 2i, 2i+1): about {kept / WIDTH:.0f} output bits per qubit and copy")
    out.append("    share of ones, all copies (z): " + ", ".join(f"q{j} {zz:+.1f}" for j, zz, _ in pooled_mono))
    if worst:
        j, k, phi, zz, nn = worst
        out.append(f"    qubits against each other on common pairs: strongest q{j}-q{k} phi {phi:+.4f} (z {zz:+.1f}, "
                   f"{nn} pairs)")
    for line in vn_parts:
        out.append(f"    part left: {line}")
    if vn_parts or bad_mono or bad_cross:
        why = []
        if vn_parts:
            why.append(f"{len(vn_parts)} parts at {D.RULE_BITS} bits or more")
        if bad_mono:
            why.append(f"{len(bad_mono)} shares of ones off by {MONOBIT_Z:g} sigma ("
                       + ", ".join(f"q{j}" + (f" copy {c}" if c else " all copies") for c, j, _, _ in bad_mono) + ")")
        if bad_cross:
            why.append(f"{len(bad_cross)} qubit pairs related at {CROSS_Z:g} sigma ("
                       + ", ".join(f"q{j}-q{k}" for j, k, _, _, _ in bad_cross[:6]) + ")")
        vn_verdict = "STRUCTURE LEFT AFTER VON NEUMANN: " + "; ".join(why)
    elif short:
        vn_verdict = (f"CANNOT be tested: fewer than {VN_MIN} output bits on "
                      + ", ".join(f"q{j} copy {c} ({nb})" for c, j, nb in short))
    else:
        vn_verdict = "VON NEUMANN PASSES these tests (no part, no share off, no pair related)"
    out.append(f"  von Neumann verdict: {vn_verdict}")
    mem_q = sorted({j for (j, part), k in counts.items() if part == "memory" and k})
    if mem_q:
        out.append("    where the raw bits remember (descriptive): lag-1 correlation of the von Neumann output beyond its "
                   "running mean, per copy: " + "; ".join(f"q{j} " + ", ".join(f"{m:+.3f}" for m in vn_mem[j])
                                                          for j in mem_q))
    real, shuf = D.compress_check([(kind, s) for s in streams])
    out.append(f"  lzma (descriptive): {real:.4f} bits/shot as recorded, {shuf:.4f} shuffled ({WIDTH} raw)")
    temporal = sorted(key for key in seen if key[1] in TEMPORAL)
    metrics = {
        "share": [float(p) for p in p1], "z": [float(v) for v in z], "hmin_bit": hmin,
        "top_word": top_s, "top_count": int(wc[top]), "hmin_word": h_word, "shots": big_n,
        "parts": {f"q{j} {p}": {"copies": counts[(j, p)], "verdict": _count_verdict(counts[(j, p)]),
                                "gains": found[(j, p)]} for j, p in seen},
        "raw_key": not (off or seen), "raw_verdict": raw_verdict,
        "vn": {"pass": not (vn_parts or bad_mono or bad_cross or short), "verdict": vn_verdict, "parts": vn_parts,
               "short": [list(t) for t in short],
               "share_z": {f"q{j}": zz for j, zz, _ in pooled_mono},
               "worst_pair": list(worst[:2]) + [worst[2], worst[3]] if worst else None,
               "memory_where_raw_remembers": {f"q{j}": vn_mem[j] for j in mem_q}},
        "temporal": [f"q{j} {p}" for j, p in temporal], "lzma": [real, shuf],
    }
    return out, metrics


def analyze_rng(shots: Sequence[np.ndarray]) -> tuple[list[str], dict]:
    """shots in the order of rng_plan(): bool arrays [shots, 9], column j = qubit j."""
    groups, n = _groups(rng_plan(), shots)
    lines = [f"Two generators on all nine qubits, {RNG_COPIES} copies x {n} shots each: rng-h (H, read) and rng-wait "
             f"(H, wait {RNG_WAIT} cycles = {RNG_WAIT * CYCLE_NS / 1000:g} us, H, read)"]
    metrics: dict = {}
    for kind in RNG_KINDS:
        lines.append(f"{kind}:")
        part, metrics[kind] = _rng_kind(kind, groups[kind])
        lines += part
    a, b = len(metrics["rng-wait"]["temporal"]), len(metrics["rng-h"]["temporal"])
    cmp = "MORE" if a > b else ("FEWER" if a < b else "THE SAME")
    lines.append(f"rng-wait against rng-h, (qubit, part) with structure in time ({', '.join(TEMPORAL)}) found or seen "
                 f"sometimes: {cmp} ({a} against {b})")
    split = {kind: {"memory and drift": sum(p in ("memory", "drift") for p in (t.split()[1] for t in metrics[kind]["temporal"])),
                    "tones": sum(t.endswith(" tones") for t in metrics[kind]["temporal"])} for kind in RNG_KINDS}
    lines.append("  descriptive, by part: " + "; ".join(f"{kind} memory and drift {v['memory and drift']}, tones {v['tones']}"
                                                   for kind, v in split.items()))
    metrics["compare"] = {"verdict": cmp, "rng-wait": a, "rng-h": b, "split": split}
    return lines, metrics


# ---- the repeats and the notes ----

def _targets(s: np.ndarray, rule: Rule) -> list[int]:
    half = s[: s.shape[0] // 2]
    default = [j for j in range(s.shape[1]) if 0 < (p := half[:, j].mean()) and p * (1 - p) >= D.MIN_VAR]
    return sorted(set(default) | {rule.bit} | ({0} if rule.part == "chain" else set()))


def rule_rows(rule: Rule, streams: Sequence[np.ndarray]) -> list[dict]:
    """Per copy: the part's saving on the rule's bit (None: the bit is constant on the first half) and its statistic."""
    rows = []
    for s in streams:
        r = D.decompile(s, targets=_targets(s, rule))
        b = r["bits"].get(rule.bit) if r else None
        if b is None:
            rows.append({"gain": None, "stat": None, "p": float(s[:, rule.bit].mean()), "text": "bit constant"})
            continue
        stat = None
        if rule.part == "chain":
            stat = b["link"].get(0, (math.nan, math.nan))[1]
        elif rule.part == "memory":
            stat = b["mem"]
        rows.append({"gain": D.gains(b)[rule.part], "stat": stat, "p": b["p"], "n_test": r["n_test"],
                     "text": D.describe(rule.part, rule.bit, b, r["tones"][rule.bit])})
    return rows


def rule_verdict(rule: Rule, rows: Sequence[dict]) -> str:
    counts = [row["gain"] is not None and row["gain"] >= D.RULE_BITS for row in rows]
    if not any(counts):
        return "NOT CONFIRMED"
    if all(counts):
        if rule.sign == 0:
            return "CONFIRMED"
        signs = [int(math.copysign(1, row["stat"])) if row["stat"] and math.isfinite(row["stat"]) else 0
                 for row in rows]
        if all(sg == rule.sign for sg in signs):
            return "CONFIRMED"
        if all(sg == -rule.sign for sg in signs):
            return "OPPOSITE"
    return "MIXED"


def analyze_repeat(shots: Sequence[np.ndarray]) -> tuple[list[str], dict]:
    """shots in the order of repeat_plan(): bool arrays [shots, clbits], column j = classical bit j."""
    groups, n = _groups(repeat_plan(), shots)
    lines = [f"Repeats of the archive's circuits on 4-2-5 (the same cQASM), {REPEAT_COPIES} copies x {n} shots; a part "
             f"counts if it saves at least {D.RULE_BITS} bits on the held-out half"]
    metrics: dict = {"repeats": {}, "notes": {}}
    for rule in REPEATS:
        rows = rule_rows(rule, groups[rule.name])
        verdict = rule_verdict(rule, rows)
        lines.append(f"  {rule.name} bit {rule.bit} {rule.part}: {verdict}")
        for c, row in enumerate(rows, start=1):
            if row["gain"] is None:
                lines.append(f"    copy {c}: the bit is constant on the first half (P(1) {row['p']:.4f})")
                continue
            stat = "" if row["stat"] is None else (f", statistic {100 * row['stat']:+.1f} points" if rule.part == "chain"
                                                   else f", statistic {row['stat']:+.3f}")
            said = f"; {row['text']}" if row["gain"] >= D.RULE_BITS else ""
            lines.append(f"    copy {c}: {row['gain']:+.0f} bits of {row['n_test']}{stat}, P(1) {row['p']:.4f}{said}")
        lines.append(f"    archive: {rule.archive}")
        metrics["repeats"][rule.name] = {"bit": rule.bit, "part": rule.part, "verdict": verdict, "rows": rows}

    # the notes: does a wait move bellp-direct-ZZ's note?
    names = [NOTE_BASE] + [f"{NOTE_BASE}-wait{w}" for w in WAITS]
    bins = n // 2 - 1
    low = max(1, int(L.DRIFT_BAND * n))
    n_streams = sum(groups[k][0].shape[1] for k in names)
    found: dict[int, int] = {}
    for w, key in zip((0, *WAITS), names, strict=True):
        sp = L.spectrum(groups[key][0][:, NOTE_BIT])[:bins]
        k = low + int(np.argmax(sp[low:]))
        b, pw = k + 1, float(sp[k])
        g = min(1.0, L.gamma_sf(pw, 1) * bins * n_streams)
        if g < L.LINE_P:
            found[w] = b
        lines.append(f"  {key} bit {NOTE_BIT}: strongest line {b} ({b / n:.6f} cycles/shot, {pw:.0f}x white, global p "
                     f"{g:.1g})" + ("" if g < L.LINE_P else ": no line"))
        metrics["notes"][key] = {"bin": b, "power": pw, "p": g, "line": g < L.LINE_P}
    base = found.get(0)
    if base is not None and all(w in found for w in WAITS):
        kind, mis = L.pad_shifts(base, found, n, steps=WAITS)
        t = WAITS[0] * CYCLE_NS
        verdict = {"linear": f"LINEAR: the pauses move the note by the same step per {WAITS[0]} cycles ({t} ns): the "
                             "shot's time moves it, no pulse needed",
                   "did not move": f"DID NOT MOVE: pauses of {t}-{WAITS[-1] * CYCLE_NS} ns leave the note where it was "
                                   f"(also what frac(F x T) gives if F is within about 50 Hz of a multiple of "
                                   f"{1e3 / t:g} MHz, or if the server skipped the wait)",
                   "unresolved": "UNRESOLVED: the note moves by a few bins only, too little to tell steps from an "
                                 "offset",
                   "not linear": "NOT LINEAR: the pauses move the note, but not by equal steps"}[kind]
        verdict += f" (mismatch {mis})"
        step = L.pad_step(base, found, n, steps=WAITS)[2] if kind == "linear" else None
        if kind == "linear":
            frac = step / n
            lines.append(f"  descriptive: the step is {step:+d} bins ({frac:+.6f} cycles/shot) per {t} ns; if the note "
                         f"is frac(F x T), F = +-{abs(frac) * 1e3 / t:.4f} MHz + k x {1e3 / t:g} MHz")
        metrics["notes"].update({"base": base, "kind": kind, "mismatch": mis, "step": step})
    else:
        missing = [k for w, k in zip((0, *WAITS), names, strict=True) if w not in found]
        verdict = "CANNOT be tested: no line in " + ", ".join(missing)
        metrics["notes"]["kind"] = None
    lines.append(f"  notes: {verdict}")
    if base is not None and n == SHOTS:
        arch = L.NOTES[NOTE_BASE][NOTE_BIT]
        lines.append(f"  descriptive: the base's note {base} against the archive's and record 1's {arch}: "
                     + ("the same" if abs(base - arch) <= L.NOTE_BINS else f"moved by {base - arch:+d} bins"))
    metrics["notes"]["verdict"] = verdict
    return lines, metrics
