"""Run 9 (docs/kalai/run-9.md): what in reading a qubit gives A and B the joint flips of run 8's 'measurement' part.
Run 8's rounds without the CX, A=|0>, even k only (B's fixed echo then leaves B no unrefocused window), the window
between the barriers varied: A, M and B wait (rx-idle, run 8's fx-idle); M read in X (rx-hm, run 8's fx-mid); M read in Z in the
state its pattern gave it (rx-zm); another qubit Q, left in |0>, read in Z while A, M and B wait (rx-zq<Q>). lam of each
family, and the differences: readout (rx-hm - rx-idle, run 8's 'measurement' again), pulse (rx-zm - rx-idle),
projection (rx-hm - rx-zm) and one per Q (rx-zq<Q> - rx-idle)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from qlab.fdnc.data import _prep_key
from qlab.fdnc.factorial import PART_SIGMA, _alone_lines, _family_lines, _part_lines, _record_lines, _spam_lines
from qlab.fdnc.fmt import _sigma
from qlab.fdnc.schemas import READOUT_BASE, Setting
from qlab.fdnc.twirl import Mixture, _family, _t_sig
from qlab.fdnc.witness import Result, _zx

BASE_LABELS = {"rx-idle": "A, M, B wait", "rx-hm": "M read in X", "rx-zm": "M read in Z"}
CONTRASTS = (
    ("readout", "reading M in X adds, run 8's 'measurement': lam(M read in X) - lam(A, M, B wait)",
     {"rx-hm": 1, "rx-idle": -1}),
    ("pulse", "reading M in Z, in its pattern's state, adds: lam(M read in Z) - lam(A, M, B wait)",
     {"rx-zm": 1, "rx-idle": -1}),
    ("projection", "reading M in X adds over reading it in Z: lam(M read in X) - lam(M read in Z)",
     {"rx-hm": 1, "rx-zm": -1}),
)
IDENTICAL_READ = "rx-hm"  # identical copies (M's state is no pattern): drift between circuits is checked on them
SPLIT_MIN = 30  # shots a side needs for its covariance in a split of one circuit's shots
RUN8_EVEN_K = 0.00018  # run 8's 'measurement' on k = 2, 4, 6 (--use-rounds 2,4,6): what 'readout' repeats


def _q_label(v: str) -> str:
    return f"q{Setting(v, 2, instance=0).readout_qubit} read in Z"


def _contrasts(qfams: Sequence[str]) -> list[tuple[str, str, dict[str, int]]]:
    out = list(CONTRASTS)
    for v in qfams:
        q = Setting(v, 2, instance=0).readout_qubit
        out.append((f"q{q}", f"reading q{q} in Z adds: lam(q{q} read in Z) - lam(A, M, B wait)", {v: 1, "rx-idle": -1}))
    return out


def _verdict_readout(parts: dict[str, dict], flags: list[str]) -> str:
    """The plan's reading (docs/kalai/run-9.md, rules): 'readout' first, then the other differences."""
    if flags:
        return "NO VERDICT: " + "; ".join(flags)
    r = parts["readout"]
    if "withheld" in r:
        return "NO VERDICT: 'readout' withheld (above)"
    if not math.isfinite(r["sigma"]):
        return "NO VERDICT: 'readout' has no finite sigma"
    if r["sigma"] >= PART_SIGMA:
        head = (f"REPLICATED: reading M in X adds a joint part ('readout' {_sigma(r['sigma'])} sigma, needs >= "
                f"{PART_SIGMA:g})")
    else:
        head = f"NOT REPLICATED: 'readout' is {_sigma(r['sigma'], '+')} sigma (needs >= {PART_SIGMA:g})"
    held = [k for k, p in parts.items() if "withheld" in p or not math.isfinite(p["sigma"])]
    read = {k: p for k, p in parts.items() if k not in held}
    pos = [k for k, p in read.items() if k != "readout" and p["sigma"] >= PART_SIGMA]
    neg = [k for k, p in read.items() if p["sigma"] <= -PART_SIGMA]
    tail = (f"; also at least {PART_SIGMA:g} sigma: {', '.join(pos)}" if pos
            else f"; no other difference reaches {PART_SIGMA:g} sigma")
    if neg:
        tail += f"; below zero at {PART_SIGMA:g} sigma: {', '.join(neg)}"
    if held:
        tail += f"; withheld or without a finite sigma: {', '.join(held)}"
    return head + tail


def _between_lines(parts: dict[str, dict], metrics: dict, qfams: Sequence[str], lines: list[str]) -> None:
    """Secondary, with a rule (docs/kalai/run-9.md): pulse, q<Q> less the difference of the two families' spread
    between copies. Where M's state follows the copy's pattern, a common cause through it (A flips more in one state of
    M, B's phase follows M's state) lives in the spread between copies (Mixture.between, its slope printed with each
    family), and it need not be the same while M is read as while it waits. Error: the difference's and the two slopes'
    added as independent (the slope's own is small); dof: the difference's. Rule: where the verdict names the
    difference and it is under PART_SIGMA less the spread, it is not separated from that common cause."""
    out: dict = {}
    named_ok = not metrics.get("flags") and not metrics.get("verdict", "").startswith("NO VERDICT")
    for key, fam in (("pulse", "rx-zm"), *((f"q{Setting(v, 2, instance=0).readout_qubit}", v) for v in qfams)):
        p = parts.get(key, {})
        if "value" not in p:
            out[key] = {"reading": "not computed: the difference is withheld"}
            lines.append(f"  {key:11s} {out[key]['reading']}")
            continue
        d1, d0 = metrics[fam]["drift"], metrics["rx-idle"]["drift"]
        value = p["value"] - (d1["slope"] - d0["slope"])
        se = math.sqrt(p["se"] ** 2 + d1["slope_se"] ** 2 + d0["slope_se"] ** 2)
        sig = _t_sig(value, se, p["dof"])
        named = named_ok and math.isfinite(p["sigma"]) and p["sigma"] >= PART_SIGMA
        if not named:
            reading = f"the rule is not applied: the verdict does not name it at >= {PART_SIGMA:g} sigma"
        elif math.isfinite(sig) and sig >= PART_SIGMA:
            reading = f"stays at least {PART_SIGMA:g} sigma without the spread between copies"
        else:
            reading = "not separated from a common cause through M's state"
        out[key] = {"value": value, "se": se, "dof": p["dof"], "sigma": sig, "spread": d1["slope"],
                    "spread_idle": d0["slope"], "reading": reading}
        lines.append(f"  {key:11s} less the spread between copies {value:+.5f} +- {se:.5f} (1 sigma), "
                     f"{_sigma(sig, '+')} sigma ({p['dof']:.0f} dof); spread {d1['slope']:+.6f} against "
                     f"{d0['slope']:+.6f} waiting -> {reading}")
    metrics["between"] = out


def _run8_line(parts: dict[str, dict], lines: list[str], metrics: dict) -> None:
    """Secondary, with a rule (docs/kalai/run-9.md): readout's 95% interval against run 8's 'measurement' on the same
    k. Excluded from below: this run speaks against run 8's value; contained: the two are not told apart."""
    r = parts.get("readout", {})
    if "value" not in r:
        reading = "not computed: 'readout' is withheld"
        lines.append(f"  {reading}")
    else:
        lo, hi = r["lower95"], r["upper95"]
        reading = ("below it: this run speaks against run 8's value" if hi < RUN8_EVEN_K
                   else "above it" if lo > RUN8_EVEN_K else "contains it: the two are not told apart")
        lines.append(f"  readout 95% [{lo:.5f}, {hi:.5f}] against run 8's 'measurement' on k = 2, 4, 6, "
                     f"{RUN8_EVEN_K:+.5f}: {reading}")
    metrics["run8"] = {"value": RUN8_EVEN_K, "reading": reading}


def _pattern_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], k: int, lines: list[str],
                   metrics: dict, variant: str = "rx-zm", label: str = "M read in Z", key: str = "pattern") -> None:
    """Secondary, description: in rx-zm (run 10: rs-z0, rs-z1) M is read in Z in a computational state its pattern
    gives; its record against the pattern at k (readout errors and relaxation between readings), and the covariance in
    the shots with a reading off the pattern against the rest."""
    p10, p01, split = [], [], []
    first = np.zeros((2, 2))  # by the pattern's bit: [first readings off the pattern, readings with none off before]
    for s, arr in zip(settings, bits, strict=True):
        if s.variant != variant or s.rounds != k:
            continue
        mm = arr[:, :s.n_mid].astype(np.int8)
        pat = np.array(s.m_pattern, dtype=np.int8)
        wrong = mm != pat
        clean = np.cumsum(wrong, axis=1) - wrong == 0  # no reading off the pattern before this one
        for bit in (0, 1):
            col = pat == bit
            first[bit] += ((wrong & clean)[:, col].sum(), clean[:, col].sum())
        if (pat == 0).any():
            p10.append(float(wrong[:, pat == 0].mean()))
        if (pat == 1).any():
            p01.append(float(wrong[:, pat == 1].mean()))
        off = wrong.any(axis=1)
        z, x = _zx(s, arr, "B")
        if off.sum() >= SPLIT_MIN and (~off).sum() >= SPLIT_MIN:
            cov = [float(np.cov(z[sel], x[sel])[0, 1]) / (z[sel].mean() * x[sel].mean()) for sel in (off, ~off)]
            split.append((float(off.mean()), *cov))
    out: dict = {"k": k, "read_1_given_0": float(np.mean(p10)) if p10 else math.nan,
                 "read_0_given_1": float(np.mean(p01)) if p01 else math.nan,
                 "first_1_given_0": float(first[0, 0] / first[0, 1]) if first[0, 1] else math.nan,
                 "first_0_given_1": float(first[1, 0] / first[1, 1]) if first[1, 1] else math.nan}
    if p10 and p01:
        text = (f"  {label}, k={k}: reads 1 where its pattern gives 0 in {out['read_1_given_0']:.4f}, 0 where it gives "
                f"1 in {out['read_0_given_1']:.4f} of readings; the first reading off the pattern in a shot, per reading "
                f"with none off before it: 1 where 0 {out['first_1_given_0']:.4f}, 0 where 1 {out['first_0_given_1']:.4f}")
    else:  # run 10: M in one state, only one way off it
        bit = 0 if p10 else 1
        off = out["read_1_given_0"] if bit == 0 else out["read_0_given_1"]
        first_off = out["first_1_given_0"] if bit == 0 else out["first_0_given_1"]
        text = (f"  {label}, k={k}: reads {1 - bit} where its state is {bit} in {off:.4f} of readings; the first such "
                f"reading in a shot, per reading with none off before it: {first_off:.4f}")
    if len(split) >= 2:
        sp = np.array(split)
        d = sp[:, 1] - sp[:, 2]
        out.update(share_off=float(sp[:, 0].mean()), cov_off=float(sp[:, 1].mean()), cov_rest=float(sp[:, 2].mean()),
                   diff=float(d.mean()), diff_se=float(d.std(ddof=1) / math.sqrt(len(d))), circuits=len(sp))
        off_what = "pattern" if p10 and p01 else "state"
        text += (f"; shots with a reading off the {off_what} {out['share_off']:.4f}, cov/<zx> there {out['cov_off']:+.4f}, "
                 f"in the rest {out['cov_rest']:+.4f}, difference {out['diff']:+.4f} +- {out['diff_se']:.4f} (1 sigma, "
                 f"spread of {len(sp)} circuits)")
    lines.append(text)
    metrics[key] = out


def _p1_lines(settings: Sequence[Setting], bits: Sequence[np.ndarray], fams: Sequence[str], labels: dict[str, str],
              k: int, lines: list[str], metrics: dict) -> None:
    """Secondary, description: P(1) of the read qubit in each round at k, mean over circuits (M read in X: 0.5 for any
    Pauli noise; a qubit left in |0>: its readout error and what excites it, growing over the rounds if it stays)."""
    out = {}
    for v in fams:
        mms = [arr[:, :s.n_mid] for s, arr in zip(settings, bits, strict=True) if s.variant == v and s.rounds == k]
        if not mms:
            continue
        per = np.mean([mm.mean(axis=0) for mm in mms], axis=0)
        out[v] = [float(p) for p in per]
        lines.append(f"  {labels[v]}, k={k}: P(1) in rounds 1..{k}: " + " ".join(f"{p:.4f}" for p in per))
    metrics["p1"] = {"k": k, **out}


def _analyze_readout(settings: Sequence[Setting], bits: Sequence[np.ndarray], triple: Sequence[int],
                     window: int) -> Result:
    """Run 9; analyze calls it when the run has rx-* circuits."""
    a, m, b = triple
    preps = sorted({(s.sa, s.sb) for s in settings if s.variant == "spam"})
    if len(preps) < 2 or any(sa for sa, _ in preps):
        raise ValueError(f"run 9 needs spam copies in at least two A=|0> preparations, got {preps}")
    present = {s.variant for s in settings if s.readout}
    missing = [v for v in READOUT_BASE if v not in present]
    if missing:
        raise ValueError(f"run 9 needs every one of {READOUT_BASE}; missing {', '.join(missing)}")
    qfams = sorted(present - set(READOUT_BASE), key=lambda v: Setting(v, 2, instance=0).readout_qubit)
    clash = [v for v in qfams if Setting(v, 2, instance=0).readout_qubit in triple]
    if clash:
        raise ValueError(f"{', '.join(clash)}: the qubit read must not be A, M or B")
    extra = sorted({s.variant for s in settings} - {"spam", *present})
    if extra:
        raise ValueError(f"run 9 has no {', '.join(extra)} circuits")
    fams = [*READOUT_BASE, *qfams]
    for v in fams:
        have = sorted({(s.sa, s.sb) for s in settings if s.variant == v})
        if have != preps:
            raise ValueError(f"{v}: preparations {have} differ from the no-gate ones {preps}")
    ks = sorted({s.rounds for s in settings if s.variant == fams[0]})
    if any(sorted({s.rounds for s in settings if s.variant == v}) != ks for v in fams):
        raise ValueError("the families must have the same k")
    if len(ks) < 2 or any(k < 2 or k % 2 for k in ks):
        raise ValueError(f"run 9 needs at least two even k >= 2, got {ks}")
    labels = {**BASE_LABELS, **{v: _q_label(v) for v in qfams}}

    lines = [f"Qubits A={a}, M={m}, B={b}: A-M and M-B coupled, A-B never interact directly; no CX in this run.",
             "Run 9: what in reading a qubit gives A and B joint flips. A=|0>; between the barriers A, M and B wait "
             "(wait 40 cycles = 800 ns), or M is read in X (H, then a Z measurement), or M is read in Z in the state its "
             "pattern per copy gave it, or another qubit, left in |0>, is read in Z while A, M and B wait; B gets a "
             "fixed echo (X in rounds 2, 4, 6) and k is even, so B has no unrefocused window.",
             "lam = joint flip weight per round: covariance of the mixture of a family's copies, slope over k, error "
             "from the spread between copies (jackknife).",
             f"Preparations: {', '.join(_prep_key(*p) for p in preps)}; qubits read other than M: "
             + (", ".join(f"q{Setting(v, 2, instance=0).readout_qubit}" for v in qfams) or "none") + "."]
    metrics: dict = {"triple": [a, m, b], "window": window, "run": "readout",
                     "preparations": [_prep_key(*p) for p in preps], "families": fams}
    flags: list[str] = []  # block every reading
    blocked: dict[str, list[str]] = {v: [] for v in fams}  # block the differences that use the family
    notes: dict[str, list[str]] = {v: [] for v in fams}  # printed, block nothing

    _spam_lines(settings, bits, window, lines, flags)
    spam_by, _ = _family(settings, bits, "spam", window)
    curves: dict[str, Mixture] = {}
    for v in fams:
        cur = _family_lines(settings, bits, v, labels[v], ks, preps, window, spam_by, v == IDENTICAL_READ,
                            v == IDENTICAL_READ, lines, metrics, flags, blocked, notes)
        if cur is not None:
            curves[v] = cur
    _alone_lines(fams, labels, curves, blocked, notes, lines, metrics)

    lines.append("Differences of lam (95%, outcome on the printed bounds):")
    parts = _part_lines(_contrasts(qfams), labels, curves, flags, blocked, lines)
    metrics["parts"] = parts
    lines.append(_verdict_readout(parts, flags))
    metrics["verdict"] = lines[-1]
    metrics.update(flags=flags)

    lines.append("Secondary: 'readout' against run 8 (description, with the plan's rule):")
    _run8_line(parts, lines, metrics)
    lines.append("Secondary: differences of families whose M follows the copy's pattern, less the difference of their "
                 "spread between copies (a common cause through M's state lives there; k >= 2):")
    _between_lines(parts, metrics, qfams, lines)

    lines.append("Secondary: lam given a linear model of the read qubit's record (z_A and x_B regressed, per circuit, on "
                 "its outcomes and products of consecutive outcomes; B's echo is fixed, not in the model):")
    for v in fams:
        if v == "rx-idle" or v not in curves:
            continue
        who = "M" if v in BASE_LABELS else f"q{Setting(v, 2, instance=0).readout_qubit}"
        _record_lines(settings, bits, v, ks, {k: curves[v].shot_se[k] for k in ks}, lines, metrics, label=labels[v],
                      echo=False, who=who, memory=v == "rx-hm", stuck=v != "rx-zm")
    kmax = max(ks)
    lines.append("Secondary: M's record against its pattern where M is read in Z (description):")
    _pattern_lines(settings, bits, kmax, lines, metrics)
    lines.append("Secondary: P(1) of the read qubit per round (description):")
    _p1_lines(settings, bits, ["rx-hm", *qfams], labels, kmax, lines, metrics)
    metrics.update(flags=flags)
    return Result(lines, metrics)
