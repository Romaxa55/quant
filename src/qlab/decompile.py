"""Decompile a per-shot stream into readable rules: what predicts each bit beyond a fair coin.

Used by scripts/noise_decompile.py (the archive, exploratory) and by the quantum microphone, record 2 (qlab.mic2).

"Decompile" here means: find the shortest description that predicts the shot stream better than a fair coin, and
say it in words. Every circuit of a run is one stream of shots (rows) by classical bits (columns), in the order the
backend returned them. Each bit that is not nearly fixed is predicted, bit after bit inside a shot (chain rule), by a
logistic model with these parts:
  bias     a constant: the bit's own share of ones
  chain    the bits of the same shot that come before it: how the qubits agree with each other
  memory   the same bit in the previous 1, 2, 3 shots
  drift    the bit's running mean over the past (causal, about 256 shots): slow wandering
  tones    the strongest spectral lines of the bit, found on the first half only, followed by a causal lock-in:
           the tone's amplitude and phase at shot t come from the 4096 shots before t, so a small error in the
           frequency or a slowly turning phase does not run away over the second half
The model is fitted on the first half of the shots and scored on the second half (log-loss in bits). The saving is
the coin's cost minus the model's; each part's share is how much the score worsens when the part is left out. A
general-purpose compressor (lzma) on the same bits against a time-shuffled copy is printed as a crude cross-check.
"""

from __future__ import annotations

import lzma
import math
from collections.abc import Sequence

import numpy as np
from scipy.signal import lfilter

MIN_VAR = 0.02  # a bit is predicted only if p (1 - p) is at least this
LAGS = 3
DRIFT_ALPHA = 1 / 256
LINE_P = 1e-6  # a spectral line on the first half is used if its power beats this, Bonferroni over the bins
MAX_TONES = 3
TONE_MIN = 0.005  # cycles/shot: slower lines belong to the drift part (as in the microphone's rule)
RULE_BITS = 15  # a rule is listed if it saves at least this many bits on the held-out half (coin null: max ~12)
LOCKIN = 4096  # a tone's amplitude and phase at shot t are taken from the 4096 shots before t
PARTS = ("chain", "memory", "drift", "tones")


def ema_past(x: np.ndarray, alpha: float, start: float) -> np.ndarray:
    """out[t] = running mean of x[0..t-1] (exponential, causal); out[0] = start."""
    return lfilter([0.0, alpha], [1.0, alpha - 1.0], x.astype(float) - start) + start


def lines(x: np.ndarray, n_train: int) -> list[tuple[float, float]]:
    """(frequency in cycles/shot, power over white) of the strongest lines of x[:n_train]."""
    y = x[:n_train].astype(float)
    p = y.mean()
    if p * (1 - p) <= 0:
        return []
    spec = np.abs(np.fft.rfft(y - p)[1:]) ** 2 / (n_train * p * (1 - p))
    thresh = math.log(spec.size / LINE_P)
    lo = max(1, math.ceil(TONE_MIN * n_train) - 1)  # leave the slow lines to the drift part
    order = np.argsort(spec[lo:])[::-1][:MAX_TONES] + lo
    return [((k + 1) / n_train, float(spec[k])) for k in order if spec[k] > thresh]


def lockin_past(y: np.ndarray, f: float, window: int = LOCKIN) -> np.ndarray:
    """The tone at frequency f predicted for shot t from y[t - window .. t - 1] (y with its mean removed)."""
    t = np.arange(y.size)
    rot = np.exp(-2j * np.pi * f * t)
    cs = np.concatenate(([0], np.cumsum(y * rot)))
    lo = np.maximum(0, t - window)
    c = (cs[t] - cs[lo]) / np.maximum(1, t - lo)
    out = 2 * np.real(c / rot)
    out[: window // 16] = 0.0  # too few past shots for a phase yet
    return out


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 30) -> np.ndarray:
    w = np.zeros(X.shape[1])
    p0 = min(max(y.mean(), 1e-4), 1 - 1e-4)
    w[0] = math.log(p0 / (1 - p0))
    for _ in range(iters):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        reg = np.r_[0.0, np.ones(X.shape[1] - 1)] * ridge
        g = X.T @ (p - y) + reg * w
        h = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg + 1e-12)
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def logloss_bits(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    z = X @ w
    # log2(1 + exp(-z)) for y = 1, log2(1 + exp(z)) for y = 0
    return float(np.sum(np.logaddexp(0, np.where(y > 0.5, -z, z))) / math.log(2))


def feature_groups(S: np.ndarray, j: int, targets: list[int], tones: list[float], n_train: int) -> dict:
    n = S.shape[0]
    x = S[:, j].astype(float)
    p_train = x[:n_train].mean()
    return {
        "bias": [np.ones(n)],
        "chain": [S[:, i].astype(float) - S[:n_train, i].mean() for i in targets if i < j],
        "memory": [np.r_[np.full(h, p_train), x[:-h]] - p_train for h in range(1, LAGS + 1)],
        "drift": [ema_past(x, DRIFT_ALPHA, p_train) - p_train],
        "tones": [lockin_past(x - p_train, f) for f in tones],
    }


def features(groups: dict, use: set[str]) -> np.ndarray:
    return np.column_stack([c for g in ("bias", *PARTS) if g == "bias" or g in use for c in groups[g]])


def decompile(S: np.ndarray, targets: Sequence[int] | None = None) -> dict | None:
    """Score one circuit's stream. Returns None if no bit is worth predicting. By default the bits with
    p (1 - p) >= MIN_VAR on the first half are predicted; `targets` names them instead (bits constant on the first
    half are still skipped: nothing to fit)."""
    n = S.shape[0]
    n_train = n // 2
    if targets is None:
        targets = [j for j in range(S.shape[1]) if 0.0 < (p := S[:n_train, j].mean()) and p * (1 - p) >= MIN_VAR]
    else:
        targets = [j for j in sorted(set(targets)) if 0.0 < S[:n_train, j].mean() < 1.0]
    if not targets:
        return None
    tones = {j: lines(S[:, j], n_train) for j in targets}
    out = {"targets": targets, "tones": tones, "n_test": n - n_train, "bits": {}}
    full = set(PARTS)
    for j in targets:
        y = S[:, j].astype(float)
        groups = feature_groups(S, j, targets, [fr for fr, _ in tones[j]], n_train)
        scores = {}
        for name, use in [("coin", None), ("bias", set()), ("full", full)] + [(f"-{p}", full - {p}) for p in PARTS]:
            if use is None:
                scores[name] = float(n - n_train)
                continue
            X = features(groups, use)
            w = fit_logistic(X[:n_train], y[:n_train])
            scores[name] = logloss_bits(X[n_train:], y[n_train:], w)
        test = y[n_train:]
        resid = (y - ema_past(y, DRIFT_ALPHA, y[:n_train].mean()))[n_train:]
        mem = float(np.corrcoef(resid[1:], resid[:-1])[0, 1]) if resid.std() > 0 else math.nan
        link = {}
        for i in targets:
            if i < j:
                a = S[n_train:, i].astype(bool)
                if 0 < a.mean() < 1:
                    phi = float(np.corrcoef(a.astype(float), test)[0, 1])
                    link[i] = (phi, float(test[a].mean() - test[~a].mean()))
        out["bits"][j] = {"scores": scores, "p": float(test.mean()), "p_train": float(y[:n_train].mean()), "n_train": n_train,
                          "mem": mem, "link": link}
    return out


def tone_amplitude(power: float, p: float, n: int) -> float:
    """Amplitude (in probability) of a sinusoid giving this power over white in an n-shot FFT."""
    return 2 * math.sqrt(power * p * (1 - p) / n)


def compress_check(keep) -> tuple[float, float]:
    """lzma bits per shot of the packed shot rows, as recorded and with the shots shuffled inside each circuit."""
    rng = np.random.default_rng(20261211)
    real = b"".join(np.packbits(s.astype(np.uint8)).tobytes() for _, s in keep)
    shuf = b"".join(np.packbits(s[rng.permutation(s.shape[0])].astype(np.uint8)).tobytes() for _, s in keep)
    shots = sum(s.shape[0] for _, s in keep)
    return len(lzma.compress(real, preset=9)) * 8 / shots, len(lzma.compress(shuf, preset=9)) * 8 / shots


def describe(part: str, j: int, b: dict, tones: list[tuple[float, float]]) -> str:
    """One rule in words (the bit's entry of decompile()['bits'] and its tones)."""
    if part == "chain":
        if not b["link"]:
            return f"bit {j} follows the earlier bits of the shot"
        i, (phi, diff) = max(b["link"].items(), key=lambda kv: abs(kv[1][0]))
        return f"bit {j} follows bit {i}: phi {phi:+.3f}, P(1) when bit {i} is 1 minus when 0 {100 * diff:+.1f} points"
    if part == "memory":
        return (f"bit {j} remembers the previous shots: lag-1 correlation beyond the running mean "
                f"{b['mem']:+.3f} (lags 1-3 cannot tell memory from fast wandering)")
    if part == "drift":
        return f"bit {j} wanders slowly (running mean over ~{int(1 / DRIFT_ALPHA)} shots predicts it)"
    return "; ".join(f"tone {fr:.5f} cycles/shot, amplitude about "
                     f"{100 * tone_amplitude(pw, b['p_train'], b['n_train']):.1f}%" for fr, pw in tones) + f" on bit {j}"


def gains(b: dict) -> dict[str, float]:
    """Bits saved on the held-out half by each part (the score lost without it)."""
    sc = b["scores"]
    return {p: sc[f"-{p}"] - sc["full"] for p in PARTS}


def von_neumann(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Von Neumann's extractor on shots (2i, 2i+1): 10 -> 1, 01 -> 0, 00 and 11 dropped. Returns the output bits
    and the index i of the pair each came from."""
    m = x.size // 2
    a, b = x[: 2 * m : 2].astype(bool), x[1 : 2 * m : 2].astype(bool)
    keep = np.flatnonzero(a != b)
    return a[keep], keep
