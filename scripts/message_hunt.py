"""Is there a message anywhere in the saved shots? A search over the whole archive, known patterns and blind.

uv run python scripts/message_hunt.py RUN.json ...   (the given run files)
uv run python scripts/message_hunt.py [REPO_ROOT]   (REPO_ROOT/runs and REPO_ROOT/.worktrees/*/runs, each file once)

Streams: every classical bit of every circuit in shot order ("bit j"), and each circuit's rows (all bits of shot 1,
then shot 2, ...). The null of every blind test is the same stream with its shots shuffled in time: rows keep each
shot whole, so everything about a single shot (biases, Bell correlations between its bits) stays and only the order
goes. A message, whatever it says, lives in the order.
  patterns  exact and one-bit-off matches at every bit position: HELLO/hello/Hello (ASCII), ПРИВЕТ/привет (cp1251,
            koi8-r, utf-8), the beacon time 1796954400 (32 bits); most and least significant bit first, and inverted.
            Expected counts from each stream's own P(1), shots independent.
  text      the longest printable ASCII run (8 byte alignments x 2 bit orders) and English words of 5+ letters in
            letter runs (/usr/share/dict/words), real against shuffled.
  compress  lzma size of the real stream against 5 shuffles (z < 0: the real order is more compressible).
  repeats   64-bit chunks (16..48 ones) twice in one stream, and shared between different circuits (stride-32 index).
  comb      harmonic summing over periods 2..1024 shots (a pattern of any content repeated every L shots puts its power
            on the harmonics m/L); the strongest harmonic is dropped, so a bare carrier does not count. Bit streams only:
            rows repeat with the shot width by construction.
"""

from __future__ import annotations

import ast
import glob
import json
import lzma
import os
import re
import sys
from collections import Counter

import numpy as np

from qlab import fdnc as F

T = 1796954400
SEED = 20261211
W = 64
STRIDE = 32
SHUF = 5
LMAX = 1024
DRIFT = 5e-3
WORDS_MIN = 5
DICT = "/usr/share/dict/words"


def run_files(args: list[str]) -> list[str]:
    if args and all(a.endswith(".json") for a in args):
        return args
    root = args[0] if args else "."
    return [path for d in [os.path.join(root, "runs")] + sorted(glob.glob(os.path.join(root, ".worktrees/*/runs")))
            for path in sorted(glob.glob(os.path.join(d, "*.json")))]


def streams(paths: list[str]):
    seen = set()
    for path in paths:
        base = os.path.basename(path)
        if base in seen:
            continue
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        shots = data.get("shots") or []
        if not any(isinstance(s, dict) and "bits_b64" in s for s in shots):
            continue
        seen.add(base)
        names = data.get("meta", {}).get("circuits") or data.get("meta", {}).get("settings") or []
        if isinstance(names, str):
            names = ast.literal_eval(names)
        for i, s in enumerate(shots):
            if not (isinstance(s, dict) and "bits_b64" in s):
                continue
            m = F.unpack(s).astype(np.uint8)
            nm = names[i] if i < len(names) else f"#{i}"
            for j in range(m.shape[1]):
                yield f"{base}:{nm}:bit{j}", m[:, j:j + 1]
            if m.shape[1] > 1:
                yield f"{base}:{nm}:rows", m


def windows(x: np.ndarray, w: int) -> np.ndarray:
    """Integer value of every w-bit window (w <= 64), first bit most significant."""
    n = x.size - w + 1
    v = np.zeros(n, dtype=np.uint64)
    for j in range(w):
        v = (v << np.uint64(1)) | x[j:j + n].astype(np.uint64)
    return v


def as_int(b: np.ndarray) -> int:
    return int("".join(map(str, b.tolist())), 2)


def patterns() -> list[tuple[str, np.ndarray]]:
    texts = [(w, "ascii") for w in ("HELLO", "hello", "Hello")]
    texts += [(w, enc) for w in ("ПРИВЕТ", "привет") for enc in ("cp1251", "koi8-r", "utf-8")]
    out = []
    for w, enc in texts:
        raw = np.frombuffer(w.encode(enc), dtype=np.uint8)
        for order in ("big", "little"):
            out.append((f"{w}/{enc}/{order}", np.unpackbits(raw, bitorder=order)))
    tb = np.array([(T >> (31 - i)) & 1 for i in range(32)], dtype=np.uint8)
    out += [("T/big", tb), ("T/little", tb[::-1].copy())]
    return out + [(name + "/inverted", 1 - b) for name, b in out]


def pattern_p(b: np.ndarray, p1: float) -> tuple[float, float]:
    """P(exact) and P(at most one bit off) at one position, independent bits with P(1) = p1."""
    k, w = int(b.sum()), b.size
    p1 = min(max(p1, 1e-12), 1 - 1e-12)
    exact = p1 ** k * (1 - p1) ** (w - k)
    return exact, exact * (1 + k * (1 - p1) / p1 + (w - k) * p1 / (1 - p1))


def distances(x: np.ndarray, b: np.ndarray, cache: dict) -> np.ndarray:
    n = x.size - b.size + 1
    d = np.zeros(n, dtype=np.int64)
    for o in range(0, b.size, 64):
        c = b[o:o + 64]
        if (o, c.size) not in cache:
            cache[(o, c.size)] = windows(x[o:], c.size)
        d += np.bitwise_count(cache[(o, c.size)][:n] ^ np.uint64(as_int(c))).astype(np.int64)
    return d


def bytes_of(x: np.ndarray, off: int, order: str) -> np.ndarray:
    y = x[off:]
    return np.packbits(y[: y.size // 8 * 8], bitorder=order)


def printable_run(x: np.ndarray) -> tuple[int, str]:
    best = (0, "")
    for order in ("big", "little"):
        for off in range(8):
            by = bytes_of(x, off, order)
            ok = ((by >= 32) & (by < 127)).astype(np.int8)
            if not ok.any():
                continue
            edges = np.diff(np.concatenate(([0], ok, [0])))
            st, en = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            k = int(np.argmax(en - st))
            if en[k] - st[k] > best[0]:
                best = (int(en[k] - st[k]), bytes(by[st[k]:en[k]]).decode("ascii"))
    return best


def words_in(x: np.ndarray, vocab: set[str]) -> list[str]:
    found = []
    for order in ("big", "little"):
        for off in range(8):
            s = bytes(bytes_of(x, off, order)).decode("latin-1")
            for run in re.findall(r"[A-Za-z]{%d,}" % WORDS_MIN, s):
                low = run.lower()
                for L in range(len(low), WORDS_MIN - 1, -1):
                    hit = next((low[i:i + L] for i in range(len(low) - L + 1) if low[i:i + L] in vocab), None)
                    if hit:
                        found.append(hit)
                        break
    return found


def good(v: np.ndarray) -> np.ndarray:
    c = np.bitwise_count(v)
    return v[(c >= 16) & (c <= 48)]


def self_repeats(x: np.ndarray) -> int:
    v = good(windows(x, W))
    if v.size == 0:
        return 0
    _, cnt = np.unique(v, return_counts=True)
    return int((cnt[cnt > 1] - 1).sum())


def cross_repeats(group: list[tuple[str, np.ndarray]]) -> int:
    """64-bit chunks of one stream that occur (at stride 32) in a stream of another circuit."""
    keys = sorted({lab.rsplit(":", 1)[0] for lab, _ in group})
    cid = [keys.index(lab.rsplit(":", 1)[0]) for lab, _ in group]
    vals, owners = [], []
    for k, (_, x) in enumerate(group):
        v = np.unique(good(windows(x, W)[::STRIDE]))
        vals.append(v)
        owners.append(np.full(v.size, cid[k]))
    vals, owners = np.concatenate(vals), np.concatenate(owners)
    order = np.argsort(vals, kind="stable")
    vals, owners = vals[order], owners[order]
    uniq, start = np.unique(vals, return_index=True)
    cmin, cmax = np.minimum.reduceat(owners, start), np.maximum.reduceat(owners, start)
    hits = 0
    for k, (_, x) in enumerate(group):
        v = np.unique(good(windows(x, W)))
        pos = np.searchsorted(uniq, v)
        ok = pos < uniq.size
        v, pos = v[ok], pos[ok]
        idx = pos[uniq[pos] == v]
        hits += int(((cmin[idx] != cid[k]) | (cmax[idx] != cid[k])).sum())
    return hits


def best_comb(x: np.ndarray) -> tuple[float, int]:
    p = float(x.mean())
    sp = np.abs(np.fft.rfft(x.astype(float) - p)) ** 2 / (x.size * p * (1 - p))
    best = (-np.inf, 0)
    for L in range(2, LMAX + 1):
        m = np.arange(1, L // 2 + 1)
        m = m[(m / L >= DRIFT) & (m / L < 0.5)]
        if m.size < 3:
            continue
        v = sp[np.rint(m * x.size / L).astype(int)]
        z = (v.sum() - v.max() - (v.size - 1)) / np.sqrt(v.size - 1)
        if z > best[0]:
            best = (float(z), L)
    return best


def main() -> None:
    paths = run_files(sys.argv[1:])
    rng = np.random.default_rng(SEED)
    vocab = {w.strip().lower() for w in open(DICT) if len(w.strip()) >= WORDS_MIN} if os.path.exists(DICT) else set()
    pats = patterns()
    n_streams = n_bits = 0
    exp_exact = exp_near = 0.0
    exact, near = [], []
    longest_real, longest_shuf = (0, "", ""), (0, "", "")
    words_real, words_shuf = Counter(), Counter()
    zc, rep_real, rep_shuf, keep_real, keep_shuf = [], 0, 0, [], []
    comb_real, comb_shuf = [], []
    for label, m in streams(paths):
        x = m.reshape(-1)
        xs = m[rng.permutation(m.shape[0])].reshape(-1)
        n_streams += 1
        n_bits += x.size
        p1 = float(x.mean())
        cache: dict = {}
        for name, b in pats:
            if x.size < b.size:
                continue
            d = distances(x, b, cache)
            e, nr = pattern_p(b, p1)
            exp_exact += e * d.size
            exp_near += nr * d.size
            for pos in np.flatnonzero(d <= 1)[:5]:
                (exact if d[pos] == 0 else near).append((name, label, int(pos)))
        L, txt = printable_run(x)
        if L > longest_real[0]:
            longest_real = (L, txt, label)
        L, txt = printable_run(xs)
        if L > longest_shuf[0]:
            longest_shuf = (L, txt, label)
        if not 0.05 < p1 < 0.95:
            continue
        if 0.2 < p1 < 0.8 and vocab:
            words_real.update(words_in(x, vocab))
            words_shuf.update(words_in(xs, vocab))
        real = len(lzma.compress(np.packbits(x).tobytes()))
        null = [len(lzma.compress(np.packbits(m[rng.permutation(m.shape[0])].reshape(-1)).tobytes()))
                for _ in range(SHUF)]
        zc.append(((real - float(np.mean(null))) / (float(np.std(null, ddof=1)) or 1.0), label, real, float(np.mean(null))))
        rep_real += self_repeats(x)
        rep_shuf += self_repeats(xs)
        if 0.3 < p1 < 0.7:
            keep_real.append((label, x))
            keep_shuf.append((label, xs))
        if not label.endswith(":rows"):
            comb_real.append((*best_comb(x), label))
            comb_shuf.append((*best_comb(xs), label))

    print(f"searched {n_streams} streams, {n_bits / 1e6:.1f} M bits; null = the same shots shuffled in time")
    print(f"patterns ({len(pats)}, every bit position): exact {len(exact)} (expected {exp_exact:.3g}), one bit off "
          f"{len(near)} (expected {exp_near:.3g})")
    for h in exact[:10]:
        print("  exact", h)
    for h in near[:5]:
        print("  one bit off", h)
    print(f"text: longest printable run real {longest_real[0]} ({longest_real[2]}), shuffled {longest_shuf[0]} "
          f"({longest_shuf[2]})")
    for L in (5, 6, 7, 8):
        print(f"  words of {L}+ letters: real {sum(v for w, v in words_real.items() if len(w) >= L)}, "
              f"shuffled {sum(v for w, v in words_shuf.items() if len(w) >= L)}")
    print("  longest real words:", sorted(words_real, key=len, reverse=True)[:10])
    z = np.array([r[0] for r in zc])
    print(f"compress ({z.size} streams with P(1) in 0.05..0.95): z median {np.median(z):+.2f}; z < -4 in "
          f"{int((z < -4).sum())}, z > 4 in {int((z > 4).sum())}; the most compressible:")
    for r in sorted(zc)[:5]:
        print(f"  z {r[0]:+.0f}: {r[1]} (lzma {r[2]} bytes, shuffled {r[3]:.0f})")
    print(f"repeats of 64-bit chunks in one stream: real {rep_real}, shuffled {rep_shuf}")
    print(f"chunks shared between different circuits: real {cross_repeats(keep_real)}, "
          f"shuffled {cross_repeats(keep_shuf)}")
    cr, cs = np.array([c[0] for c in comb_real]), np.array([c[0] for c in comb_shuf])
    print(f"comb ({cr.size} bit streams, periods 2..{LMAX}): best z median real {np.median(cr):.2f}, shuffled "
          f"{np.median(cs):.2f}; above 6: real {int((cr > 6).sum())}, shuffled {int((cs > 6).sum())}; strongest:")
    for c in sorted(comb_real, reverse=True)[:5]:
        print(f"  z {c[0]:.1f} at period {c[1]}: {c[2]}")
    best = max(comb_shuf)
    print(f"  strongest shuffled: z {best[0]:.1f} at period {best[1]}: {best[2]}")


if __name__ == "__main__":
    main()
