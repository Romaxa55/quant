"""Radio from Tuna-9's shots: a waterfall (spectrogram) and sound files of one qubit's outcome stream.

uv run --with matplotlib python scripts/noise_radio.py RUN.json --bit 0 --tone XY,YX,YY --blind XX,ZZ [--out DIR]

Every saved shot is one sample: the outcome (0/1) of classical bit --bit, in the order the backend returned the shots.
One shot on Tuna-9 lasts about SHOT_US (QI job times), so a 131072-shot circuit is about 55 s of "air" sampled at about
2.4 kHz; frequencies are the apparent (aliased) ones. Circuits whose name ends with one of --tone are played one after
another, then the same for --blind (circuits where this note is absent, for comparison; each program has a note of
its own, so they are not blind to anything, only elsewhere). Writes into --out:
  waterfall.png      average spectrum (white noise = 1) and two waterfalls on one colour scale, zoomed on the tone
  tone-raw.wav       the --tone circuits as they are (hiss: the tone is a few percent of the outcome probability)
  tone-tuned.wav     the same through a narrow band around the tone (a receiver tuned to it)
  blind-tuned.wav    the --blind circuits through the same band
"""

from __future__ import annotations

import argparse
import ast
import json
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qlab import fdnc as F  # noqa: E402

SHOT_US = 420.0
WINDOW = 8192  # shots per waterfall column (about 3.4 s): the tone stands about 6x above white noise in one window
HOP = 2048
ZOOM_HZ = 40.0
BAND_HZ = 3.0
AUDIO_RATE = 8000
DRIFT = 1e-3  # cycles/shot: below this is drift, not a tone


def streams(path: str, bit: int, suffixes: list[str]) -> list[tuple[str, np.ndarray]]:
    data = json.load(open(path))
    meta = data.get("meta", {})
    names = meta.get("circuits") or meta.get("settings")
    if isinstance(names, str):
        names = ast.literal_eval(names)
    out = []
    for suffix in suffixes:
        for name, s in zip(names, data["shots"], strict=False):
            if name.endswith(suffix) and "bits_b64" in s:
                out.append((name, F.unpack(s)[:, bit].astype(float)))
                break
        else:
            raise SystemExit(f"no circuit ending with {suffix!r} in {path}")
    return out


def white(x: np.ndarray) -> np.ndarray:
    p = x.mean()
    return (x - p) / np.sqrt(p * (1 - p))


def waterfall(xs: list[np.ndarray], rate: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols, times, t0 = [], [], 0.0
    freqs = np.fft.rfftfreq(WINDOW, 1 / rate)
    keep = (freqs >= lo) & (freqs <= hi)
    for x in xs:
        y = white(x)
        for start in range(0, y.size - WINDOW + 1, HOP):
            cols.append(np.abs(np.fft.rfft(y[start:start + WINDOW])) ** 2 / WINDOW)
            times.append(t0 + (start + WINDOW / 2) / rate)
        t0 += y.size / rate
    return np.array(times), freqs[keep], np.array(cols)[:, keep].T


def tuned(xs: list[np.ndarray], f0: float, rate: float) -> np.ndarray:
    y = np.concatenate([white(x) for x in xs])
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(y.size, 1 / rate)
    spec[np.abs(freqs - f0) > BAND_HZ] = 0
    return np.fft.irfft(spec, n=y.size)


def write_wav(path: Path, y: np.ndarray, rate: float, peak: float | None = None) -> None:
    t = np.arange(y.size) / rate
    u = np.interp(np.arange(int(t[-1] * AUDIO_RATE)) / AUDIO_RATE, t, y)
    u = u / (peak if peak else np.abs(u).max()) * 0.8
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes((np.clip(u, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bit", type=int, default=0)
    ap.add_argument("--tone", required=True, help="comma-separated circuit-name endings that carry the tone")
    ap.add_argument("--blind", required=True, help="comma-separated circuit-name endings to compare with (this note absent there)")
    ap.add_argument("--label", default="", help="who is listened to, e.g. 'q4'")
    ap.add_argument("--out", default="/tmp/qlab-radio")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rate = 1e6 / SHOT_US
    tone, blind = streams(a.run, a.bit, a.tone.split(",")), streams(a.run, a.bit, a.blind.split(","))
    n = min(x.size for _, x in tone + blind)
    avg_t = np.mean([np.abs(np.fft.rfft(white(x[:n]))[1:]) ** 2 / n for _, x in tone], axis=0)
    avg_b = np.mean([np.abs(np.fft.rfft(white(x[:n]))[1:]) ** 2 / n for _, x in blind], axis=0)
    freqs = np.arange(1, avg_t.size + 1) / n * rate
    low = int(DRIFT * n)
    f0 = float(freqs[low + int(np.argmax(avg_t[low:]))])
    lo, hi = max(0.0, f0 - ZOOM_HZ), min(rate / 2, f0 + ZOOM_HZ)
    tt, ff, pt = waterfall([x for _, x in tone], rate, lo, hi)
    tb, fb, pb = waterfall([x for _, x in blind], rate, lo, hi)
    vmax = float(np.percentile(pt, 99.9))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                         "ytick.color": "#555", "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.6], width_ratios=[len(tt), max(len(tb), 1)])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(freqs, avg_t, lw=1, color="#1f4e8c", label="схемы с тоном: " + ", ".join(nm for nm, _ in tone))
    ax.plot(freqs, avg_b, lw=1, color="#9a9a9a", label="схемы для сравнения: " + ", ".join(nm for nm, _ in blind))
    ax.axhline(1, color="#bbb", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(0, rate / 2)
    ax.set_xlabel("видимая частота, Гц (выстрел ≈ 420 мкс, частоты свёрнуты)")
    ax.set_ylabel("мощность, × белого шума")
    ax.set_title(f"Эфир {a.label} на Tuna-9: средний спектр по записи; тон {f0:.1f} Гц "
                 f"({f0 / rate:.5f} цикла на выстрел), {avg_t[low:].max():.0f}× белого шума", loc="left")
    ax.legend(frameon=False, loc="upper right")
    for k, (t, f, pw, title) in enumerate(((tt, ff, pt, "схемы с тоном"), (tb, fb, pb, "схемы для сравнения"))):
        axw = fig.add_subplot(gs[1, k])
        im = axw.pcolormesh(t, f, pw, shading="nearest", cmap="Blues", vmin=0, vmax=vmax, rasterized=True)
        axw.set_title(f"водопад: {title}", loc="left")
        axw.set_xlabel("время записи, с (схемы подряд)")
        if k == 0:
            axw.set_ylabel("видимая частота, Гц")
    fig.colorbar(im, ax=fig.axes[1:], label="мощность в окне 3.4 с, × белого шума", shrink=0.9)
    fig.savefig(out / "waterfall.png", dpi=130)

    raw = np.concatenate([white(x) for _, x in tone])
    write_wav(out / "tone-raw.wav", raw, rate)
    yt, yb = tuned([x for _, x in tone], f0, rate), tuned([x for _, x in blind], f0, rate)
    peak = float(np.abs(yt).max())
    write_wav(out / "tone-tuned.wav", yt, rate, peak)
    write_wav(out / "blind-tuned.wav", yb, rate, peak)
    print(f"tone at {f0:.2f} Hz ({f0 / rate:.5f} cycles/shot), {avg_t[low:].max():.0f}x white in the average; "
          f"comparison circuits there {avg_b[low + int(np.argmax(avg_t[low:]))]:.1f}x")
    print(f"wrote {out}/waterfall.png, tone-raw.wav ({raw.size / rate:.0f} s), tone-tuned.wav, blind-tuned.wav "
          f"(same loudness scale as tone-tuned)")


if __name__ == "__main__":
    main()
