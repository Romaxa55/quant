"""Shared pieces for the presentation scenes: palette, word-synced timing, coins, icons, real data.

Timing: every scene belongs to one narrated slide. build/words/slide-NN.json holds the word
timestamps of that slide's narration (mlx_whisper), Slide.cue("слово") returns when the word is
spoken, Slide.at(t) waits until then. Scene length = narration + GAP, so the per-slide audio
lines up when the clips are joined.

Pipeline (from presentation/anim, after the narration is cut into build/slides-audio/):
  1. word times:  mlx_whisper --model mlx-community/whisper-large-v3-turbo --language ru
                  --word-timestamps True --output-format json --output-dir ../build/words
                  --output-name slide-NN ../build/slides-audio/slide-NN.mp3   (one file at a time)
  2. render:      uv run manim render -r 1920,1080 --fps 30 --disable_caching
                  --media_dir ../build/manim scenes.py S01Title ... S10Next
  3. join:        uv run python assemble.py
--disable_caching matters: cached partial movies advance scene time by the exact run time
instead of whole frames, which would let animation drift off the spoken words.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from manim import (
    BOLD, DOWN, NORMAL, PI, UL, UP, Arrow, Circle, Dot, FadeOut, FadeTransform, Line,
    ParametricFunction, RoundedRectangle, Scene, Sector, Text, UpdateFromAlphaFunc, ValueTracker,
    VGroup, VMobject, Arc, config, linear, rate_functions, smooth,
)

PRES = Path(__file__).resolve().parent.parent
REPO = PRES.parent
BUILD = PRES / "build"
GAP = 0.6
FONT = "Helvetica Neue"

BG, CARD, CARD2, EDGE = "#191919", "#212121", "#2a2a2a", "#383838"
TEXT, MUTED, GRAYBAR = "#efefef", "#9c9c9c", "#5a5a5a"
BLUE, ORANGE = "#338ced", "#e76624"

config.background_color = BG
# Cached partial movies advance Scene.time by exact run time, not by written frames: no cache.
config.disable_caching = True


def _norm(word: str) -> str:
    return re.sub(r"[^\w%]", "", word.lower().replace("ё", "е"))


def _words(n: int) -> list[tuple[str, float, float]]:
    data = json.loads((BUILD / "words" / f"slide-{n:02d}.json").read_text())
    return [(_norm(w["word"]), float(w["start"]), float(w["end"]))
            for seg in data["segments"] for w in seg.get("words", [])]


def audio_seconds(n: int) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(BUILD / "slides-audio" / f"slide-{n:02d}.mp3")],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


# The narration speaks these runs' numbers (95 of 100, 81.5%, 16 thousand rounds, >20 sigma), so the
# scenes read exactly these files, not whatever run is newest.
BELL_RUN = "20261206-024355-bell-qi_Tuna-9.json"
CHSH_RUN = "20261206-024446-chsh-qi_Tuna-9.json"


def _run(name: str) -> dict:
    return json.loads((REPO / "runs" / name).read_text())


BELL = _run(BELL_RUN)["counts"][0]
_CHSH = _run(CHSH_RUN)
CHSH_COUNTS: list[dict[str, int]] = _CHSH["counts"]
CHSH_WINS = [c.get("01", 0) + c.get("10", 0) if i == 3 else c.get("00", 0) + c.get("11", 0)
             for i, c in enumerate(CHSH_COUNTS)]
CHSH_SHOTS = [sum(c.values()) for c in CHSH_COUNTS]
CHSH_TOTAL = sum(CHSH_SHOTS)
WIN = sum(CHSH_WINS) / CHSH_TOTAL
Z = float(_CHSH["metrics"]["z"] or 0.0)
if Z <= 20:
    raise ValueError(f"{CHSH_RUN}: z={Z} — the narration claims a violation by more than 20 sigma")
CLASSICAL = 0.75
QUANTUM = math.cos(math.pi / 8) ** 2


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}".replace(".", ",") + "%"


def num(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def T(s: str, size: float = 32, color: str = TEXT, bold: bool = False, **kw) -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=BOLD if bold else NORMAL, **kw)


def header(s: str) -> Text:
    return T(s, 40, bold=True).to_corner(UL, buff=0.55)


def pill(s: str, stroke: str = MUTED, size: float = 28, color: str = TEXT) -> VGroup:
    t = T(s, size, color)
    h = t.height + 0.38
    box = RoundedRectangle(corner_radius=h / 2, width=t.width + 0.7, height=h, stroke_color=stroke,
                           stroke_width=3, fill_color=CARD, fill_opacity=1)
    return VGroup(box, t.move_to(box))


def check_mark(color: str = BLUE, size: float = 0.42, width: float = 10) -> VMobject:
    m = VMobject(stroke_color=color, stroke_width=width)
    m.set_points_as_corners([[-0.5, 0.02, 0], [-0.14, -0.36, 0], [0.5, 0.4, 0]])
    return m.scale(size)


def cross_mark(color: str = MUTED, size: float = 0.38, width: float = 10) -> VGroup:
    g = VGroup(Line([-0.5, -0.5, 0], [0.5, 0.5, 0]), Line([-0.5, 0.5, 0], [0.5, -0.5, 0]))
    return g.set_stroke(color, width).scale(size)


def person(color: str = TEXT, scale: float = 1.0) -> VGroup:
    head = Circle(radius=0.2, stroke_width=0, fill_color=color, fill_opacity=1).shift(UP * 0.34)
    body = Sector(radius=0.38, angle=PI, start_angle=0, stroke_width=0, fill_color=color,
                  fill_opacity=1)
    body.move_to([0, -0.12, 0])
    return VGroup(head, body).scale(scale)


def card(label: str | None = None, w: float = 0.62, h: float = 0.86) -> VGroup:
    box = RoundedRectangle(corner_radius=0.08, width=w, height=h, stroke_color=MUTED,
                           stroke_width=3, fill_color=CARD2, fill_opacity=1)
    g = VGroup(box)
    if label is not None:
        g.add(T(label, 40, bold=True).move_to(box))
    return g


def answer(label: str, color: str = BLUE) -> VGroup:
    ring = Circle(radius=0.33, stroke_color=color, stroke_width=5, fill_color=CARD2, fill_opacity=1)
    return VGroup(ring, T(label, 34, bold=True).move_to(ring))


def room(name: str, center, w: float = 4.2, h: float = 2.6) -> VGroup:
    c = np.array(center, dtype=float)
    box = RoundedRectangle(corner_radius=0.25, width=w, height=h, stroke_color=EDGE,
                           stroke_width=3, fill_color=CARD, fill_opacity=1).move_to(c)
    fig = person(TEXT).move_to(c + np.array([-w / 2 + 0.75, 0.3, 0]))
    lab = T(name, 28, bold=True).move_to(c + np.array([-w / 2 + 0.75, -0.65, 0]))
    return VGroup(box, fig, lab)


def chip(size: float = 1.6, color: str = BLUE) -> VGroup:
    body = RoundedRectangle(corner_radius=0.12 * size, width=size, height=size, stroke_color=color,
                            stroke_width=4, fill_color=CARD2, fill_opacity=1)
    qubits = VGroup(*[Dot(radius=0.075 * size, color=color) for _ in range(9)])
    qubits.arrange_in_grid(3, 3, buff=0.17 * size).move_to(body)
    pins = VGroup()
    e, pin = size / 2, 0.14 * size
    for k in (-0.28, 0.0, 0.28):
        o = k * size
        pins.add(Line([o, e, 0], [o, e + pin, 0]), Line([o, -e, 0], [o, -e - pin, 0]),
                 Line([e, o, 0], [e + pin, o, 0]), Line([-e, o, 0], [-e - pin, o, 0]))
    pins.set_stroke(color, 4)
    return VGroup(pins, body, qubits)


def lock(color: str = BLUE, scale: float = 1.0) -> VGroup:
    shackle = Arc(radius=0.24, start_angle=0, angle=PI, stroke_color=color, stroke_width=7)
    shackle.shift(UP * 0.12)
    legs = VGroup(Line([-0.24, 0.12, 0], [-0.24, -0.05, 0]),
                  Line([0.24, 0.12, 0], [0.24, -0.05, 0])).set_stroke(color, 7)
    body = RoundedRectangle(corner_radius=0.08, width=0.72, height=0.56, fill_color=color,
                            fill_opacity=1, stroke_width=0).shift(DOWN * 0.3)
    hole = Dot([0, -0.27, 0], radius=0.06, color=CARD)
    return VGroup(shackle, legs, body, hole).scale(scale)


def dice(color: str = BLUE, scale: float = 1.0) -> VGroup:
    box = RoundedRectangle(corner_radius=0.12, width=0.8, height=0.8, stroke_color=color,
                           stroke_width=6, fill_color=CARD2, fill_opacity=1)
    pts = [(-0.2, 0.2), (0.2, -0.2), (0, 0), (-0.2, -0.2), (0.2, 0.2)]
    return VGroup(box, *[Dot([x, y, 0], radius=0.065, color=color) for x, y in pts]).scale(scale)


def wave(a, b, phase: float, amp: float = 0.13, waves: float = 4, color: str = BLUE,
         opacity: float = 0.75) -> ParametricFunction:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    d = b - a
    n = np.array([-d[1], d[0], 0.0]) / max(np.linalg.norm(d), 1e-9)
    return ParametricFunction(
        lambda t: a + d * t + n * amp * math.sin(2 * math.pi * waves * t + phase) * math.sin(math.pi * t),
        t_range=(0, 1, 0.01), stroke_color=color, stroke_width=4, stroke_opacity=opacity)


def pointer(center, deg: float, color: str = TEXT, r0: float = 0.0, r1: float = 0.72,
            width: float = 6) -> Arrow:
    """Measurement direction: deg from vertical, clockwise (Bloch angle in the x-z plane)."""
    c = np.array(center, dtype=float)
    u = np.array([math.sin(math.radians(deg)), math.cos(math.radians(deg)), 0.0])
    return Arrow(c + u * r0, c + u * r1, buff=0, stroke_width=width, color=color,
                 max_tip_length_to_length_ratio=0.3, max_stroke_width_to_length_ratio=20)


class Coin(VGroup):
    """A coin seen face-on. phase 0 shows "0", phase pi shows "1"; spinning squeezes it sideways."""

    def __init__(self, r: float = 1.0, rim: str = BLUE, at=(0, 0, 0), speed: float = 0.0):
        super().__init__()
        self.r, self.rim = r, rim
        self.pos = np.array([*list(at), 0.0, 0.0][:3], dtype=float)
        self.speed = speed
        self.phase = 0.0
        self.faces = [self._face("0"), self._face("1")]
        self.body = self.faces[0].copy()
        self.add(self.body)
        self._redraw()
        self.add_updater(lambda m, dt: m._tick(dt))

    def _face(self, label: str) -> VGroup:
        r = self.r
        disc = Circle(radius=r, stroke_color=self.rim, stroke_width=max(3, 7 * r), fill_color=CARD2,
                      fill_opacity=1)
        ring = Circle(radius=r * 0.8, stroke_color=self.rim, stroke_width=max(1.5, 2.5 * r),
                      stroke_opacity=0.45)
        return VGroup(disc, ring, T(label, 96 * r, bold=True))

    def _tick(self, dt: float) -> None:
        if self.speed:
            self.phase += self.speed * dt
        self._redraw()

    def _redraw(self) -> None:
        c = math.cos(self.phase)
        face = self.faces[0 if c >= 0 else 1]
        self.body.become(face.copy().stretch(max(abs(c), 0.03), 0).move_to(self.pos))

    def spin(self, speed: float = 9.0, run_time: float = 0.4) -> UpdateFromAlphaFunc:
        st: dict = {}

        def upd(_m, a):
            if not st:
                st["s0"] = self.speed
            self.speed = st["s0"] + (speed - st["s0"]) * a

        return UpdateFromAlphaFunc(ValueTracker(0), upd, run_time=run_time, rate_func=smooth)

    def settle(self, result: int, run_time: float = 0.6, advance: float = 1.2,
               rate=rate_functions.ease_out_cubic) -> UpdateFromAlphaFunc:
        """Stop on face `result`, turning at least `advance` radians more (decelerating)."""
        st: dict = {}

        def upd(_m, a):
            if not st:
                self.speed = 0.0
                p0 = self.phase
                k = math.ceil((p0 + advance) / math.pi)
                if k % 2 != result:
                    k += 1
                st.update(p0=p0, target=k * math.pi)
            self.phase = st["p0"] + (st["target"] - st["p0"]) * rate(a)

        return UpdateFromAlphaFunc(ValueTracker(0), upd, run_time=run_time, rate_func=linear)

    def move(self, target, run_time: float = 0.8) -> UpdateFromAlphaFunc:
        st: dict = {}
        goal = np.array(target, dtype=float)

        def upd(_m, a):
            if not st:
                st["p0"] = self.pos.copy()
            self.pos = st["p0"] + (goal - st["p0"]) * a

        return UpdateFromAlphaFunc(ValueTracker(0), upd, run_time=run_time, rate_func=smooth)


def swap(old, new) -> FadeTransform:
    return FadeTransform(old, new)


class Slide(Scene):
    N = 0

    def setup(self) -> None:
        self.words = _words(self.N)
        self.total = audio_seconds(self.N) + GAP

    def cue(self, word: str, after: float = 0.0, end: bool = False) -> float:
        key = _norm(word)
        if not key:
            raise ValueError(f"cue {word!r} has no letters or digits")
        for w, s, e in self.words:
            if s >= after - 1e-6 and w.startswith(key):
                return e if end else s
        raise KeyError(f"slide {self.N}: word {word!r} not found after {after:.2f}s")

    def at(self, t: float) -> None:
        dt = t - self.time
        if dt < -0.15:
            print(f"[slide {self.N}] late by {-dt:.2f}s for t={t:.2f}", file=sys.stderr)
        if dt > 1.0 / config.frame_rate:
            self.wait(dt)

    def play_at(self, t: float, *anims, **kw) -> None:
        self.at(t)
        self.play(*anims, **kw)

    def ticker(self) -> ValueTracker:
        if not hasattr(self, "_ticker"):
            self._ticker = ValueTracker(0.0)
            self._ticker.add_updater(lambda m, dt: m.increment_value(dt))
            self.add(self._ticker)
        return self._ticker

    def outro(self) -> None:
        self.at(self.total - 0.5)
        mobs = [m for m in self.mobjects if not isinstance(m, ValueTracker)]
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=0.4)
        self.at(self.total)
