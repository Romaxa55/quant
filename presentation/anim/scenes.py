"""One animated scene per narrated slide of the CHSH explainer (see kit.py for timing)."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, TAU, UP, UR, Arc, Arrow, Circle, Create, DashedLine, FadeIn, FadeOut,
    GrowArrow, GrowFromCenter, GrowFromEdge, Indicate, LaggedStart, Line, Polygon, Rectangle,
    RoundedRectangle, Square, Transform, ValueTracker, VGroup, Wiggle, always_redraw, smooth,
)

from kit import (
    BELL, BLUE, CARD, CARD2, CHSH_SHOTS, CHSH_TOTAL, CHSH_WINS, CLASSICAL, EDGE, GRAYBAR, MUTED,
    ORANGE, QUANTUM, TEXT, WIN, Z, Coin, Slide, T, answer, card, check_mark, chip, cross_mark, dice,
    header, lock, num, pct, person, pill, plural, pointer, room, swap, wave,
)


class S01Title(Slide):
    N = 1

    def construct(self):
        coin = Coin(r=1.6, at=(4.3, 0.35), speed=4.5)
        title = T("Квантовый\nкомпьютер", 84, bold=True)
        title.to_edge(LEFT, buff=0.9).set_y(1.75)
        self.play(FadeIn(title, shift=UP * 0.3), FadeIn(coin), run_time=0.9)

        sub = T("что он умеет такого,\nчего не может обычный компьютер", 34, MUTED)
        sub.next_to(title, DOWN, buff=0.5, aligned_edge=LEFT)
        self.play_at(self.cue("главное"), FadeIn(sub, shift=UP * 0.2), run_time=0.7)

        no_math = pill("без формул")
        no_math.next_to(sub, DOWN, buff=0.6, aligned_edge=LEFT)
        self.play_at(self.cue("без"), FadeIn(no_math, shift=UP * 0.15), run_time=0.5)

        real = pill("опыт на настоящем квантовом процессоре", stroke=BLUE)
        real.next_to(no_math, DOWN, buff=0.25, aligned_edge=LEFT)
        self.play_at(self.cue("настоящим"), FadeIn(real, shift=UP * 0.15), run_time=0.5)

        where = T("Tuna-9 · Нидерланды", 24, MUTED).next_to(coin, DOWN, buff=0.45)
        self.play_at(self.cue("квантовом"), FadeIn(where), run_time=0.5)
        self.outro()


class S02BitQubit(Slide):
    N = 2

    def construct(self):
        lx, rx = -3.6, 3.6
        divider = Line([0, 3.1, 0], [0, -3.5, 0], stroke_color=EDGE, stroke_width=3)
        h_bit = T("Бит", 48, bold=True).move_to([lx, 2.95, 0])
        s_bit = T("обычный компьютер", 26, MUTED).next_to(h_bit, DOWN, buff=0.15)
        self.play(FadeIn(h_bit, shift=UP * 0.2), FadeIn(s_bit), Create(divider), run_time=0.8)

        bit = Coin(r=1.25, rim=MUTED, at=(lx, 0.3))
        self.play_at(self.cue("бит", after=2.0), FadeIn(bit, scale=0.9), run_time=0.5)
        cap_bit = T("лежит на столе", 30, MUTED).move_to([lx, -1.7, 0])
        self.play_at(self.cue("лежит"), FadeIn(cap_bit), run_time=0.4)
        self.play_at(self.cue("орел"), bit.settle(0, 0.5, advance=3.5, rate=smooth))
        self.play_at(self.cue("решка"), bit.settle(1, 0.5, advance=0.5, rate=smooth))
        new_cap = T("либо 0, либо 1 — точно", 30, MUTED).move_to(cap_bit)
        self.play_at(self.cue("ноль"), swap(cap_bit, new_cap), bit.settle(0, 0.4, advance=0.5, rate=smooth),
                     run_time=0.4)
        cap_bit = new_cap
        self.play_at(self.cue("единица"), bit.settle(1, 0.5, advance=0.5, rate=smooth))

        h_q = T("Кубит", 48, bold=True).move_to([rx, 2.95, 0])
        s_q = T("квантовый компьютер", 26, MUTED).next_to(h_q, DOWN, buff=0.15)
        qubit = Coin(r=1.25, rim=BLUE, at=(rx, 0.3))
        self.play_at(self.cue("кубит"), FadeIn(h_q, shift=UP * 0.2), FadeIn(s_q),
                     FadeIn(qubit, scale=0.9), run_time=0.6)
        cap_q = T("крутится", 30, MUTED).move_to([rx, -1.7, 0])
        self.play_at(self.cue("крутится"), qubit.spin(9, 0.6), FadeIn(cap_q), run_time=0.6)
        new_q = T("ещё не 0 и не 1", 30, MUTED).move_to(cap_q)
        self.play_at(self.cue("еще"), swap(cap_q, new_q), run_time=0.4)
        cap_q = new_q

        rows = VGroup()
        for i, lab in enumerate(("0", "1")):
            y = -2.55 - 0.62 * i
            key = T(lab, 28, bold=True).move_to([1.45, y, 0])
            track = RoundedRectangle(corner_radius=0.08, width=3.6, height=0.32, stroke_width=0,
                                     fill_color=CARD2, fill_opacity=1).move_to([3.7, y, 0])
            fill = RoundedRectangle(corner_radius=0.08, width=1.8, height=0.32, stroke_width=0,
                                    fill_color=BLUE, fill_opacity=1)
            fill.move_to(track.get_left() + RIGHT * 0.9)
            val = T("50%", 26).next_to(track, RIGHT, buff=0.2)
            rows.add(VGroup(key, track, fill, val))
        new_q = T("у неё есть только шансы", 30, MUTED).move_to(cap_q)
        self.play_at(self.cue("шансы"), swap(cap_q, new_q),
                     LaggedStart(*[FadeIn(r[:2]) for r in rows], lag_ratio=0.2), run_time=0.5)
        cap_q = new_q
        self.play(*[GrowFromEdge(r[2], LEFT) for r in rows], *[FadeIn(r[3]) for r in rows],
                  run_time=0.6)

        ring = Circle(radius=1.55, stroke_color=TEXT, stroke_width=5).move_to([rx, 0.3, 0])
        new_q = T("измеряем", 30).move_to(cap_q)
        self.play_at(self.cue("измеряем"), Create(ring), swap(cap_q, new_q), run_time=0.5)
        cap_q = new_q
        self.play_at(self.cue("падает"), qubit.settle(1, 0.9, advance=2.6), FadeOut(ring),
                     run_time=0.9)
        new_q = T("выпало 1 — случайно", 30).move_to(cap_q)
        self.play_at(self.cue("случайная"), swap(cap_q, new_q), Indicate(rows[1][0], color=BLUE),
                     run_time=0.6)
        self.outro()


class S03Entangled(Slide):
    N = 3

    def construct(self):
        a = Coin(r=1.1, rim=BLUE, at=(-2.7, 0.9))
        b = Coin(r=1.1, rim=BLUE, at=(2.7, 0.9))
        self.play(FadeIn(a, scale=0.9), FadeIn(b, scale=0.9), run_time=0.6)
        self.play_at(self.cue("возьмем"), a.spin(9), b.spin(9), run_time=0.5)

        tick = self.ticker()
        link = always_redraw(lambda: wave(a.pos + RIGHT * 1.25, b.pos + LEFT * 1.25,
                                          tick.get_value() * 7, amp=0.14, waves=3))
        tag = T("запутаны", 28, MUTED).move_to([0, 1.65, 0])
        self.play_at(self.cue("запутаем"), Create(link), FadeIn(tag), run_time=0.7)

        slots = [-0.9, -0.3, 0.3, 0.9]
        results = VGroup()
        t0 = self.cue("падают")
        for i, bit in enumerate([1, 0, 1, 1]):
            self.play_at(t0 + 0.6 * i, a.settle(bit, 0.3, advance=0.9), b.settle(bit, 0.3, advance=0.9),
                         run_time=0.3)
            digits = [T(str(bit), 36, bold=True).move_to(c.pos + np.array([slots[i], -1.75, 0]))
                      for c in (a, b)]
            results.add(*digits)
            self.play(*[FadeIn(d, shift=UP * 0.15) for d in digits], run_time=0.13)
            if i < 3:
                self.play(a.spin(9, 0.1), b.spin(9, 0.1), run_time=0.1)
        same = T("каждый раз одинаково", 26, MUTED).move_to([0, -1.75, 0])
        self.play(FadeIn(same), run_time=0.3)

        self.play_at(self.cue("проверили"), FadeOut(VGroup(a, b, link, tag, results, same)),
                     run_time=0.3)
        keys = ["00", "11", "01", "10"]
        vals = [BELL.get(k, 0) for k in keys]
        shots = sum(BELL.values())
        base_y, unit, xs = -2.0, 3.5 / max(vals), [-3.3, -1.1, 1.1, 3.3]
        grow = ValueTracker(0)

        def bars():
            g = VGroup()
            for x, v, key in zip(xs, vals, keys):
                h = max(v * unit * grow.get_value(), 0.002)
                color = BLUE if key in ("00", "11") else GRAYBAR
                g.add(RoundedRectangle(corner_radius=min(0.06, h / 2), width=1.25, height=h,
                                       stroke_width=0, fill_color=color, fill_opacity=1)
                      .move_to([x, base_y + h / 2, 0]))
            return g

        bar_mob = always_redraw(bars)
        baseline = Line([-4.4, base_y, 0], [4.4, base_y, 0], stroke_color=EDGE, stroke_width=3)
        key_txt = VGroup(*[T(k, 32, bold=True).move_to([x, base_y - 0.42, 0]) for x, k in zip(xs, keys)])
        kind = VGroup(*[T("совпали" if k in ("00", "11") else "разные", 22, MUTED)
                        .move_to([x, base_y - 0.85, 0]) for x, k in zip(xs, keys)])
        title = T(f"настоящий чип Tuna-9 · {num(shots)} измерений пары", 26, MUTED).move_to([0, 3.15, 0])
        self.add(bar_mob)
        self.play(FadeIn(title), Create(baseline), FadeIn(key_txt), FadeIn(kind), run_time=0.3)
        self.play(grow.animate.set_value(1), run_time=0.9, rate_func=smooth)
        bar_mob.clear_updaters()
        values = VGroup(*[T(num(v), 28).next_to([x, base_y + v * unit, 0], UP, buff=0.12)
                          for x, v in zip(xs, vals)])
        self.play(FadeIn(values), run_time=0.3)
        match = (BELL.get("00", 0) + BELL.get("11", 0)) / shots
        big = T(f"совпали в {pct(match)} случаев", 40, bold=True).move_to([0, 2.45, 0])
        self.play_at(self.cue("95"), FadeIn(big, shift=UP * 0.2), run_time=0.5)

        chart = VGroup(bar_mob, baseline, key_txt, kind, values, title, big)
        sk = person(MUTED, 1.3).move_to([-5.4, 0.1, 0])
        sk_lab = T("скептик", 24, MUTED).next_to(sk, DOWN, buff=0.15)
        self.play_at(self.cue("скептик"), FadeOut(chart), FadeIn(sk), FadeIn(sk_lab), run_time=0.5)
        quote = T("«Подделка! Монетки просто\nзаранее договорились»", 38)
        bubble = RoundedRectangle(corner_radius=0.3, width=quote.width + 1.0, height=quote.height + 0.8,
                                  stroke_color=MUTED, stroke_width=3, fill_color=CARD, fill_opacity=1)
        bubble.move_to([1.0, 0.5, 0])
        quote.move_to(bubble)
        tail = Polygon(
            bubble.get_left() + UP * 0.05 + RIGHT * 0.05, bubble.get_left() + DOWN * 0.4 + RIGHT * 0.05,
            sk.get_right() + UP * 0.25 + RIGHT * 0.15, stroke_color=MUTED, stroke_width=3,
            fill_color=CARD, fill_opacity=1)
        self.play_at(self.cue("скажет"), FadeIn(tail), FadeIn(bubble), FadeIn(quote, shift=UP * 0.1),
                     run_time=0.5)
        self.play_at(self.cue("договорились"), Indicate(quote, color=TEXT, scale_factor=1.06), run_time=0.8)
        test = T("Проверим это игрой", 40, bold=True).move_to([0.8, -2.3, 0])
        self.play_at(self.cue("начинается"), FadeIn(test, shift=UP * 0.2), run_time=0.6)
        self.outro()


class S04Game(Slide):
    N = 4

    def construct(self):
        self.play_at(self.cue("игра"), FadeIn(header("Игра"), shift=UP * 0.2), run_time=0.5)
        ca, cb = np.array([-3.9, -0.1, 0]), np.array([3.9, -0.1, 0])
        ra, rb = room("Алиса", ca, w=4.6), room("Боб", cb, w=4.6)
        self.play_at(self.cue("алиса"), FadeIn(ra, shift=RIGHT * 0.2), run_time=0.5)
        self.play_at(self.cue("боб"), FadeIn(rb, shift=LEFT * 0.2), run_time=0.5)

        wall = Line([0, -1.4, 0], [0, 1.2, 0], stroke_color=MUTED, stroke_width=10)
        nocomm = T("общаться нельзя", 24, MUTED).next_to(wall, DOWN, buff=0.2)
        self.play_at(self.cue("общаться"), Create(wall), FadeIn(nocomm), run_time=0.6)

        judge = person(MUTED, 0.85).move_to([0, 2.3, 0])
        jl = T("судья", 24, MUTED).next_to(judge, RIGHT, buff=0.25)
        self.play_at(self.cue("судья"), FadeIn(judge), FadeIn(jl), run_time=0.5)

        slot_card = [ca + np.array([0.25, 0.3, 0]), cb + np.array([0.25, 0.3, 0])]
        slot_ans = [ca + np.array([1.6, 0.3, 0]), cb + np.array([1.6, 0.3, 0])]
        cap = VGroup(*[T("карточка", 22, MUTED).move_to(p + DOWN * 0.9) for p in slot_card],
                     *[T("ответ", 22, MUTED).move_to(p + DOWN * 0.9) for p in slot_ans])
        backs = [card().move_to(judge), card().move_to(judge)]
        self.play_at(self.cue("карточку"), *[c.animate.move_to(p) for c, p in zip(backs, slot_card)],
                     FadeIn(cap[:2]), run_time=0.7)
        faces = [card("0").move_to(slot_card[0]), card("1").move_to(slot_card[1])]
        self.play_at(self.cue("ноль"), swap(backs[0], faces[0]), run_time=0.35)
        self.play_at(self.cue("единицу"), swap(backs[1], faces[1]), run_time=0.35)

        answers = [answer("1").move_to(slot_ans[0]), answer("1").move_to(slot_ans[1])]
        self.play_at(self.cue("отвечает"), *[GrowFromCenter(x) for x in answers], FadeIn(cap[2:]),
                     run_time=0.5)

        rule1 = T("карточки 0·0, 0·1, 1·0  →  ответы должны совпасть", 28)
        rule1.move_to([0, -2.45, 0]).to_edge(LEFT, buff=1.2)
        self.play_at(self.cue("выигрывают"), FadeIn(rule1, shift=UP * 0.15), run_time=0.5)
        win1 = VGroup(check_mark(), T("победа", 26)).arrange(RIGHT, buff=0.2).move_to([5.3, -2.45, 0])
        self.play_at(self.cue("совпали"), Create(win1[0]), FadeIn(win1[1]),
                     Indicate(VGroup(*answers), color=BLUE), run_time=0.6)

        new_a = card("1").move_to(slot_card[0])
        self.play_at(self.cue("но", after=15.0), swap(faces[0], new_a), FadeOut(win1),
                     *[FadeOut(x) for x in answers], run_time=0.5)
        rule2 = T("карточки 1·1  →  ответы должны различаться", 28)
        rule2.move_to([0, -3.15, 0]).align_to(rule1, LEFT)
        self.play_at(self.cue("единицы"), FadeIn(rule2, shift=UP * 0.15), run_time=0.5)
        answers2 = [answer("0").move_to(slot_ans[0]), answer("1").move_to(slot_ans[1])]
        win2 = VGroup(check_mark(), T("победа", 26)).arrange(RIGHT, buff=0.2).move_to([5.3, -3.15, 0])
        self.play_at(self.cue("различаться"), *[GrowFromCenter(x) for x in answers2], run_time=0.4)
        self.play(Create(win2[0]), FadeIn(win2[1]), run_time=0.4)
        self.outro()


def _strategy_wins() -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    out = []
    for fa, fb in product(product((0, 1), repeat=2), repeat=2):
        w = sum((fa[x] ^ fb[y]) == (x & y) for x in (0, 1) for y in (0, 1)) / 4
        out.append((fa, fb, w))
    return out


class S05Classical(Slide):
    N = 5

    def construct(self):
        self.play(FadeIn(header("Обычная стратегия"), shift=UP * 0.2), run_time=0.5)
        cols = {"cards": -5.3, "ans": -3.45, "res": -1.75}
        ys = [1.0, 0.25, -0.5, -1.25]
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        head = VGroup(T("карточки", 24, MUTED).move_to([cols["cards"], 1.75, 0]),
                      T("ответы", 24, MUTED).move_to([cols["ans"], 1.75, 0]),
                      T("итог", 24, MUTED).move_to([cols["res"], 1.75, 0]))
        cards = VGroup(*[T(f"{x} · {y}", 34, bold=True).move_to([cols["cards"], yy, 0])
                         for (x, y), yy in zip(pairs, ys)])
        self.play(FadeIn(head), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in cards], lag_ratio=0.2),
                  run_time=1.0)

        plan = pill("договорились: всегда отвечать 0")
        plan.to_edge(LEFT, buff=0.55).set_y(2.42)
        self.play_at(self.cue("всегда"), FadeIn(plan, shift=UP * 0.15), run_time=0.5)
        answers = VGroup(*[T("0 · 0", 34).move_to([cols["ans"], yy, 0]) for yy in ys])
        self.play_at(self.cue("0", after=4.0), LaggedStart(*[FadeIn(a) for a in answers], lag_ratio=0.15),
                     run_time=0.6)

        marks = [check_mark().move_to([cols["res"], yy, 0]) for yy in ys[:3]]
        self.play_at(self.cue("выигрывает"), LaggedStart(*[Create(m) for m in marks], lag_ratio=0.45),
                     run_time=1.4)
        hl = RoundedRectangle(corner_radius=0.12, width=5.0, height=0.62, stroke_color=MUTED,
                              stroke_width=2, fill_color=CARD2, fill_opacity=1)
        hl.move_to([(cols["cards"] + cols["res"]) / 2, ys[3], 0])
        lose = cross_mark(TEXT).move_to([cols["res"], ys[3], 0])
        self.at(self.cue("проигрывает"))
        self.add(hl)
        self.bring_to_back(hl)
        self.play(FadeIn(hl), Create(lose), run_time=0.5)
        note = T("при 1 · 1 нужны разные ответы", 22, MUTED).next_to(hl, DOWN, buff=0.2)
        self.play_at(self.cue("единицы"), FadeIn(note), run_time=0.4)
        result = T("3 из 4  =  75%", 46, bold=True).move_to([0, -2.75, 0]).to_edge(LEFT, buff=0.9)
        self.play_at(self.cue("это", after=10.5), FadeIn(result, shift=UP * 0.2), run_time=0.5)

        base_y, top_h, x0, step, bw = -2.6, 4.5, 1.0, 0.335, 0.2
        caption = T("все 16 возможных договорённостей", 26, MUTED).move_to([3.55, 2.7, 0])
        baseline = Line([0.8, base_y, 0], [6.45, base_y, 0], stroke_color=EDGE, stroke_width=3)
        top_line = DashedLine([0.8, base_y + top_h, 0], [6.45, base_y + top_h, 0], stroke_color=EDGE,
                              stroke_width=2, dash_length=0.08)
        lab0 = T("0%", 20, MUTED).next_to(baseline, LEFT, buff=0.15)
        lab100 = T("100%", 20, MUTED).next_to(top_line, LEFT, buff=0.15)
        ceil_y = base_y + top_h * CLASSICAL
        ceiling = DashedLine([0.8, ceil_y, 0], [6.45, ceil_y, 0], stroke_color=TEXT, stroke_width=4,
                             dash_length=0.14)
        ceil_lab = T("75% — потолок", 26).move_to([0, ceil_y + 0.3, 0]).align_to(baseline, RIGHT)
        self.play_at(self.cue("математически"), FadeIn(caption), Create(baseline), FadeIn(top_line),
                     FadeIn(lab0), FadeIn(lab100), Create(ceiling), FadeIn(ceil_lab), run_time=0.8)

        bars = VGroup()
        for i, (fa, fb, w) in enumerate(_strategy_wins()):
            color = BLUE if (fa, fb) == ((0, 0), (0, 0)) else GRAYBAR
            h = top_h * w
            bars.add(RoundedRectangle(corner_radius=0.05, width=bw, height=h, stroke_width=0,
                                      fill_color=color, fill_opacity=1)
                     .move_to([x0 + step * i + bw / 2, base_y + h / 2, 0]))
        self.play_at(self.cue("никакая"), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12),
                     run_time=2.6)
        self.play_at(self.cue("потолок"), Indicate(ceil_lab, color=TEXT, scale_factor=1.12),
                     ceiling.animate.set_stroke(width=7), Indicate(result, color=TEXT, scale_factor=1.06),
                     run_time=0.9)
        self.outro()


class S06Quantum(Slide):
    N = 6

    def construct(self):
        ca, cb = np.array([-3.75, 0.25, 0]), np.array([3.75, 0.25, 0])
        ra, rb = room("Алиса", ca, w=4.4), room("Боб", cb, w=4.4)
        wall = Line([0, -1.05, 0], [0, 1.55, 0], stroke_color=MUTED, stroke_width=10)
        hd = header("Квантовая стратегия")
        self.play(FadeIn(hd, shift=UP * 0.2), FadeIn(ra), FadeIn(rb), Create(wall), run_time=0.8)

        a = Coin(r=0.42, at=(-0.8, 2.45))
        b = Coin(r=0.42, at=(0.8, 2.45))
        tick = self.ticker()
        link = always_redraw(lambda: wave(a.pos + RIGHT * 0.48, b.pos + LEFT * 0.48,
                                          tick.get_value() * 7, amp=0.08, waves=2))
        self.play_at(self.cue("кубиту"), FadeIn(a), FadeIn(b), Create(link), run_time=0.5)
        self.play(a.spin(9, 0.3), b.spin(9, 0.3), run_time=0.3)
        coin_a, coin_b = ca + np.array([1.3, 0.3, 0]), cb + np.array([1.3, 0.3, 0])
        self.play_at(self.cue("пары"), a.move(coin_a, 1.0), b.move(coin_b, 1.0), FadeOut(link), run_time=1.0)

        cards = [card("1").move_to(ca + np.array([-0.15, 0.3, 0])),
                 card("0").move_to(cb + np.array([-0.15, 0.3, 0]))]
        self.play_at(self.cue("карточку"), *[FadeIn(c, shift=DOWN * 0.2) for c in cards], run_time=0.5)

        rings = [Circle(radius=0.6, stroke_color=MUTED, stroke_width=3).move_to(p) for p in (coin_a, coin_b)]
        ang_a, ang_b = ValueTracker(0), ValueTracker(0)
        ptr_a = always_redraw(lambda: pointer(coin_a, ang_a.get_value(), BLUE, 0.47, 0.9))
        ptr_b = always_redraw(lambda: pointer(coin_b, ang_b.get_value(), TEXT, 0.47, 0.9))
        self.play_at(self.cue("измеряет"), *[Create(r) for r in rings], FadeIn(ptr_a), FadeIn(ptr_b),
                     run_time=0.5)
        leg_a = T("угол Алисы:  0 → 0°,  1 → 90°", 22, MUTED).move_to([ca[0], -1.5, 0])
        leg_b = T("угол Боба:  0 → 45°,  1 → −45°", 22, MUTED).move_to([cb[0], -1.5, 0])
        self.play_at(self.cue("углом"), ang_a.animate.set_value(90), ang_b.animate.set_value(45),
                     FadeIn(leg_a), FadeIn(leg_b), run_time=0.7)
        self.play(a.settle(1, 0.6, advance=1.8), b.settle(1, 0.6, advance=1.8), run_time=0.6)

        sig = Arrow([-1.4, -2.25, 0], [1.4, -2.25, 0], buff=0, stroke_width=5, color=MUTED)
        no = cross_mark(TEXT, 0.5).move_to(sig)
        no_lab = T("сигналов нет", 24, MUTED).next_to(sig, DOWN, buff=0.2)
        footnote = T("на одном чипе это демонстрация; опыт без лазеек провели в Делфте в 2015 году", 18, MUTED)
        footnote.move_to([0, -3.7, 0])
        self.play_at(self.cue("сигналов"), GrowArrow(sig), run_time=0.4)
        self.play(Create(no), FadeIn(no_lab), FadeIn(footnote), run_time=0.4)

        scene_a = VGroup(ra, rb, wall, a, b, *cards, *rings, ptr_a, ptr_b, leg_a, leg_b, sig, no, no_lab)
        self.play_at(self.cue("квантовая"), FadeOut(scene_a), run_time=0.5)

        panels = VGroup()
        angles = {(0, 0): (0, 45), (0, 1): (0, -45), (1, 0): (90, 45), (1, 1): (90, -45)}
        for i, ((x, y), (ta, tb)) in enumerate(angles.items()):
            cx = -5.25 + 3.5 * i
            box = RoundedRectangle(corner_radius=0.2, width=3.2, height=3.25, stroke_color=EDGE,
                                   stroke_width=3, fill_color=CARD, fill_opacity=1).move_to([cx, 0.85, 0])
            cap = T(f"карточки {x} · {y}", 24, MUTED).move_to([cx, 2.1, 0])
            c = np.array([cx, 1.0, 0])
            dial = Circle(radius=0.72, stroke_color=EDGE, stroke_width=3).move_to(c)
            pa, pb = 90 - ta, 90 - tb
            arc = Arc(radius=0.34, start_angle=math.radians(min(pa, pb)), angle=math.radians(abs(pa - pb)),
                      arc_center=c, stroke_color=MUTED, stroke_width=4)
            arrows = VGroup(pointer(c, ta, BLUE, 0, 0.72), pointer(c, tb, TEXT, 0, 0.72))
            diff = abs(ta - tb)
            l1 = T(f"угол {diff}°", 24).move_to([cx, -0.05, 0])
            p = f"{math.cos(math.radians(diff) / 2) ** 2 * 100:.0f}%" if diff < 90 else f"{math.sin(math.radians(diff) / 2) ** 2 * 100:.0f}%"
            l2 = T(("совпадут в " if diff < 90 else "разойдутся в ") + p, 24, bold=True).move_to([cx, -0.45, 0])
            panels.add(VGroup(box, cap, dial, arc, arrows, l1, l2))
        legend = T("синяя стрелка — Алиса, белая — Боб (углы на сфере Блоха)", 22, MUTED).move_to([0, -1.2, 0])
        self.play_at(self.cue("предсказывает") - 0.4,
                     LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in panels], lag_ratio=0.3),
                     FadeIn(legend), run_time=1.8)
        big = T(f"≈ {QUANTUM * 100:.0f}% побед", 56, bold=True).move_to([0, -2.2, 0])
        self.play_at(self.cue("85"), FadeIn(big, shift=UP * 0.2), run_time=0.5)
        sub = T("больше 75% — потолка любой обычной стратегии", 28, MUTED).move_to([0, -3.1, 0])
        self.play_at(self.cue("больше"), FadeIn(sub), run_time=0.5)
        self.outro()


class S07RealRun(Slide):
    N = 7

    def construct(self):
        ch = chip(2.0).move_to([-4.9, 1.1, 0])
        self.play(FadeIn(header("Опыт на настоящем чипе"), shift=UP * 0.2), FadeIn(ch, scale=0.9),
                  run_time=0.7)
        name = T("Tuna-9", 34, bold=True).move_to([-4.9, -0.65, 0])
        place = T("QuTech · Нидерланды", 24, MUTED).next_to(name, DOWN, buff=0.15)
        self.play_at(self.cue("туна"), FadeIn(name, shift=UP * 0.15), run_time=0.4)
        self.play_at(self.cue("нидерландах"), FadeIn(place), run_time=0.4)

        ys, x0, W = [1.9, 1.25, 0.6, -0.05], -0.5, 5.0
        labels = ["0 · 0", "0 · 1", "1 · 0", "1 · 1"]
        grow = ValueTracker(0)

        def rows():
            g = VGroup()
            f = grow.get_value()
            for y, wins, shots in zip(ys, CHSH_WINS, CHSH_SHOTS):
                ww, lw = W * f * wins / shots, W * f * (shots - wins) / shots
                if ww > 0.01:
                    g.add(RoundedRectangle(corner_radius=0.05, width=ww, height=0.38, stroke_width=0,
                                           fill_color=BLUE, fill_opacity=1).move_to([x0 + ww / 2, y, 0]))
                if lw > 0.04:
                    g.add(RoundedRectangle(corner_radius=0.05, width=lw - 0.03, height=0.38, stroke_width=0,
                                           fill_color=GRAYBAR, fill_opacity=1)
                          .move_to([x0 + ww + 0.03 + (lw - 0.03) / 2, y, 0]))
            return g

        def counter():
            return T(f"раундов: {num(round(CHSH_TOTAL * grow.get_value()))}", 30).to_corner(UR, buff=0.55)

        row_mob, count_mob = always_redraw(rows), always_redraw(counter)
        row_lab = VGroup(*[T(s, 28, bold=True).move_to([-1.45, y, 0]) for s, y in zip(labels, ys)])
        row_head = T("карточки", 22, MUTED).move_to([-1.45, 2.5, 0])
        legend = VGroup(
            Square(0.22, stroke_width=0, fill_color=BLUE, fill_opacity=1), T("победа", 22, MUTED),
            Square(0.22, stroke_width=0, fill_color=GRAYBAR, fill_opacity=1), T("проигрыш", 22, MUTED),
        ).arrange(RIGHT, buff=0.15)
        legend[2].shift(RIGHT * 0.25)
        legend[3].shift(RIGHT * 0.25)
        legend.move_to([x0, 2.5, 0], aligned_edge=LEFT)
        self.at(self.cue("16"))
        self.add(row_mob, count_mob)
        self.play(FadeIn(row_lab), FadeIn(row_head), FadeIn(legend), run_time=0.3)
        self.play(grow.animate.set_value(1), run_time=1.4, rate_func=smooth)
        row_mob.clear_updaters()
        count_mob.clear_updaters()
        rates = VGroup(*[T(pct(w / s), 26).move_to([x0 + W + 0.2, y, 0], aligned_edge=LEFT)
                         for w, s, y in zip(CHSH_WINS, CHSH_SHOTS, ys)])
        self.play(FadeIn(rates), run_time=0.3)

        sx0, SW, sy = -6.2, 12.4, -2.3

        def X(p):
            return sx0 + SW * p

        track = RoundedRectangle(corner_radius=0.1, width=SW, height=0.66, stroke_color=EDGE, stroke_width=2,
                                 fill_color="#242424", fill_opacity=1).move_to([sx0 + SW / 2, sy, 0])
        ticks = VGroup(T("0%", 20, MUTED).move_to([sx0, sy - 0.6, 0]),
                       T("100%", 20, MUTED).move_to([sx0 + SW, sy - 0.6, 0]))
        ours = RoundedRectangle(corner_radius=0.1, width=SW * WIN, height=0.66, stroke_width=0,
                                fill_color=BLUE, fill_opacity=1).move_to([sx0 + SW * WIN / 2, sy, 0])
        ours_lab = T(f"наш чип: {pct(WIN)} побед", 32, bold=True).move_to([sx0 + 0.25, sy, 0], aligned_edge=LEFT)
        self.play_at(self.cue("результат"), FadeIn(track), FadeIn(ticks), run_time=0.4)
        self.play_at(self.cue("81"), GrowFromEdge(ours, LEFT), run_time=1.1)
        self.play(FadeIn(ours_lab, shift=RIGHT * 0.2), run_time=0.4)

        m75 = DashedLine([X(CLASSICAL), sy - 0.33, 0], [X(CLASSICAL), -1.3, 0], stroke_color=TEXT,
                         stroke_width=4, dash_length=0.09)
        l75 = T("75% — потолок обычного мира", 24, MUTED)
        l75.move_to([X(CLASSICAL) - 0.15, -1.28, 0], aligned_edge=RIGHT)
        gain = Rectangle(width=X(WIN) - X(CLASSICAL), height=0.66, stroke_color=TEXT, stroke_width=4,
                         fill_opacity=0).move_to([(X(WIN) + X(CLASSICAL)) / 2, sy, 0])
        self.play_at(self.cue("выше"), Create(m75), FadeIn(l75), run_time=0.6)
        self.play_at(self.cue("потолка"), Create(gain), run_time=0.5)
        self.play(Indicate(gain, color=TEXT, scale_factor=1.15), run_time=0.7)

        z = int(Z)
        sigmas = plural(z, "стандартное отклонение", "стандартных отклонения", "стандартных отклонений")
        line_a = T(f"запас над потолком — {z} {sigmas}", 26).move_to([sx0, -3.45, 0], aligned_edge=LEFT)
        self.play_at(self.cue("запасом"), FadeIn(line_a, shift=UP * 0.1), run_time=0.5)
        line_b = T("— это не случайность", 26, bold=True).next_to(line_a, RIGHT, buff=0.2)
        self.play_at(self.cue("случайностью"), FadeIn(line_b, shift=UP * 0.1), run_time=0.5)

        m85 = Line([X(QUANTUM), sy - 0.33, 0], [X(QUANTUM), -0.62, 0], stroke_color=ORANGE, stroke_width=4)
        l85 = T(f"{pct(QUANTUM)} — квантовый предел", 24, MUTED)
        l85.move_to([X(QUANTUM) - 0.15, -0.6, 0], aligned_edge=RIGHT)
        self.play_at(self.cue("идеальных"), Create(m85), FadeIn(l85), run_time=0.6)
        noise = Rectangle(width=X(QUANTUM) - X(WIN), height=0.66, stroke_color=ORANGE, stroke_width=3,
                          fill_color=ORANGE, fill_opacity=0.18).move_to([(X(QUANTUM) + X(WIN)) / 2, sy, 0])
        noise_lab = T("шум", 22, MUTED).move_to([(X(QUANTUM) + X(WIN)) / 2, sy - 0.6, 0])
        self.play(FadeIn(noise), FadeIn(noise_lab), run_time=0.5)
        self.play_at(self.cue("шума"), Wiggle(ch[2], scale_value=1.15, n_wiggles=8), run_time=1.4)
        self.outro()


class S08Meaning(Slide):
    N = 8

    def construct(self):
        self.play(FadeIn(header("Что это значит?"), shift=UP * 0.2), run_time=0.5)
        pa = person(TEXT, 0.9).move_to([-5.7, 2.0, 0])
        pb = person(TEXT, 0.9).move_to([5.7, 2.0, 0])
        na = T("Алиса", 24, bold=True).next_to(pa, DOWN, buff=0.12)
        nb = T("Боб", 24, bold=True).next_to(pb, DOWN, buff=0.12)
        sig = Arrow([-4.8, 2.0, 0], [4.8, 2.0, 0], buff=0, stroke_width=5, color=MUTED,
                    max_tip_length_to_length_ratio=0.04)
        sig_lab = T("сигнал быстрее света", 26, MUTED).next_to(sig, UP, buff=0.15)
        self.play_at(self.cue("передача"), FadeIn(VGroup(pa, pb, na, nb)), GrowArrow(sig), FadeIn(sig_lab),
                     run_time=0.6)
        no = cross_mark(TEXT, 0.6).move_to(sig)
        new_lab = T("сигналов быстрее света нет", 26, MUTED).move_to(sig_lab)
        self.play_at(self.cue("света"), Create(no), swap(sig_lab, new_lab), run_time=0.5)

        A, B = "011010011010", "011011011010"

        def bits(s, y):
            return VGroup(*[T(ch_, 38, bold=True) for ch_ in s]).arrange(RIGHT, buff=0.45).move_to([0.7, y, 0])

        row_a, row_b = bits(A, 0.6), bits(B, -0.2)
        lab_a = T("Алиса", 26, MUTED).next_to(row_a, LEFT, buff=0.6)
        lab_b = T("Боб", 26, MUTED).next_to(row_b, LEFT, buff=0.6).align_to(lab_a, RIGHT)
        self.play_at(self.cue("алиса"), FadeIn(lab_a), LaggedStart(*[FadeIn(d) for d in row_a], lag_ratio=0.1),
                     run_time=0.9)
        self.play(FadeIn(lab_b), LaggedStart(*[FadeIn(d) for d in row_b], lag_ratio=0.1), run_time=0.9)
        note = T("каждый по отдельности видит просто случайные 0 и 1", 26, MUTED).move_to([0, -0.95, 0])
        self.play_at(self.cue("ничего"), FadeIn(note), run_time=0.5)
        same = [i for i in range(len(A)) if A[i] == B[i]]
        new_note = T("а вместе — совпадают: в обычном мире такой согласованности нет", 26).move_to(note)
        self.play_at(self.cue("согласованность"),
                     *[row_a[i].animate.set_color(BLUE) for i in same],
                     *[row_b[i].animate.set_color(BLUE) for i in same],
                     swap(note, new_note), run_time=0.8)

        def info(icon, title, sub, cx):
            box = RoundedRectangle(corner_radius=0.2, width=4.4, height=1.9, stroke_color=EDGE, stroke_width=3,
                                   fill_color=CARD, fill_opacity=1).move_to([cx, -2.55, 0])
            icon.move_to(box.get_left() + RIGHT * 0.7)
            txt = VGroup(T(title, 26, bold=True), T(sub, 20, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
            txt.next_to(icon, RIGHT, buff=0.3)
            return VGroup(box, icon, txt)

        c1 = info(lock(BLUE, 0.95), "Криптография", "подслушивание\nвыдаёт само себя", -4.6)
        c2 = info(dice(BLUE, 0.95), "Случайность", "доказуемо\nнастоящая", 0.0)
        c3 = info(chip(0.75), "Вычисления", "недоступные\nобычным машинам", 4.6)
        self.play_at(self.cue("криптография"), FadeIn(c1[:2], shift=UP * 0.2), FadeIn(c1[2][0]), run_time=0.5)
        self.play_at(self.cue("подслушивание"), FadeIn(c1[2][1]), run_time=0.4)
        self.play_at(self.cue("доказуемая"), FadeIn(c2, shift=UP * 0.2), run_time=0.5)
        self.play_at(self.cue("больших"), FadeIn(c3[:2], shift=UP * 0.2), FadeIn(c3[2][0]), run_time=0.5)
        self.play_at(self.cue("недоступные"), FadeIn(c3[2][1]), run_time=0.4)
        self.outro()


def _molecule(center, r: float = 0.95) -> tuple[VGroup, VGroup]:
    c = np.array(center, dtype=float)
    pts = [c + r * np.array([math.cos(a), math.sin(a), 0]) for a in np.linspace(0, TAU, 7)[:-1] + TAU / 12]
    bonds, atoms = VGroup(), VGroup()
    for i in range(6):
        p, q = pts[i], pts[(i + 1) % 6]
        bonds.add(Line(p, q, stroke_color=MUTED, stroke_width=6))
        if i % 2 == 0:
            bonds.add(Line(c + (p - c) * 0.72, c + (q - c) * 0.72, stroke_color=MUTED, stroke_width=4))
    for i in (0, 2, 4):
        out = c + (pts[i] - c) * 1.7
        bonds.add(Line(pts[i], out, stroke_color=MUTED, stroke_width=5))
        atoms.add(Circle(radius=0.16, stroke_color=MUTED, stroke_width=4, fill_color=CARD2,
                         fill_opacity=1).move_to(out))
    for p in pts:
        atoms.add(Circle(radius=0.22, stroke_color=BLUE, stroke_width=5, fill_color=CARD2,
                         fill_opacity=1).move_to(p))
    return bonds, atoms


def _grid(n: int, center, cell: float = 0.12, gap: float = 0.03) -> VGroup:
    k = int(math.log2(n))
    cols, rows = 2 ** ((k + 1) // 2), 2 ** (k // 2)
    g = VGroup(*[Square(cell, stroke_width=0, fill_color=BLUE, fill_opacity=1) for _ in range(n)])
    return g.arrange_in_grid(rows, cols, buff=gap).move_to(center)


class S09Why(Slide):
    N = 9

    def construct(self):
        self.play(FadeIn(header("Зачем это нужно?"), shift=UP * 0.2), run_time=0.5)
        bonds, atoms = _molecule((-4.6, 0.95, 0))
        self.play_at(self.cue("моделирование"), LaggedStart(*[Create(b) for b in bonds], lag_ratio=0.05),
                     LaggedStart(*[GrowFromCenter(a) for a in atoms], lag_ratio=0.08), run_time=1.3)
        uses = [pill(s) for s in ("лекарства", "катализаторы", "аккумуляторы")]
        for p, y in zip(uses, (1.8, 0.95, 0.1)):
            p.move_to([0, y, 0]).to_edge(LEFT, buff=5.0)
        for p, word in zip(uses, ("лекарства", "катализаторы", "аккумуляторы")):
            self.play_at(self.cue(word), FadeIn(p, shift=RIGHT * 0.2), run_time=0.4)

        gc = np.array([4.5, 1.05, 0])
        cap = T("каждый новый кубит\nудваивает расчёт", 22, MUTED).move_to([4.5, 2.75, 0])
        g = _grid(1, gc)
        self.play_at(self.cue("природа"), FadeIn(cap), FadeIn(g), run_time=0.4)
        n = 1
        while n < 256:
            n *= 2
            self.play(Transform(g, _grid(n, gc)), run_time=0.24)
        big = T("50 кубитов — больше\nмиллиона миллиардов чисел", 22).move_to([4.5, -0.6, 0])
        self.play_at(self.cue("потянуть"), FadeIn(big, shift=UP * 0.15), run_time=0.5)

        more = T("ещё:", 26, MUTED).move_to([0, -1.6, 0]).to_edge(LEFT, buff=0.7)
        extra = [pill(s, stroke=BLUE, size=24) for s in ("криптография", "случайные числа", "физические эксперименты")]
        VGroup(*extra).arrange(RIGHT, buff=0.25).next_to(more, RIGHT, buff=0.3)
        self.play_at(self.cue("дальше"), FadeIn(more), run_time=0.3)
        for p, word in zip(extra, ("криптография", "случайные", "физические")):
            self.play_at(self.cue(word, after=11.0), FadeIn(p, shift=UP * 0.15), run_time=0.4)

        honest = VGroup(cross_mark(MUTED, 0.28), T("не ускоряет всё подряд: браузер, игры, видео — не про него",
                                                   26, MUTED)).arrange(RIGHT, buff=0.3)
        honest.move_to([0, -2.6, 0]).to_edge(LEFT, buff=0.7)
        self.play_at(self.cue("честно"), FadeIn(honest, shift=UP * 0.15), run_time=0.5)
        tool = T("специальный инструмент для особых задач", 34, bold=True).move_to([0, -3.4, 0]).to_edge(LEFT, buff=0.7)
        self.play_at(self.cue("специальный"), FadeIn(tool, shift=UP * 0.15), run_time=0.5)
        self.outro()


class S10Next(Slide):
    N = 10

    def construct(self):
        self.play(FadeIn(header("Что дальше?"), shift=UP * 0.2), run_time=0.5)
        xs = [-5.7, -2.85, 0.0, 2.85, 5.7]
        y = 1.2
        names = ["кубит", "интерференция", "телепортация", "алгоритмы", "квантовая\nхимия"]
        words = ["кубит", "интерференцию", "телепортацию", "алгоритмы", "химию"]
        track = Line([xs[0], y, 0], [xs[-1], y, 0], stroke_color=EDGE, stroke_width=4)
        nodes = [Circle(radius=0.28, stroke_color=EDGE, stroke_width=4, fill_color=CARD, fill_opacity=1)
                 .move_to([x, y, 0]) for x in xs]
        labels = []
        for s_, nd in zip(names, nodes):
            lab = T(s_, 26).set_x(nd.get_x())
            lab.shift(UP * (y - 0.62 - lab[0].get_bottom()[1]))
            labels.append(lab)
        self.play(Create(track), *[FadeIn(nd) for nd in nodes], run_time=0.6)
        prev = xs[0]
        for i, (x, w) in enumerate(zip(xs, words)):
            anims = [nodes[i].animate.set_fill(BLUE).set_stroke(BLUE), FadeIn(labels[i], shift=UP * 0.1)]
            if i:
                anims.append(Create(Line([prev, y, 0], [x, y, 0], stroke_color=BLUE, stroke_width=5)))
            self.play_at(self.cue(w), *anims, run_time=0.4)
            prev = x

        row = VGroup(chip(0.7), T("каждый раз — на настоящем чипе", 30)).arrange(RIGHT, buff=0.4)
        row.move_to([0, -0.9, 0])
        self.play_at(self.cue("каждый"), FadeIn(row, shift=UP * 0.15), run_time=0.5)
        repo_cap = T("все опыты и результаты — в открытом репозитории", 24, MUTED).move_to([0, -2.0, 0])
        repo = T("github.com/Romaxa55/quant", 40, bold=True, color=BLUE).move_to([0, -2.6, 0])
        self.play_at(self.cue("опыты"), FadeIn(repo_cap), FadeIn(repo, shift=UP * 0.15), run_time=0.6)
        thanks = T("Спасибо, что досмотрели", 30, MUTED).move_to([0, -3.45, 0])
        self.play_at(self.cue("спасибо"), FadeIn(thanks), run_time=0.5)
        self.outro()

