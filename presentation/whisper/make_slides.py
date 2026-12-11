"""Slides for the beacon video (1920x1080, dark), built from the run data: python make_slides.py OUT.html"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RULE_SIGMA = 5  # step 4: q1 above 5 errors = the beacon got through; |z| <= 5 = nothing
CAL_LO, CAL_HI = 0.042, 0.929  # q1 P(0), q3 silent / measured, decoder basis 152.4 deg (QI 996020-996027)
BLUE, ORANGE, TEXT, TEXT2, LINE, SURF2, MUTED = "#338ced", "#e76624", "#efefef", "#9c9c9c", "#383838", "#232323", "#5a5a5a"


def load(name: str) -> dict | None:
    p = os.path.join(HERE, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ru(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def strip_chart(d: dict, receiver: str, label_top: str, label_bottom: str, sim: bool = False) -> str:
    """P(0) of one receiver in each of the 32 circuits (time order); filled = bit 1, ring = bit 0."""
    r = d["receivers"][receiver]
    w, h, x0, x1, y0, y1 = 1640, 560, 110, 1600, 500, 40
    sx = lambda k: x0 + k * (x1 - x0) / 31
    sy = lambda p: y0 - p * (y0 - y1)
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="P(0) {receiver} по схемам">']
    for p, lab in ((0, "0"), (0.5, "0,5"), (1, "1")):
        out.append(f'<line x1="{x0 - 20}" y1="{sy(p)}" x2="{x1 + 20}" y2="{sy(p)}" stroke="{LINE}" stroke-width="2"/>')
        out.append(f'<text x="{x0 - 34}" y="{sy(p) + 11}" text-anchor="end" font-size="30" fill="{TEXT2}">{lab}</text>')
    out.append(f'<text x="{x0}" y="{h - 8}" text-anchor="start" font-size="26" fill="{TEXT2}">32 программы по порядку →</text>')
    for k, (p, b) in enumerate(zip(r["p0"], d["f"], strict=True)):
        if b:
            out.append(f'<circle cx="{sx(k):.1f}" cy="{sy(p):.1f}" r="13" fill="{BLUE}" stroke="#191919" stroke-width="2"/>')
        else:
            out.append(f'<circle cx="{sx(k):.1f}" cy="{sy(p):.1f}" r="11" fill="none" stroke="{ORANGE}" stroke-width="4"/>')
    ones = [p for p, b in zip(r["p0"], d["f"], strict=True) if b]
    zeros = [p for p, b in zip(r["p0"], d["f"], strict=True) if not b]
    m1, m0 = sum(ones) / len(ones), sum(zeros) / len(zeros)
    out.append(f'<text x="{x1 + 24}" y="{sy(m1) - 26}" text-anchor="end" font-size="32" fill="{TEXT}">{label_top}</text>')
    out.append(f'<text x="{x1 + 24}" y="{sy(m0) - 26 if m0 > 0.15 else sy(m0) + 52}" text-anchor="end" font-size="32" '
               f'fill="{TEXT}">{label_bottom}</text>')
    if sim:
        out.append(f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" font-size="64" fill="{TEXT2}" opacity="0.5">'
                   'МОДЕЛЬ</text>')
    out.append("</svg>")
    return "".join(out)


def legend(one: str, zero: str) -> str:
    return (f'<div class="legend"><span><svg width="30" height="30"><circle cx="15" cy="15" r="12" fill="{BLUE}"/></svg>'
            f'{one}</span><span><svg width="30" height="30"><circle cx="15" cy="15" r="10" fill="none" stroke="{ORANGE}" '
            f'stroke-width="4"/></svg>{zero}</span></div>')


def bit_strip(d: dict, receiver: str) -> str:
    r = d["receivers"][receiver]
    got, want = r["decoded_bits"], d["time_bits"]
    cells = []
    for i, (g, t) in enumerate(zip(got, want, strict=True)):
        ok = g == t
        cells.append(f'<div class="cell {"ok" if ok else "bad"}"><b>{g}</b><span>{t}</span></div>')
    return f'<div class="bits">{"".join(cells)}</div>'


def dates_line(before: dict) -> str:
    w, h, x0, x1, y = 1640, 300, 60, 1580, 150
    sx = lambda yr: x0 + (yr - 1970) / (2106.1 - 1970) * (x1 - x0)
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Даты из 32 случайных бит">']
    out.append(f'<rect x="{x0}" y="{y - 26}" width="{sx(2026.94) - x0:.1f}" height="52" rx="6" fill="{SURF2}" '
               f'stroke="{LINE}" stroke-width="2"/>')
    out.append(f'<rect x="{sx(2026.94):.1f}" y="{y - 26}" width="{x1 - sx(2026.94):.1f}" height="52" rx="6" '
               f'fill="#1b3a5e" stroke="{BLUE}" stroke-width="2"/>')
    for yr in (1970, 2000, 2026, 2050, 2080, 2106):
        out.append(f'<text x="{sx(yr):.1f}" y="{y + 70}" text-anchor="middle" font-size="28" fill="{TEXT2}">{yr}</text>')
    out.append(f'<text x="{(x0 + sx(2026.94)) / 2:.1f}" y="{y + 11}" text-anchor="middle" font-size="30" '
               f'fill="{TEXT2}">прошлое: 42%</text>')
    out.append(f'<text x="{(sx(2026.94) + x1) / 2:.1f}" y="{y + 11}" text-anchor="middle" font-size="30" '
               f'fill="{TEXT}">«будущее»: 58%</text>')
    for rec, yr, lab in (("q1", 2040.19, "q1: 2040"), ("q6", 2105.85, "q6: 2105")):
        x = sx(yr)
        out.append(f'<line x1="{x:.1f}" y1="{y - 60}" x2="{x:.1f}" y2="{y - 26}" stroke="{ORANGE}" stroke-width="4"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y - 66}" r="9" fill="{ORANGE}"/>')
        out.append(f'<text x="{x:.1f}" y="{y - 86}" text-anchor="{"end" if yr > 2090 else "middle"}" font-size="32" '
                   f'fill="{TEXT}">{lab}</text>')
    out.append("</svg>")
    return "".join(out)


def dial(angle: float, color: str) -> str:
    import math

    a = math.radians(angle)
    x, y = 90 + 62 * math.sin(a), 90 - 62 * math.cos(a)
    return (f'<svg width="180" height="180" viewBox="0 0 180 180"><circle cx="90" cy="90" r="78" fill="{SURF2}" '
            f'stroke="{color}" stroke-width="5"/><line x1="90" y1="90" x2="{x:.1f}" y2="{y:.1f}" stroke="{TEXT}" '
            f'stroke-width="7" stroke-linecap="round"/><circle cx="90" cy="90" r="9" fill="{TEXT}"/></svg>')


def labelled(svg: str, label: str) -> str:
    return f'<div style="display:flex;flex-direction:column;align-items:center;gap:8px">{svg}<div class="note">{label}</div></div>'


def sender(measured: bool) -> str:
    inner = (f'<rect x="58" y="58" width="64" height="64" rx="8" fill="{ORANGE}"/>' if measured else "")
    return (f'<svg width="180" height="180" viewBox="0 0 180 180"><circle cx="90" cy="90" r="78" fill="{SURF2}" '
            f'stroke="{ORANGE}" stroke-width="5" stroke-dasharray="{"0" if measured else "14 10"}"/>{inner}</svg>')


def main() -> None:
    before, send, after = load("before"), load("send"), load("after")
    s = []

    s.append('''<section class="slide">
  <div class="kicker" style="text-transform:none;font-size:34px">github.com/Romaxa55/quant</div>
  <h1 style="font-size:88px">Роман: опыты на настоящих кубитах</h1>
  <div class="sub" style="font-size:40px">мой открытый репозиторий исследований: код, план до запуска и сырые данные каждого прогона</div>
  <div class="topics">
    <div class="card"><b>игра CHSH</b><span>предел обычного мира нарушен: S = 2,52, 21σ</span></div>
    <div class="card"><b>гипотеза Калаи</b><span>ищем шум, который ломает запутанность</span></div>
    <div class="card"><b>«телефон Эверетта»</b><span>сообщение из другой ветви</span></div>
    <div class="card"><b>квантовый микрофон</b><span>слушаем электронику чипа</span></div>
    <div class="card hot"><b>«шёпот»</b><span>сегодня: машина времени</span></div>
  </div>
  <div class="foot"><span>QuTech Tuna-9 через Quantum Inspire</span><span>с 6 декабря 2026</span></div>
</section>''')

    s.append('''<section class="slide" style="justify-content:center">
  <div class="kicker">quant · опыт на настоящем чипе</div>
  <h1>Шёпот: машина времени на кубитах</h1>
  <div class="sub">сообщение со временем 02:00 UTC: слушаем до отправки, не придёт ли оно раньше — из будущего</div>
  <div class="foot"><span>маяк со временем · шёпот кубитов</span><span>QuTech Tuna-9 · 11 декабря 2026</span></div>
</section>''')

    s.append(f'''<section class="slide">
  <h2>Как бит идёт по чипу: «шёпот»</h2>
  <div class="row" style="flex:1;align-items:flex-start">
    <div class="col card center" style="display:flex;flex-direction:column;gap:18px">
      <div class="big"><b>бит 0</b>: передатчик молчит</div>
      <div class="row" style="justify-content:center;gap:40px">{labelled(dial(0, BLUE), "q1")}{labelled(sender(False), "q3")}{labelled(dial(0, BLUE), "q6")}</div>
      <div class="note">приёмники стоят, как поставили</div>
    </div>
    <div class="col card center" style="display:flex;flex-direction:column;gap:18px">
      <div class="big"><b>бит 1</b>: передатчик измерили</div>
      <div class="row" style="justify-content:center;gap:40px">{labelled(dial(152, BLUE), "q1")}{labelled(sender(True), "q3")}{labelled(dial(-122, BLUE), "q6")}</div>
      <div class="note">измерение посреди программы поворачивает другие кубиты, в том числе приёмники</div>
    </div>
  </div>
  <div class="foot"><span>один бит = одна программа на чипе · поворот на схеме условный</span><span>приёмники q1 и q6, передатчик q3</span></div>
</section>''')

    model = bool(send and send.get("model"))
    got = bool(send and send["receivers"]["q1"]["sigma"] > RULE_SIGMA)  # rule 1 of step 4: q1 above 5 errors
    sent_at = (send or {}).get("sent_utc", "")
    if send and not model and not sent_at:
        raise SystemExit("send.json of a real send needs \"sent_utc\": \"HH:MM\" (the first batch's created_on on the QI server)")
    badge = '<div class="simbadge">МОДЕЛЬ по калибровке</div>' if model else ""
    if send and not model and got:
        q1 = send["receivers"]["q1"]
        ones = [p for p, b in zip(q1["p0"], send["f"], strict=True) if b]
        zeros = [p for p, b in zip(q1["p0"], send["f"], strict=True) if not b]
        hi, lo = sum(ones) / len(ones), sum(zeros) / len(zeros)
        src = f"по прогону отправки, 11 декабря {sent_at} UTC"
    else:
        hi, lo, src = CAL_HI, CAL_LO, "по калибровке, до отправки (QI 996020–996027, базис декодера)"
    s.append(f'''<section class="slide">
  <h2>Насколько громко</h2>
  <div class="row" style="flex:1">
    <div class="col">
      <div class="hero">{ru(lo * 100, 0)}% → {ru(hi * 100, 0)}%</div>
      <div class="big" style="margin-top:36px">вероятность исхода «0» у q1, когда передатчик молчит и когда его измерили</div>
      <div class="note" style="margin-top:28px">{src}</div>
    </div>
  </div>
</section>''')

    early = (f'<li class="warnli">отступление от плана: ушло раньше штампа, в {sent_at} UTC, — решение владельца</li>'
             if send and not model and sent_at and sent_at < "02:00" else "")
    s.append(f'''<section class="slide">
  <h2>Маяк — это время</h2>
  <div class="big">2026-12-11 02:00:00 UTC = 1796954400 секунд</div>
  <div class="mono">01101011 00011011 01011001 00100000</div>
  <ul class="plain" style="margin-top:30px">
    <li>32 бита — 32 программы, бит 1: передатчик измерен</li>
    <li>порядок перемешан заранее: дрейф чипа не нарисует узор</li>
    <li>время, формат и углы декодера опубликованы в репозитории до опыта</li>
    {early}
  </ul>
</section>''')

    real = bool(send and not model)
    s.append(f'''<section class="slide">
  <h2>Три шага</h2>
  <div class="path" style="margin-top:40px">
    <span class="step done">10 дек. 23:22 · слушаем «до»<br><small>передатчик молчит</small></span><span class="arrow">→</span>
    <span class="step{" done" if real else ""}">{sent_at or "02:00"} · посылаем<br><small>32 бита, штамп 02:00</small></span><span class="arrow">→</span>
    <span class="step{" done" if after else ""}">после · слушаем<br><small>нет ли эха</small></span>
  </div>
  <div class="big" style="margin-top:80px">Если сообщение появится в «до», оно пришло <span class="accent">из будущего</span>.</div>
  <div class="note" style="margin-top:24px">Время каждого шага записывает сервер QI, а не мы.</div>
</section>''')

    if send:
        q1 = send["receivers"]["q1"]
        s.append(f'''<section class="slide">
  {badge}<h2>{"Представим: сообщение дошло" if model else "Сообщение дошло" if got else "Маяк не дошёл: правило 1 не выполнено"}</h2>
  {legend("бит 1: передатчик измерен", "бит 0: передатчик молчит")}
  {strip_chart(send, "q1", "бит 1", "бит 0", sim=model)}
  <div class="row" style="margin-top:6px;gap:40px;align-items:center">
    <div class="note">q1, вероятность исхода «0» в каждой из 32 программ · {"модель: настоящий прогон «до» + сдвиг из калибровки, расшифровка нашим кодом" if model else f"прогон отправки, ушёл в {sent_at} UTC"}</div>
  </div>
  <div class="foot"><span>расшифровка: <b style="color:{TEXT}">{q1["decoded_utc"]}</b></span><span><b style="color:{TEXT}">{q1["agree"]} из 32</b> бит · {ru(q1["sigma"], 0)} σ</span></div>
</section>''')
        s.append(f'''<section class="slide">
  {badge}<h2>Бит за битом</h2>
  {bit_strip(send, "q1")}
  <div class="note" style="margin-top:26px">сверху — принятый бит, снизу — время маяка; синяя рамка — совпал</div>
  <div class="hero" style="font-size:140px;margin-top:40px">{q1["agree"]} из 32</div>
  <div class="big">{q1["decoded_utc"]}</div>
</section>''')

    if before:
        q1b = before["receivers"]["q1"]
        s.append(f'''<section class="slide">
  <h2>А так — тишина: прогон «до»</h2>
  {legend("сравниваем с битом 1 времени", "с битом 0")}
  {strip_chart(before, "q1", "", "все 32 программы внизу")}
  <div class="foot"><span>разница «1 минус 0»: <b style="color:{TEXT}">{ru(q1b["diff"] * 100, 2)} ± {ru(q1b["se"] * 100, 2)}%</b></span><span>чувствительность ≈ 0,5% от силы маяка</span></div>
</section>''')
        s.append(f'''<section class="slide">
  <h2>Ищем ошибку: шум всегда что-нибудь «расшифрует»</h2>
  {dates_line(before)}
  <div class="big" style="margin-top:20px">32 случайных бита — это дата между 1970 и 2106 годом.</div>
  <div class="big">Совпало {q1b["agree"]} и {before["receivers"]["q6"]["agree"]} бит из 32 — как у монетки.</div>
  <div class="note" style="margin-top:20px">Дата из будущего ещё не сообщение из будущего.</div>
</section>''')

    s.append('''<section class="slide">
  <h2>Что ещё могло бы обмануть</h2>
  <table class="rules">
    <tr><th>ошибка</th><th>защита</th></tr>
    <tr><td>дрейф чипа сложится в узор</td><td>дрейф вычитаем, порядок битов перемешан</td></tr>
    <tr><td>сервер переставил программы</td><td>проверяем по времени задач на сервере</td></tr>
    <tr><td>подогнали после данных</td><td>план и «до» опубликованы раньше отправки</td></tr>
    <tr><td>случайность</td><td>порог — 5 стандартных отклонений</td></tr>
  </table>
</section>''')

    s.append('''<section class="slide">
  <h2>А если ошибка в нашем приёмнике?</h2>
  <ul class="plain no">
    <li>он ищет ровно наш формат: другой код, кубит или шифр он не услышит</li>
  </ul>
  <div class="big" style="margin-top:30px">Поэтому прочесали весь архив без образца:</div>
  <table class="rules" style="margin-top:20px">
    <tr><th></th><th>настоящий порядок</th><th>перемешанный</th></tr>
    <tr><td>HELLO, ПРИВЕТ, время маяка</td><td>0</td><td>0,1 ожидалось</td></tr>
    <tr><td>слова из 6+ букв</td><td>29</td><td>33</td></tr>
    <tr><td>сообщение по кругу</td><td>0 из 3806</td><td>0</td></tr>
  </table>
  <div class="note" style="margin-top:24px">168 млн бит, разведка (ветка noise) · ноты — по-видимому, электроника чипа; мерцание кубита q5 — физика, не текст</div>
</section>''')

    after_line = ""
    if after:
        qa = after["receivers"]["q1"]
        after_line = f'<li>«после»: эха нет ({ru(qa["sigma"], 1)} σ)</li>' if abs(qa["sigma"]) <= RULE_SIGMA else \
            f'<li>«после»: разница {ru(qa["sigma"], 1)} σ — проверяем</li>'
    sent_line = ('<li>как выглядит приём — показали на модели; настоящая отправка — итог в README</li>' if model else
                 f'<li>маяк дошёл в настоящем: {send["receivers"]["q1"]["agree"]} из 32, {ru(send["receivers"]["q1"]["sigma"], 0)} σ</li>'
                 if got else f'<li>маяк в настоящем не дошёл ({ru(send["receivers"]["q1"]["sigma"], 1)} σ): шаг 4 ничего не говорит</li>'
                 if send else "")
    know = ('<li>приёмник отличает настоящий приём от шума</li>' if got and not model else
            '<li>как выглядит приём, мы знаем по модели; настоящий приём — в README</li>' if model else "")
    s.append(f'''<section class="slide">
  <h2>Итог</h2>
  <ul class="plain">
    {f'<li>из будущего пока ничего: «до» — {ru(before["receivers"]["q1"]["sigma"], 1)} σ</li>' if before else ""}
    {sent_line}
    {after_line}
    {know}
  </ul>
  <div class="big" style="margin-top:50px">Боб, формат — в репозитории. <span class="accent">Мы слушаем.</span></div>
  <div class="foot"><span>github.com/Romaxa55/quant</span><span>QuTech Tuna-9 · декабрь 2026</span></div>
</section>''')
    s.append('''<section class="slide" style="justify-content:center">
  <h2>Видео с озвучкой</h2>
  <video controls preload="metadata" poster="whisper-time-machine.jpg" src="whisper-time-machine.mp4" style="width:1440px;height:810px;margin:24px auto 0;background:#000;border-radius:8px"></video>
</section>''')

    css = open(os.path.join(HERE, "style.css")).read()
    html = (f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Сообщение из будущего</title>'
            f'<style>{css}</style></head><body>\n' + "\n".join(s) + '''
<script>
const slides = [...document.querySelectorAll(".slide")];
const num = () => parseInt(location.hash.slice(1) || "1", 10);
function show() {
  slides.forEach((e, i) => e.classList.toggle("on", i + 1 === num()));
  const k = Math.min(innerWidth / 1920, innerHeight / 1080, 1);
  slides.forEach(e => { e.style.transform = k < 1 ? `scale(${k})` : ""; e.style.transformOrigin = "top left"; });
}
show();
addEventListener("hashchange", show);
addEventListener("resize", show);
addEventListener("keydown", e => {
  if (e.target.tagName === "VIDEO") return;
  if ((e.key === "ArrowRight" || e.key === "PageDown") && num() < slides.length) location.hash = num() + 1;
  if ((e.key === "ArrowLeft" || e.key === "PageUp") && num() > 1) location.hash = num() - 1;
});
</script></body></html>''')
    open(sys.argv[1], "w").write(html)
    print(f"{len(s)} slides -> {sys.argv[1]}")


if __name__ == "__main__":
    main()
