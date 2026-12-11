"""Fills the narration template from the run data: python fill.py slides.tmpl.txt slides.txt

Three states of send.json: a model (model: true), a real send that got through (q1 above RULE_SIGMA errors, rule 1 of
step 4) and a real send that did not. Without send.json the two reception segments are dropped, so that the narration
keeps one segment per slide.
"""

from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEGMENTS = 14
RULE_SIGMA = 5
CAL_LO, CAL_HI = 4, 93  # q1 P(0) in %, q3 silent / measured, decoder basis (QI 996020-996027)
SENT = "2026-12-11 02:00:00 UTC"
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября",
          "декабря"]


def load(name: str) -> dict | None:
    p = os.path.join(HERE, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def agree_words(n: int) -> str:
    if n == 0:
        return "Не совпал ни один бит из 32."
    return f"{'Совпал' if plural(n, 1, 2, 2) == 1 else 'Совпали'} {n} {plural(n, 'бит', 'бита', 'бит')} из 32."


def percent(n: int) -> str:
    return f"{n} {plural(n, 'процент', 'процента', 'процентов')}"


def date_words(utc: str) -> str:
    if utc == SENT:
        return "одиннадцатое декабря 2026 года, ровно два часа ночи. Ровно то время, что стоит в сообщении"
    y, mo, d, hh, mm, ss = map(int, re.findall(r"\d+", utc)[:6])
    return f"{d} {MONTHS[mo - 1]} {y} года, {hh:02d}:{mm:02d}:{ss:02d}. В сообщении стояло другое время, это надо разобрать"


def clock_words(hhmm: str) -> str:
    h, m = map(int, hhmm.split(":")[:2])
    return f"{h} {plural(h, 'час', 'часа', 'часов')} {m} {plural(m, 'минуту', 'минуты', 'минут')} по всемирному времени"


def main() -> None:
    send, after = load("send"), load("after")
    parts = [p.strip() for p in re.split(r"^\s*---\s*$", open(sys.argv[1]).read().strip(), flags=re.M)]
    if len(parts) != SEGMENTS:
        raise SystemExit(f"the template has {len(parts)} segments, expected {SEGMENTS}: the slide indices below would slip")
    model = bool(send and send.get("model"))
    real = bool(send and not model)
    q1 = send["receivers"]["q1"] if send else None
    got = bool(q1 and q1["sigma"] > RULE_SIGMA)
    sent_at = (send or {}).get("sent_utc", "")
    if real and not sent_at:
        raise SystemExit('send.json of a real send needs "sent_utc": "HH:MM" (the first batch\'s created_on on the QI server)')
    sub: dict[str, str] = {}

    if real:
        sub["TITLE"] = ("[warmly] Это шёпот: машина времени на кубитах. В сообщении — время: одиннадцатое декабря, два часа "
                        "ночи по всемирному времени. А до отправки мы слушали: не придёт ли оно раньше, чем мы его отправим.")
    else:
        sub["TITLE"] = ("[warmly] Это шёпот: машина времени на кубитах. В сообщении — время: одиннадцатое декабря, два часа "
                        "ночи по всемирному времени. А до отправки слушаем: не придёт ли оно раньше, чем мы его отправим.")

    if real and got:
        ones = [p for p, b in zip(q1["p0"], send["f"], strict=True) if b]
        zeros = [p for p, b in zip(q1["p0"], send["f"], strict=True) if not b]
        lo, hi = round(100 * sum(zeros) / len(zeros)), round(100 * sum(ones) / len(ones))
        sub["LOUD"] = (f"Насколько это громко? У первого кубита вероятность исхода «ноль» — {percent(lo)}, когда передатчик "
                       f"молчит, и {percent(hi)}, когда его измерили. Это настоящий прогон отправки. Один бит видно сразу, "
                       "без статистических фокусов.")
    else:
        sub["LOUD"] = (f"Насколько это громко? По калибровке у первого кубита вероятность исхода «ноль» — {percent(CAL_LO)}, "
                       f"когда передатчик молчит, и {percent(CAL_HI)}, когда его измерили. Один бит видно сразу, без "
                       "статистических фокусов.")

    sub["EARLY"] = (f" Одно отступление от плана: в сообщении стоит два часа ночи, а отправили мы его раньше — в "
                    f"{clock_words(sent_at)}. Не стали ждать. Так что это письмо с датой из будущего."
                    if real and sent_at and sent_at < "02:00" else "")

    sub["STEPS"] = ("Опыт в три шага. Сначала слушаем, пока передатчик молчит: это прогон «до», он закончился ещё десятого "
                    "декабря. Потом посылаем тридцать два бита времени. После — снова слушаем, нет ли эха. Если сообщение "
                    "появится в прогоне «до», значит, оно пришло из будущего. Время каждого шага записывает сервер Квантум "
                    "Инспайр, а не мы.")

    if model:
        sub["RX"] = ("[excited] Представим, что сообщение дошло. На экране — модель: настоящий прогон «до» плюс сдвиг из "
                     "калибровки. Синие точки — программы, где передатчик измерили: они наверху. Оранжевые кольца — где он "
                     f"молчал: они внизу. Приёмник расшифровал модель: {date_words(q1['decoded_utc'])}.")
        sub["BITS"] = (f"Бит за битом. Сверху — что принял приёмник, снизу — время маяка. {agree_words(q1['agree'])} "
                       "Так будет выглядеть приём.")
    elif got:
        sub["RX"] = ("[excited] А вот настоящий прогон отправки. Синие точки — программы, где передатчик измерили: они "
                     "наверху. Оранжевые кольца — где он молчал: они внизу. Приёмник расшифровал: "
                     f"{date_words(q1['decoded_utc'])}.")
        sub["BITS"] = (f"Бит за битом. Сверху — что принял приёмник, снизу — время маяка. {agree_words(q1['agree'])} "
                       "Так выглядит настоящий приём, и с шумом его не спутать.")
    elif real:
        s = f"{q1['sigma']:.1f}".replace(".", ",").replace("-", "минус ")
        sub["RX"] = ("[serious] Настоящий прогон отправки. Правило записано заранее: маяк дошёл, если разница больше пяти "
                     f"ошибок. Здесь — {s}. Маяк не дошёл, и шаг 4 ничего не говорит.")
        sub["BITS"] = f"Бит за битом. Сверху — что принял приёмник, снизу — время маяка. {agree_words(q1['agree'])}"
    else:
        parts = parts[:7] + parts[9:]

    summary = ["Итог. Из будущего пока ничего."]
    if got and real:
        summary.append(f"Сообщение в настоящем дошло: {q1['agree']} {plural(q1['agree'], 'бит', 'бита', 'бит')} из 32.")
    elif real:
        summary.append("Маяк в настоящем не дошёл, и шаг 4 ничего не говорит.")
    if after:
        z = after["receivers"]["q1"]["sigma"]
        summary.append("После отправки эха нет." if abs(z) <= RULE_SIGMA else
                       f"После отправки разница {abs(z):.1f} ошибки. Её надо разобрать.".replace(".", ",", 1))
    summary.append("Приёмник отличает настоящий приём от шума." if got and real else
                   "Как выглядит приём, мы знаем по модели." if model else "")
    sub["SUMMARY"] = " ".join(x for x in summary if x)

    text = "\n---\n".join(parts)
    for k, v in sub.items():
        text = text.replace("{" + k + "}", v)
    left = re.findall(r"\{[A-Z_]+\}", text)
    if left:
        raise SystemExit(f"unfilled: {left}")
    text = re.sub(r"  +", " ", text)
    open(sys.argv[2], "w").write(text + "\n")
    print(f"{len(parts)} segments, {len(text)} chars -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
