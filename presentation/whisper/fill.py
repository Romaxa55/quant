"""Fills the narration template with the send/after numbers: python fill.py slides.tmpl.txt slides.txt"""

from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября",
          "декабря"]
SENT = "2026-12-11 02:00:00 UTC"


def load(name: str) -> dict | None:
    p = os.path.join(HERE, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def bits_word(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "бит"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "бита"
    return "бит"


def date_words(utc: str) -> str:
    if utc == SENT:
        return "одиннадцатое декабря 2026 года, ровно два часа ночи. То самое время, которое мы отправили"
    y, mo, d, hh, mm, ss = map(int, re.findall(r"\d+", utc)[:6])
    return f"{d} {MONTHS[mo - 1]} {y} года, {hh:02d}:{mm:02d}:{ss:02d}. Мы отправляли другое время, это надо разобрать"


def main() -> None:
    send, after = load("send"), load("after")
    parts = [p.strip() for p in re.split(r"^\s*---\s*$", open(sys.argv[1]).read().strip(), flags=re.M)]
    if send:
        q1 = send["receivers"]["q1"]
        ones = [p for p, b in zip(q1["p0"], send["f"], strict=True) if b]
        zeros = [p for p, b in zip(q1["p0"], send["f"], strict=True) if not b]
        lo, hi = round(100 * sum(zeros) / len(zeros)), round(100 * sum(ones) / len(ones))
        n = q1["agree"]
        sub = {"LO": str(lo), "HI": str(hi), "DATE_WORDS": date_words(q1["decoded_utc"]),
               "AGREE_WORDS": f"Совпали {n} {bits_word(n)} из 32." if n > 1 else f"Совпал {n} бит из 32.",
               "AGREE_SHORT": f"{n} {bits_word(n)} из 32"}
        if send.get("model"):
            parts[-1] = parts[-1].replace(" Маяк в настоящем дошёл: {AGREE_SHORT}.", "")
    else:
        parts = parts[:7] + parts[9:]
        sub = {"LO": "5", "HI": "94"}
        parts[-1] = parts[-1].replace(" Маяк в настоящем дошёл: {AGREE_SHORT}.", "")
    if after:
        s = after["receivers"]["q1"]["sigma"]
        sub["AFTER_WORDS"] = ("После отправки эха нет." if abs(s) <= 5 else
                              f"После отправки разница {abs(s):.1f} сигмы. Её надо разобрать.".replace(".", ",", 1))
    else:
        sub["AFTER_WORDS"] = ""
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
