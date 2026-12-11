# Шёпот: машина времени на кубитах — видео

[![Шёпот: машина времени на кубитах](png/slide-02.png)](whisper-time-machine.mp4)

**[whisper-time-machine.mp4](whisper-time-machine.mp4)** — видео с озвучкой, около 4.5 минуты: что такое «шёпот» кубитов на Tuna-9, как в сообщение кладётся время ([шаг 4 «Шёпота»](../../docs/whisper/step-4-beacon.md)), как выглядит дошедшее сообщение и почему даты, которые «расшифровываются» из тишины, — не сообщение из будущего.

## Данные ролика

Все числа и графики — настоящие прогоны на Tuna-9. План маяка, его код (`BEACON_*` в `src/qlab/whisper/beacon.py`), прогоны и результат — в [«Шёпот», шаг 4](../../docs/whisper/step-4-beacon.md).

- **«До»** (`runs/20261211-045232-whisper-beacon-before-qi_Tuna-9.json`, QI 996070–996086, 10 декабря 23:17–23:22 UTC): разность у q1 0.00 ± 0.09%, вслепую случайные даты 2040-03-12 и 2105-11-06, 16 и 13 бит из 32.
- **Отправка** (`runs/20261211-071127-whisper-beacon-send-qi_Tuna-9.json`, QI 996405–996434, 01:23–01:41 UTC): q1 74.8 ошибки, вероятность исхода 0 у q1 5% → 95%, q1 и q6 вслепую приняли 2026-12-11 02:00:00 UTC, 32 бита из 32. **Отправлена раньше времени в сообщении** (02:00) по решению владельца — отступление от плана, оно описано в [шаге 4](../../docs/whisper/step-4-beacon.md) и названо в ролике.
- **«После»** (`runs/20261211-072451-whisper-beacon-after-qi_Tuna-9.json`, QI 996439–996480, 01:41–01:55 UTC): эха нет, q1 −0.8, q6 −0.9 ошибки.
- **Поиск сообщения по всему архиву** — 168.5 млн бит без образца (разведка, ветка `noise`, `scripts/message_hunt.py`): ни одного совпадения с HELLO, ПРИВЕТ или временем маяка; ноты — по-видимому, электроника чипа.
- Числа калибровки (q1 4% → 93%, QI 996020–996027) ролик показывает, только если настоящей отправки нет, она модельная или маяк не дошёл.

Черновик ролика до отправки показывал приём на **модели** (`model_send.py`: настоящий «до» плюс сдвиг из калибровки, пометка «МОДЕЛЬ» на слайдах). В этой версии модели нет. Генератор слайдов и текст озвучки знают три состояния — модель, маяк дошёл (q1 больше 5 ошибок, правило 1 шага 4), маяк не дошёл — и подписывают каждое как есть.

## Из чего сделано

- Слайды — HTML (`make_slides.py` → `slides.html`, `style.css`), картинки — снимки headless Chrome 1920×1080 (`png/`).
- Озвучка — ElevenLabs, голос «Ivan – Warm Russian Conversational», модель eleven_v4, один дубль на весь текст (`slides.txt`, слайды разделены `---`; шаблон — `slides.tmpl.txt`, подстановка чисел и формулировок по данным — `fill.py`).
- Вступление с Алисой и Бобом (`intro.mp4`, 5 с) — Seedance 2.5 через ElevenLabs; постановочный ролик, не данные. В файле — метка происхождения C2PA (сгенерировано ИИ).
- Склейка — `assemble.py` (ffmpeg): слайд 1, вступление, слайды 2–13; каждый слайд висит, пока звучит его кусок.

## Пересобрать

Из корня репозитория, с кодом шага 4 (`BEACON_*` в `src/qlab/whisper/beacon.py`):

```
cd presentation/whisper
uv run python beacon_data.py ../../runs/<прогон «до»>.json before.json
uv run python beacon_data.py ../../runs/<прогон отправки>.json send.json   # затем добавить "sent_utc": "ЧЧ:ММ" по серверу QI
uv run python beacon_data.py ../../runs/<прогон «после»>.json after.json
python3 fill.py slides.tmpl.txt slides.txt
python3 make_slides.py slides.html
# png/slide-NN.png: "Google Chrome" --headless=new --window-size=1920,1080 --screenshot=png/slide-NN.png "file://$PWD/slides.html#N"
# озвучка slides.txt одним дублем -> build/voice.mp3, нарезка:
python3 cut_by_slides.py build/voice.mp3 slides.txt --out build/slides
python3 assemble.py png build/slides intro.mp4 whisper-time-machine.mp4
```

`cut_by_slides.py` — инструмент нарезки дубля по словам (mlx-whisper + difflib), в репозиторий не входит.
