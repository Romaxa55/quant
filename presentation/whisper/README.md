# Шёпот: машина времени на кубитах — видео

[![Шёпот: машина времени на кубитах](png/slide-02.png)](whisper-time-machine.mp4)

**[whisper-time-machine.mp4](whisper-time-machine.mp4)** — видео с озвучкой, около 4 минут: что такое «шёпот» кубитов на Tuna-9, как в сообщение кладётся время (шаг 4 «Шёпота» в [README](../../README.md)), как выглядит дошедшее сообщение и почему даты, которые «расшифровываются» из тишины, — не сообщение из будущего.

## Что в ролике настоящее, а что модель

Шаг 4 (план маяка), его код (`BEACON_*`) и прогон «до» пока лежат в ветке `whisper-next`; в main они попадут с её вливанием.

- **Модель — слайды 7 и 8** («Представим: сообщение дошло», «Бит за битом»), на них пометка «МОДЕЛЬ». Ролик собран до настоящей отправки (2026-12-11 02:00 UTC). Модель — настоящий прогон «до» (тот же дрейф и шум программа за программой) плюс сдвиг вероятности исхода 0 из калибровки (q1 +0.89, q6 +0.30, README, шаг 4, «Чувствительность»), каждый из 8192 выстрелов разыгран заново (`model_send.py`, зерно 20261211). Расшифровывает модель тот же код, что и настоящий прогон (`analyze_beacon`): 32 бита из 32, 2026-12-11 02:00:00 UTC.
- **Настоящее — всё остальное**: громкость 5% → 94% — калибровка QI 996020–996027; прогон «до» (`runs/20261211-045232-whisper-beacon-before-qi_Tuna-9.json`): разность 0.00 ± 0.09%, вслепую 2040-03-12 и 2105-11-06, 16 и 13 бит из 32; поиск сообщения по всему архиву — 168.5 млн бит, без образца.
- Итог настоящей отправки и прогона «после» — в README, шаг 4. Если отправка даст те же 32 из 32, слайды 7 и 8 перерисовываются по настоящему прогону (`beacon_data.py` вместо `model_send.py`), озвучка остаётся верной.

## Из чего сделано

- Слайды — HTML (`make_slides.py` → `slides.html`, `style.css`), картинки — снимки headless Chrome 1920×1080 (`png/`).
- Озвучка — ElevenLabs, голос «Ivan – Warm Russian Conversational», модель eleven_v4, один дубль на весь текст (`slides.txt`, слайды разделены `---`; шаблон с местами для чисел — `slides.tmpl.txt`, подстановка — `fill.py`).
- Вступление с Алисой и Бобом (`intro.mp4`, 5 с) — Seedance 2.5 через ElevenLabs; это постановочный ролик, не данные.
- Склейка — `assemble.py` (ffmpeg): слайд 1, вступление, слайды 2–13; каждый слайд висит, пока звучит его кусок.

## Пересобрать

Из корня репозитория, с кодом шага 4 (`BEACON_*` в `src/qlab/whisper.py`):

```
cd presentation/whisper
uv run python beacon_data.py ../../runs/<прогон «до»>.json before.json
uv run python model_send.py ../../runs/<прогон «до»>.json send.json      # или beacon_data.py по прогону отправки
python3 fill.py slides.tmpl.txt slides.txt
python3 make_slides.py slides.html
# png/slide-NN.png: "Google Chrome" --headless=new --window-size=1920,1080 --screenshot=png/slide-NN.png "file://$PWD/slides.html#N"
# озвучка slides.txt одним дублем -> build/voice.mp3, нарезка:
python3 cut_by_slides.py build/voice.mp3 slides.txt --out build/slides
python3 assemble.py png build/slides intro.mp4 whisper-time-machine.mp4
```

`cut_by_slides.py` — инструмент нарезки дубля по словам (mlx-whisper + difflib), в репозиторий не входит.
