"""MODEL of the beacon send, for the video before the real send: the real 'before' run plus the calibrated shift in the
circuits whose time bit is 1, re-drawn shot by shot and decoded by the real analyze_beacon.

uv run python model_send.py BEFORE_RUN.json OUT.json   (in the repository, for `qlab`)
"""

import json
import random
import sys

from qlab import whisper as W

SHIFT = {1: 0.89, 6: 0.30}  # docs/whisper/step-4-beacon.md, "Чувствительность": calibrated difference of P(0) in the beacon
SEED = 20261211

before = json.load(open(sys.argv[1]))
bits = W.time_bits(W.BEACON_T)
f = [bits[W.BEACON_ORDER[k]] for k in range(W.BEACON_BITS)]
rng = random.Random(SEED)
counts = []
for c, b in zip(before["counts"], f, strict=True):
    n = sum(c.values())
    p = {r: min(1.0, W.p0(c, r)[0] + SHIFT[r] * b) for r in W.RECEIVERS}
    out: dict[str, int] = {}
    for _ in range(n):
        q1 = 0 if rng.random() < p[1] else 1
        q6 = 0 if rng.random() < p[6] else 1
        key = f"{q6}{q1}0"
        out[key] = out.get(key, 0) + 1
    counts.append(out)
lines, metrics = W.analyze_beacon(counts, W.BEACON_T, "send")
res = {"kind": "send", "model": True, "file": "МОДЕЛЬ: прогон «до» + сдвиг из калибровки", "job_ids": [],
       "time_bits": bits, "f": f, "receivers": {}, "shift": SHIFT, "seed": SEED, "from": sys.argv[1].rsplit("/", 1)[-1]}
for r in W.RECEIVERS:
    ps = [W.p0(c, r)[0] for c in counts]
    rs, trend = W._detrend(ps)
    m = metrics["receivers"][f"q{r}"]
    res["receivers"][f"q{r}"] = {"p0": ps, "res": rs, "trend": trend, "thr": W._two_groups(rs), **m,
                                 "decoded_utc": W.utc(m["decoded_time"])}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print("\n".join(lines))
