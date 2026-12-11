"""Per-circuit data of a beacon run for the slides: P(0) per receiver, drift-removed, grouped by the time bit."""
import json, sys
from qlab import whisper as W
run = json.load(open(sys.argv[1]))
kind = run["meta"]["beacon"]["kind"]
lines, metrics = W.analyze_beacon(run["counts"], W.BEACON_T, kind)
bits = W.time_bits(W.BEACON_T)
f = [bits[W.BEACON_ORDER[k]] for k in range(W.BEACON_BITS)]
out = {"kind": kind, "file": sys.argv[1].rsplit("/", 1)[-1], "job_ids": run["job_ids"], "time_bits": bits, "f": f,
       "receivers": {}}
for r in W.RECEIVERS:
    ps = [W.p0(c, r)[0] for c in run["counts"]]
    res, trend = W._detrend(ps)
    m = metrics["receivers"][f"q{r}"]
    out["receivers"][f"q{r}"] = {"p0": ps, "res": res, "trend": trend, "thr": W._two_groups(res), **m,
                                 "decoded_utc": W.utc(m["decoded_time"])}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("\n".join(lines))
