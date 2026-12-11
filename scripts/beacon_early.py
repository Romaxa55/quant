"""Owner's decision (2026-12-11 ~01:25 UTC): send the beacon before T. The message stays T from the published plan;
only the 'not before T' guard of send/after is lifted. Usage (in whisper-next): uv run python early_beacon.py send|after"""

import sys

from qlab import cli
from qlab import experiments as X

kind = sys.argv[1]
assert kind in ("send", "after")
orig = X.whisper_beacon


def early(k, at, decoder, now=None):
    return orig(k, at, decoder, now=at + 60 if k in ("send", "after") else now)


X.whisper_beacon = early
sys.argv = ["qlab", "whisper", "-t", "qi:Tuna-9", "--beacon", kind, "--at", "2026-12-11T02:00:00Z",
            "--decoder", "1:152.4,6:-121.8"]
sys.exit(cli.main())
