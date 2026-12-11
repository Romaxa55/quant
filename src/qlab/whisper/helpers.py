"""Small angle and counts helpers shared by the whisper steps."""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence


def _wrap(deg: float) -> float:
    return (deg + 180) % 360 - 180


def _circ_median(angles: Sequence[float]) -> tuple[float, float]:
    """Median and spread of angles (deg) around their circular mean: a cluster across +-180 deg stays one cluster."""
    c = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(a)) for a in angles)))
    rel = sorted(_wrap(a - c) for a in angles)
    m = len(rel) // 2
    med = rel[m] if len(rel) % 2 else (rel[m - 1] + rel[m]) / 2
    return _wrap(c + med), rel[-1] - rel[0]


def _bitk(key: str, j: int, width: int) -> int:
    k = key.replace(" ", "")
    if len(k) > width:
        raise ValueError(f"counts key {key!r} has more than {width} classical bits")
    return int(k.zfill(width)[-1 - j])


def _exp(counts: dict[str, int], j: int, width: int) -> tuple[float, float]:
    n = sum(counts.values())
    e = 2 * sum(v for k, v in counts.items() if _bitk(k, j, width) == 0) / n - 1
    return e, math.sqrt(max(1 - e * e, 0.0) / n)


def _pause_mean(turns: Sequence[float], shot_se: Sequence[float]) -> tuple[float, float]:
    """Circular mean of the turns and its error: spread between repeats, not below shot noise."""
    c = math.degrees(cmath.phase(sum(cmath.exp(1j * math.radians(t)) for t in turns)))
    rel = [_wrap(t - c) for t in turns]
    n = len(rel)
    spread = math.sqrt(sum(x * x for x in rel) / (n - 1) / n) if n > 1 else math.nan
    shot = math.sqrt(sum(s * s for s in shot_se)) / n
    return c, max(spread, shot)
