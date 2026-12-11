"""Rounding of printed numbers: bounds never tighter than the computed value."""

from __future__ import annotations

import math
from decimal import ROUND_DOWN, Decimal


def _up(x: float, digits: int) -> str:
    """Upper bounds are rounded up, so a printed bound is never tighter than the computed one."""
    q = 10 ** digits
    return f"{math.ceil(x * q - 1e-9) / q:.{digits}f}"


def _sigma(x: float, sign: str = "") -> str:
    """Distances in sigma are cut toward zero (exactly, via Decimal), so a printed value never reaches a verdict
    or flag threshold the computed one did not reach: 4.954 prints as 4.9 next to HINT, not 5.0. No "-0.0"."""
    if not math.isfinite(x):
        return format(x, f"{sign}.1f")
    return format(Decimal(x).quantize(Decimal("0.1"), rounding=ROUND_DOWN), f"{sign}z.1f")


def _down(x: float, digits: int) -> str:
    """Lower bounds are rounded down, so a printed bound is never tighter than the computed one."""
    q = 10 ** digits
    return f"{math.floor(x * q + 1e-9) / q:.{digits}f}"
