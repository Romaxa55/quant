"""Per-shot data, preparations, and reading a saved run."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Sequence

import numpy as np

from qlab.fdnc.schemas import FACTORIAL, WITNESSES, Setting

# ---------------------------------------------------------------- per-shot data

def bits_from_strings(strings: Sequence[str], n_clbits: int) -> np.ndarray:
    """Qiskit memory strings (classical bit 0 rightmost) -> bool array, column i = classical bit i."""
    if not strings:
        raise ValueError("no per-shot data")
    raw = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
    if raw.size != len(strings) * n_clbits or not np.isin(raw, (48, 49)).all():
        raise ValueError(f"expected {n_clbits}-character strings of 0/1, got e.g. {strings[0]!r}")
    return (raw.reshape(len(strings), n_clbits)[:, ::-1] - ord("0")).astype(bool)


def pack(bits: np.ndarray) -> dict:
    return {"shots": int(bits.shape[0]), "clbits": int(bits.shape[1]),
            "bits_b64": base64.b64encode(np.packbits(bits.reshape(-1))).decode("ascii")}


def unpack(d: dict) -> np.ndarray:
    flat = np.unpackbits(np.frombuffer(base64.b64decode(d["bits_b64"]), dtype=np.uint8),
                         count=d["shots"] * d["clbits"])
    return flat.reshape(d["shots"], d["clbits"]).astype(bool)


def _prep_key(sa: int, sb: int) -> str:
    return f"{'01'[sa]}{'+-'[sb]}"


def parse_preps(text: str) -> tuple[tuple[int, int], ...]:
    """'0+,0-' -> ((0, 0), (0, 1))."""
    out = []
    for key in (t.strip() for t in text.split(",") if t.strip()):
        if len(key) != 2 or key[0] not in "01" or key[1] not in "+-":
            raise ValueError(f"preparation {key!r}: use 0+, 0-, 1+ or 1- (A's Z eigenstate, the target's X sign)")
        out.append((int(key[0]), int(key[1] == "-")))
    if len(set(out)) < 2:
        raise ValueError("need at least two distinct preparations")
    return tuple(sorted(set(out)))


def setting_from_name(name: str) -> Setting:
    """Inverse of Setting.name, for re-analysing saved runs."""
    parts = name.split("-")
    if parts[:2] == ["fdnc", "bell"] and len(parts) == 4:
        return Setting(f"bell-{parts[2]}", 1, basis=parts[3])
    import re

    m = re.fullmatch(r"fdnc-bellp-(direct|mediated)-(ZZ|XX|YY|XY|YX)", name)
    if m:
        return Setting(f"bellp-{m[1]}", 1, basis=m[2])
    m = re.fullmatch(r"fdnc-(spam|mediated-barrier|mediated|direct|mid-only|twirled|probe|fx-gate-mid|fx-gate|fx-mid"
                     r"|fx-idle|rx-idle|rx-hm|rx-zm|rx-zq\d+|rs-w0|rs-w1|rs-z0|rs-z1|rc-w0|rc-w1|rc-z0|rc-z1"
                     r"|rd-w0|rd-w1|rd-z0|rd-z1)"
                     r"-k(\d+)-([01])([+-])(?:-t(\d+))?(-iz)?", name)
    if not m or ((m[1] in ("twirled", "probe", *FACTORIAL) or m[1].startswith(("rx-", "rs-", "rc-", "rd-")))
                 and m[5] is None):  # always one of its instances
        raise ValueError(f"not an fdnc circuit name: {name!r}")
    if m[6] and m[1] != "twirled":
        raise ValueError(f"not an fdnc circuit name: {name!r} (-iz belongs to twirled circuits only)")
    return Setting(m[1], int(m[2]), int(m[3]), int(m[4] == "-"), instance=int(m[5]) if m[5] else -1,
                   window_a="IZ" if m[6] else "IXYZ")


def load_run(path) -> tuple[list[Setting], list[np.ndarray], tuple[int, int, int], dict]:
    import json
    from pathlib import Path

    d = json.loads(Path(path).read_text())
    if "shots" not in d or "meta" not in d:
        raise ValueError(f"{path}: no per-shot data / meta (not an fdnc run)")
    settings = [setting_from_name(n) for n in d["meta"]["settings"]]
    if len(settings) != len(d["shots"]):
        raise ValueError(f"{path}: {len(settings)} circuits in meta but {len(d['shots'])} shot records")
    bad = [f"{s.name}: {x['error']}" for s, x in zip(settings, d["shots"], strict=True) if "error" in x]
    if bad:
        raise ValueError(f"{path}: per-shot data missing or unreadable for " + "; ".join(bad))
    return settings, [unpack(x) for x in d["shots"]], tuple(d["meta"]["triple"]), d


def select_rounds(settings: Sequence[Setting], bits: Sequence[np.ndarray], rounds: Iterable[int]):
    """Keep the witness settings with the given k (plus spam and bell); for runs where long k decayed."""
    keep = set(rounds)
    pairs = [(s, b) for s, b in zip(settings, bits, strict=True)
             if not (s.variant in (*WITNESSES, *FACTORIAL) or s.readout) or s.rounds in keep]
    return [s for s, _ in pairs], [b for _, b in pairs]
