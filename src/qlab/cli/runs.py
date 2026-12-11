"""The runs/ directory and the run files."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

from qlab import experiments as X
from qlab import fdnc as F
from qlab.backends import Execution, RunResult


def runs_dir() -> Path:
    """$QLAB_RUNS_DIR, else <repo>/runs for a source checkout, else ./runs."""
    if env := os.environ.get("QLAB_RUNS_DIR"):
        return Path(env)
    root = Path(__file__).resolve().parents[3]
    return root / "runs" if (root / "pyproject.toml").exists() else Path("runs")


def _finite(x):
    """NaN and infinities become null: strict JSON, readable by jq and browsers."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_finite(data), indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _save(exp: X.Experiment, ex: Execution, report: X.Report | None, path: Path | None = None) -> Path:
    """Write the run; called once before the analysis (raw data is never lost) and again with metrics."""
    if path is None:
        out_dir = runs_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = out_dir / f"{stamp}-{exp.name}-{re.sub(r'[^A-Za-z0-9_-]+', '_', ex.target)}.json"
    _write_json(path, {
        "time": datetime.now().isoformat(timespec="seconds"),
        "experiment": exp.name,
        "target": ex.target,
        "backend": ex.backend,
        "is_hardware": ex.is_hardware,
        "job_ids": ex.job_ids,
        "quantum_seconds": ex.quantum_seconds,
        "counts": [r.counts for r in ex.results],
        "metrics": report.metrics if report else None,
        **({"meta": exp.meta} if exp.meta else {}),
        **({"shots": [_shots_record(r, qc) for r, qc in zip(ex.results, exp.circuits, strict=True)]}
           if exp.save_shots else {}),
    })
    return path


def _shots_record(r: RunResult, qc) -> dict:
    """Packed shots; if they cannot be packed, the raw strings are kept with the reason."""
    if not r.bitstrings:
        return {"error": "the backend returned no per-shot data"}
    try:
        return F.pack(F.bits_from_strings(r.bitstrings, qc.num_clbits))
    except ValueError as exc:
        return {"error": str(exc), "raw": list(r.bitstrings)}
