"""Whisper step 3b: when and in which order Quantum Inspire ran the circuits of each batch.

uv run python scripts/whisper_pair_order.py runs/20261211-075721-whisper-pair-qi_Tuna-9.json

The times come from the batch's jobs on the QI server (needs `uv run qi login`); the counts from the run file. QI's
`queued_at` of a job is when it started on the chip: its order matches the order of `finished_at` in every batch.

Descriptive, required by the plan (docs/whisper/step-3b.md, «После прогона, описательно»): the share of batches that ran in
the ABBA order (q3 q5 q5 q3 or q5 q3 q3 q5), how long the batches and jobs took, and a second estimate of d from the
real time, P(0) ~ batch + slope x time + d x sender (least squares, one level per batch, a common slope).
Exploratory, after the data: the mean place of the q3 and q5 circuits inside the batches and d with a straight line in
the actual place inside each batch. The errors of the 'as planned' lines are the spread between batches only; the
analysis of the run (`analyze_pair`) also keeps them above shot noise, which is smaller here.
"""

import json
import statistics as st
import sys

import numpy as np
from compute_api_client import ApiClient, FilesApi, JobsApi
from qi2_shared.client import config
from qi2_shared.pagination import PageReader
from qi2_shared.utils import run_async

from qlab import whisper as W


async def batch_jobs(batch_ids: list[int], names: list[str]) -> list[list[tuple[float, float, int]]]:
    """Per batch: (start, end, circuit index) of every job that ran, in the order it ran; times in seconds (UTC)."""
    out = []
    async with ApiClient(config()) as client:
        japi, fapi = JobsApi(client), FilesApi(client)
        for bid in batch_ids:
            rows = []
            for job in await PageReader().get_all(japi.read_jobs_jobs_get, batch_job_id=bid):
                file = await fapi.read_file_files_id_get(id=job.file_id)
                if job.queued_at is None or job.finished_at is None:
                    print(f"warning: batch {bid}, job {job.id} ({file.name}) has no start or end time; left out",
                          file=sys.stderr)
                    continue
                rows.append((job.queued_at.timestamp(), job.finished_at.timestamp(), names.index(file.name)))
            out.append(sorted(rows))
    return out


def mean_se(v: list[float]) -> tuple[float, float]:
    return st.mean(v), st.stdev(v) / len(v) ** 0.5


def time_model(rows: list[tuple[int, float, float, float]]) -> tuple[float, float]:
    """rows (batch, time, sender q3 = 1, P(0)): d and its least-squares error in P(0) ~ batch + slope*time + d*sender."""
    batches = sorted({b for b, *_ in rows})
    t0 = min(t for _, t, _, _ in rows)
    x = np.array([[1.0 * (b == k) for k in batches] + [t - t0, s] for b, t, s, _ in rows])
    y = np.array([p for *_, p in rows])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    dof = len(y) - x.shape[1]
    cov = np.linalg.inv(x.T @ x) * float(resid @ resid) / dof
    return float(coef[-1]), float(cov[-1, -1] ** 0.5)


def main() -> None:
    with open(sys.argv[1]) as f:
        run = json.load(f)
    names = run["meta"]["circuits"]
    jobs = run_async(batch_jobs([int(j) for j in run["job_ids"]], names))
    q3 = [1.0 if "-q3-" in n else 0.0 for n in names]
    full = [b for b in jobs if len(b) == 4]
    abba = sum("".join("A" if q3[i] else "B" for *_, i in b) in ("ABBA", "BAAB") for b in full)
    in_order = sum([i for *_, i in b] == sorted(i for *_, i in b) for b in full)
    span = [b[-1][1] - b[0][0] for b in full]
    each = [e - s for b in full for s, e, _ in b]
    print(f"{len(jobs)} batches ({len(full)} with all 4 jobs timed); ran in the ABBA order: {abba} of {len(full)}; "
          f"in the order of the circuit numbers: {in_order}")
    print(f"a batch on the chip: {st.mean(span):.1f} s on average ({min(span):.1f}..{max(span):.1f}); "
          f"a job: {st.mean(each):.1f} s ({min(each):.1f}..{max(each):.1f})")
    for kind in ("across", "hello"):
        pos: dict[str, list[int]] = {"q3": [], "q5": []}
        plain: dict[int, list[float]] = {r: [] for r in W.RECEIVERS}
        fitted: dict[int, list[float]] = {r: [] for r in W.RECEIVERS}
        timed: dict[int, list[tuple[int, float, float, float]]] = {r: [] for r in W.RECEIVERS}
        for b, batch in enumerate(full):
            order = [i for *_, i in batch]
            if not names[order[0]].endswith(kind):
                continue
            s = np.array([q3[i] for i in order])
            for p, flag in enumerate(s):
                pos["q3" if flag else "q5"].append(p)
            design = np.column_stack([np.ones(len(order)), np.arange(len(order), dtype=float), s])
            for r in W.RECEIVERS:
                y = np.array([W.p0(run["counts"][i], r)[0] for i in order])
                plain[r].append(float(y[s == 1].mean() - y[s == 0].mean()))
                fitted[r].append(float(np.linalg.lstsq(design, y, rcond=None)[0][2]))
                timed[r] += [(b, start, q3[i], float(p0)) for (start, _, i), p0 in zip(batch, y, strict=True)]
        n = len(plain[W.RECEIVERS[0]])
        print(f"{kind}: {n} batches")
        for r in W.RECEIVERS:
            m, e = mean_se(plain[r])
            print(f"  q{r} q3 - q5 as planned: {m:+.4f} +- {e:.4f} ({m / e:+.1f}); positive in "
                  f"{sum(v > 0 for v in plain[r])} of {n} batches, spread of one batch +- {st.stdev(plain[r]):.4f}")
            m, e = time_model(timed[r])
            print(f"  q{r} q3 - q5 by the real time (plan, descriptive): {m:+.4f} +- {e:.4f} ({m / e:+.1f})")
            m, e = mean_se(fitted[r])
            print(f"  q{r} q3 - q5 with a line in the actual place (exploratory): {m:+.4f} +- {e:.4f} ({m / e:+.1f})")
        print(f"  mean place of the q3 circuits {st.mean(pos['q3']):.2f}, of the q5 circuits {st.mean(pos['q5']):.2f} "
              "(places 0..3, exploratory)")


if __name__ == "__main__":
    main()
