"""Whisper step 3b, exploratory (after the data): the order in which Quantum Inspire ran the circuits of each batch.

The order comes from the queue times of the batch's jobs (needs `uv run qi login`); the counts come from the run file.
Prints where the q3 and q5 circuits stood inside the batches and the q3 - q5 difference with and without a straight line
in the actual position.

uv run python scripts/whisper_pair_order.py runs/20261211-075721-whisper-pair-qi_Tuna-9.json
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


async def execution_orders(batch_ids: list[int], names: list[str]) -> list[list[int]]:
    orders = []
    async with ApiClient(config()) as client:
        japi, fapi = JobsApi(client), FilesApi(client)
        for bid in batch_ids:
            rows = []
            for job in await PageReader().get_all(japi.read_jobs_jobs_get, batch_job_id=bid):
                file = await fapi.read_file_files_id_get(id=job.file_id)
                rows.append((job.queued_at, job.id, names.index(file.name)))
            orders.append([i for _, _, i in sorted(rows)])
    return orders


def main() -> None:
    run = json.load(open(sys.argv[1]))
    names = run["meta"]["circuits"]
    orders = run_async(execution_orders([int(j) for j in run["job_ids"]], names))
    in_order = sum(o == sorted(o) for o in orders)
    print(f"{len(orders)} batches, {in_order} ran in the order of the circuit numbers, {len(orders) - in_order} did not")
    for kind in ("across", "hello"):
        pos: dict[str, list[int]] = {"q3": [], "q5": []}
        plain: dict[int, list[float]] = {r: [] for r in W.RECEIVERS}
        fitted: dict[int, list[float]] = {r: [] for r in W.RECEIVERS}
        signs = {r: 0 for r in W.RECEIVERS}
        for order in orders:
            if not names[order[0]].endswith(kind):
                continue
            q3 = np.array([1.0 if "-q3-" in names[i] else 0.0 for i in order])
            for p, flag in enumerate(q3):
                pos["q3" if flag else "q5"].append(p)
            design = np.column_stack([np.ones(len(order)), np.arange(len(order), dtype=float), q3])
            for r in W.RECEIVERS:
                y = np.array([W.p0(run["counts"][i], r)[0] for i in order])
                d = y[q3 == 1].mean() - y[q3 == 0].mean()
                plain[r].append(d)
                signs[r] += d > 0
                fitted[r].append(np.linalg.lstsq(design, y, rcond=None)[0][2])
        n = len(plain[W.RECEIVERS[0]])
        print(f"{kind}: {n} batches; mean place of the q3 circuits {st.mean(pos['q3']):.2f}, "
              f"of the q5 circuits {st.mean(pos['q5']):.2f} (places 0..3)")
        for r in W.RECEIVERS:
            for label, v in (("as planned", plain[r]), ("with a line in the actual place", fitted[r])):
                m, e = st.mean(v), st.stdev(v) / len(v) ** 0.5
                print(f"  q{r} q3 - q5 {label}: {m:+.4f} +- {e:.4f} ({m / e:+.1f})")
            print(f"  q{r}: positive in {signs[r]} of {n} batches, spread of one batch +- {st.stdev(plain[r]):.4f}")


if __name__ == "__main__":
    main()
