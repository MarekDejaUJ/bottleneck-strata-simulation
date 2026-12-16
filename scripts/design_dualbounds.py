"""Question Q29 (PROTOCOL.md, section 9): the dual bounds of Ji, Lei and Spector (2023)
with the package ``dualbounds`` on the two-arm sample and on the forced-treatment arms of
the three-arm sample of every replicate of Experiments 1 to 5 and 11.

The samples are those of ``simulation_design.py``: the three-arm sample of the study (or
of Experiment 11) and the two-arm sample from the seed sequence of the key extended by 6.
The script runs in the environment of ``comparator/requirements.txt``.
Usage:

    python design_dualbounds.py --experiment all --workers 14      # every cell
    python design_dualbounds.py --limit 2 --seed 4242 --out tmp    # harness test only

Every cell is written to ``<out>/parts`` as ``dualbounds-<tag>.csv`` when its replicates
are complete, and a rerun with the same arguments continues with the cells that are
missing.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dualbounds.generic import DualBounds  # noqa: E402
from simulation import MASTER_SEED  # noqa: E402
from simulation_added import replicate_data  # noqa: E402
from simulation_design import PLANS, TWO, design_data  # noqa: E402


def pns(y0, y1, x):
    """The event of PNS: the outcome under the treatment and its absence without."""
    return ((y1 == 1) & (y0 == 0)).astype(float)


def fit_dual(features: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
             seed_key: list[int]) -> dict:
    """Dual bounds on PNS with known propensities 1/2 and the default outcome model."""
    np.random.seed(int(np.random.SeedSequence(seed_key).generate_state(1)[0]))
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = DualBounds(f=pns, outcome=outcome.astype(float), treatment=treatment,
                            covariates=features, propensities=np.full(outcome.size, 0.5),
                            outcome_model="ridge")
        res = bounds.fit(nfolds=5, aipw=True, alpha=0.05, verbose=False).results()
    return dict(db_lower=float(res.loc["Estimate", "Lower"]),
                db_upper=float(res.loc["Estimate", "Upper"]),
                db_se_lower=float(res.loc["SE", "Lower"]),
                db_se_upper=float(res.loc["SE", "Upper"]),
                db_ci_lower=float(res.loc["Conf. Int.", "Lower"]),
                db_ci_upper=float(res.loc["Conf. Int.", "Upper"]),
                db_seconds=time.time() - t0)


def run_dual(args) -> list[dict]:
    """Rows of one replicate: the two-arm sample and the forced-treatment arms of the
    three-arm sample."""
    label, cell, rep, master = args
    if label == "11":
        key, dgp, truth, data, _ = design_data(cell, rep, master)
    else:
        key, dgp, truth, data, _ = replicate_data(cell, rep, master)
    rng = np.random.default_rng(np.random.SeedSequence(key + [6]))
    two, _ = dataclasses.replace(dgp, pi=TWO).sample(cell.n, rng)
    forced = data.subset(np.flatnonzero(data.arm < 2))
    base = dict(experiment=int(label), n=cell.n, replicate=rep, true_pns=truth["PNS"],
                purity=getattr(cell, "purity", np.nan), decoy=getattr(cell, "decoy", False),
                k=getattr(cell, "k", np.nan), gamma=getattr(cell, "gamma", np.nan),
                lam=getattr(cell, "lam", np.nan))
    rows = []
    for sample, design, extra in (("two-arm", two, 8), ("forced-of-three", forced, 9)):
        row = dict(base, sample=sample, persons=design.n, error="")
        try:
            row.update(fit_dual(design.features, design.x, design.y, key + [extra]))
        except Exception as exc:  # recorded, never rerun
            row.update(error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc(limit=3))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=[*PLANS, "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="replicates per cell (harness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=MASTER_SEED,
                    help="master seed (harness tests use a seed other than the seed of the study)")
    ap.add_argument("--only", default="", help="comma-separated parts of cell tags")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    only = [s for s in args.only.split(",") if s]
    out = Path(args.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    wanted = list(PLANS) if args.experiment == "all" else [args.experiment]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for label in wanted:
            make_cells, reps, tag = PLANS[label]
            reps = args.limit or reps
            cells = [c for c in make_cells() if not only or any(s in tag(c) for s in only)]
            for i, cell in enumerate(cells):
                part = out / "parts" / f"dualbounds-{tag(cell)}.csv"
                if part.exists() and pd.read_csv(part)["replicate"].nunique() == reps:
                    continue
                tasks = [(label, cell, r, args.seed) for r in range(reps)]
                rows = [row for res in ex.map(run_dual, tasks, chunksize=4) for row in res]
                pd.DataFrame(rows).to_csv(part, index=False)
                print(f"exp{label}: cell {i + 1}/{len(cells)} ({tag(cell)}), "
                      f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
