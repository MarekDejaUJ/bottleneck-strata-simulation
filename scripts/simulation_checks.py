"""Additional checks of the proposed estimator (PROTOCOL.md, section 7): the constants of
the estimator (Q18) and one fold interval from a single split (Q19), on the data sets, the
folds and the inner splits of the study.

Usage:

    python simulation_checks.py --workers 14                 # the six cells of section 7
    python simulation_checks.py --limit 2 --seed 4242 --out tmp   # harness test only

Every cell is written to ``<out>/parts`` when its replicates are complete, and a rerun
with the same arguments continues with the cells that are missing.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from simulation import MASTER_SEED, N_EVAL, PI, cell_tag, cells_exp1, cells_exp2  # noqa: E402
from simulation_added import (  # noqa: E402
    LEVEL,
    LOGISTIC_PENALTIES,
    bounds_row,
    clusters,
    person_pns,
    replicate_data,
)
from simulation_more import IndexCell, cells_index  # noqa: E402

from ibstrata.choice import inner_split, log_probability  # noqa: E402
from ibstrata.latent import LatentClassRelevance  # noqa: E402
from ibstrata.patterns import term_values  # noqa: E402
from ibstrata.selection import (  # noqa: E402
    fold_scores,
    intersect,
    score_bounds,
    simultaneous_interval,
)
from ibstrata.stratify import LogisticRelevance, _fold_labels  # noqa: E402


@dataclass(frozen=True)
class Variant:
    """Constants of the proposed estimator."""

    name: str
    pseudo: float = 1.0
    max_iter: int = 60
    tol: float = 1e-3
    k_values: tuple = (2, 3, 4, 6)
    penalties: tuple = (1.0, 10.0, 30.0)
    start: str = "kmeans"
    inner: str = "halves"


VARIANTS = (
    Variant("study"),
    Variant("pseudo-0.25", pseudo=0.25),
    Variant("pseudo-4", pseudo=4.0),
    Variant("long-fit", max_iter=200, tol=1e-4),
    Variant("wide-grids", k_values=(2, 3, 4, 5, 6, 8), penalties=(0.3, 1.0, 3.0, 10.0, 30.0, 100.0)),
    Variant("random-start", start="random"),
    Variant("inner-thirds", inner="thirds"),
)


def check_cells() -> list:
    """The six cells of section 7 of the protocol."""
    out = [c for c in cells_exp1()
           if c.k == 3 and c.decoy and ((c.purity == 0.85 and c.n in (300, 1500))
                                        or (c.purity == 0.0 and c.n == 1500))]
    out += [c for c in cells_exp2() if c.decoy and c.n == 1500]
    out += [c for c in cells_index(4) if c.n == 1500]
    out += [c for c in cells_index(5) if c.n == 1500]
    assert len(out) == 6, len(out)
    return out


def tag(cell) -> str:
    return cell.tag if isinstance(cell, IndexCell) else cell_tag(cell)


def start_memberships(k: int, part, logistic, kseed: int, variant: Variant, rng) -> np.ndarray:
    """Starting class memberships: the k-means clusters of the fitted distributions of the
    logistic relevance model, as in the study, or random hard memberships."""
    if variant.start == "kmeans":
        return clusters(k, kseed, part, logistic).memberships(part)
    return np.eye(k)[rng.integers(k, size=part.n)]


def tune_classes(part, split_seed, kseed: int, variant: Variant, rng) -> dict:
    """Choices of the latent-class model from the persons outside a fold, as in
    ``simulation_added.tune_fold``, under the constants of ``variant``."""
    if variant.inner == "halves":
        inner = inner_split(part, split_seed)
    else:
        thirds = _fold_labels(part, 3, np.random.default_rng(split_seed))
        inner = (thirds == 0).astype(int)
    fit_part = part.subset(np.flatnonzero(inner == 0))
    val_rows = np.flatnonzero(inner == 1)
    logistic = {p: LogisticRelevance(p).fit(fit_part) for p in LOGISTIC_PENALTIES}
    fit_log = {p: log_probability(m, part, val_rows) for p, m in logistic.items()}
    p_log = max(LOGISTIC_PENALTIES, key=lambda p: fit_log[p])
    fit_class, p_class = {}, {}
    for k in variant.k_values:
        start = start_memberships(k, fit_part, logistic[p_log], kseed, variant, rng)
        best = None
        for p in variant.penalties:
            model = LatentClassRelevance(k=k, penalty=p, pseudo=variant.pseudo,
                                         max_iter=variant.max_iter, tol=variant.tol)
            model.fit(fit_part, start)
            score = log_probability(model, part, val_rows)
            if best is None or score > best[0]:
                best = (score, p)
        fit_class[k], p_class[k] = best
    k_fit = max(variant.k_values, key=lambda k: fit_class[k])
    return dict(p_log=p_log, p_class=p_class, k_fit=k_fit)


def class_map(part, tuned: dict, kseed: int, variant: Variant, rng) -> tuple:
    """Map of the fold: the terms of every person at the latent-class model with the
    chosen number of classes and penalty, fitted on all persons outside the fold."""
    logistic = LogisticRelevance(tuned["p_log"]).fit(part)
    k = tuned["k_fit"]
    start = start_memberships(k, part, logistic, kseed, variant, rng)
    model = LatentClassRelevance(k=k, penalty=tuned["p_class"][k], pseudo=variant.pseudo,
                                 max_iter=variant.max_iter, tol=variant.tol)
    return ("person", model.fit(part, start))


def single_split(data, fold_of: np.ndarray, maps: list, sim975: tuple) -> dict:
    """One fold interval from the single split of fold 0 at the level 0.95, and its
    intersection with the whole-sample interval at the level 0.975 each."""
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps)
    rows = np.flatnonzero(fold_of == 0)
    sub = data.subset(rows)
    zero = np.zeros(rows.size, dtype=int)
    one = score_bounds(sub, h_lo[rows], h_hi[rows], zero, LEVEL, None, m_lo[rows], m_hi[rows])
    wide = score_bounds(sub, h_lo[rows], h_hi[rows], zero, 0.975, None, m_lo[rows], m_hi[rows])
    comb = intersect((wide.ci_lower, wide.ci_upper), sim975)
    return dict(single_lower=one.lower, single_upper=one.upper,
                single_ci_lower=one.ci_lower, single_ci_upper=one.ci_upper,
                single975_ci_lower=wide.ci_lower, single975_ci_upper=wide.ci_upper,
                singlecomb_ci_lower=comb[0], singlecomb_ci_upper=comb[1])


def run_checks(args) -> list[dict]:
    """Rows of one replicate: one row per variant."""
    cell, rep, master = args
    key, dgp, truth, data, eval_data = replicate_data(cell, rep, master)
    q_eval = dgp.exact_relevance(eval_data.features)
    lo_eval, hi_eval = term_values(q_eval, PI)
    full_lower, full_upper = float(lo_eval.max(axis=1).mean()), float(hi_eval.min(axis=1).mean())
    sim_seeds = np.random.SeedSequence(key + [3]).spawn(2)
    s95 = simultaneous_interval(data, 0.95, seed=sim_seeds[0])
    s975 = simultaneous_interval(data, 0.975, seed=sim_seeds[1])
    index = isinstance(cell, IndexCell)
    base = dict(experiment=cell.experiment, purity=np.nan if index else cell.purity,
                decoy=False if index else cell.decoy, n=cell.n, k=4 if index else cell.k,
                replicate=rep, true_pns=truth["PNS"], full_lower=full_lower,
                full_upper=full_upper, sim_ci_lower=s95.ci_lower, sim_ci_upper=s95.ci_upper,
                sim975_ci_lower=s975.ci_lower, sim975_ci_upper=s975.ci_upper)
    ctx = dict(eval=eval_data, q_eval=q_eval, sim975=(s975.ci_lower, s975.ci_upper),
               bind_lo=lo_eval.argmax(axis=1), bind_hi=hi_eval.argmin(axis=1),
               lo_eval=lo_eval.max(axis=1), hi_eval=hi_eval.min(axis=1),
               pns_eval=person_pns(dgp, eval_data.features))
    seeds = np.random.SeedSequence(key + [4]).spawn(12)
    start_seeds = np.random.SeedSequence(key + [5]).spawn(2)
    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    rows = []
    for variant in VARIANTS:
        t0 = time.time()
        try:
            maps, tuned = [], []
            for f in (0, 1):
                part = data.subset(np.flatnonzero(fold_of != f))
                rng = np.random.default_rng(start_seeds[f])
                tuned.append(tune_classes(part, seeds[f], rep, variant, rng))
                maps.append(class_map(part, tuned[-1], rep, variant, rng))
            row = bounds_row(base, "person-classes", data, fold_of, maps, ctx)
            row.update(variant=variant.name, error="",
                       fit_seconds=time.time() - t0,
                       k_chosen=float(np.mean([t["k_fit"] for t in tuned])),
                       penalty_chosen=float(np.mean([t["p_class"][t["k_fit"]] for t in tuned])))
            if variant.name == "study":
                row.update(single_split(data, fold_of, maps, ctx["sim975"]))
        except Exception as exc:  # recorded in the row, never rerun
            row = dict(base, estimator="person-classes", variant=variant.name,
                       error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc(limit=3))
        row["seconds"] = time.time() - t0
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="replicates per cell (harness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=MASTER_SEED,
                    help="master seed (harness tests use a seed other than the seed of the study)")
    ap.add_argument("--only", default="", help="comma-separated parts of cell tags")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    only = [s for s in args.only.split(",") if s]
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    reps = args.limit or 200
    cells = [c for c in check_cells() if not only or any(s in tag(c) for s in only)]
    t0 = time.time()
    frames = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, cell in enumerate(cells):
            part = out / "parts" / f"checks-{tag(cell)}.csv"
            if part.exists():
                df = pd.read_csv(part, dtype={"error": str})
                if df["replicate"].nunique() == reps:
                    frames.append(df)
                    continue
            tasks = [(cell, r, args.seed) for r in range(reps)]
            rows = [row for res in ex.map(run_checks, tasks, chunksize=1) for row in res]
            pd.DataFrame(rows).to_csv(part, index=False)
            frames.append(pd.read_csv(part, dtype={"error": str}))
            print(f"cell {i + 1}/{len(cells)} ({tag(cell)}), {time.time() - t0:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "tables" / "checks-replicates.csv", index=False)


if __name__ == "__main__":
    main()
