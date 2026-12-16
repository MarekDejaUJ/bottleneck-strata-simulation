"""Questions Q27 and Q28 (PROTOCOL.md, section 9): Experiment 11 and the two-arm design.

Every replicate of Experiments 1 to 5 reuses the population, the three-arm sample and the
evaluation sample of the study and adds a two-arm sample of the same size from the seed
sequence of the key extended by 6; the rows of the proposed estimator on the three-arm
sample are those of Q20 and Q22 (``review-replicates.csv``). Every replicate of
Experiment 11 computes the proposed estimator, the same fitted models with the terms of
the forced-treatment arms, and the two-arm estimator.
Usage:

    python simulation_design.py --experiment all --workers 14      # every cell
    python simulation_design.py --limit 2 --seed 4242 --out tmp    # harness test only
    python simulation_design.py --list                             # tags of all cells

Every cell is written to ``<out>/parts`` as ``design-<tag>.csv`` when its replicates are
complete, and a rerun with the same arguments continues with the cells that are missing.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from simulation import MASTER_SEED, N_EVAL, PI, cell_tag, cells_exp1, cells_exp2, cells_exp3  # noqa: E402
from simulation_added import (  # noqa: E402
    LEVEL,
    bounds_row,
    fold_maps,
    replicate_data,
    tune_fold,
)
from simulation_more import cells_index  # noqa: E402
from simulation_review import RECALIBRATED, context, forced_row, whole_sample  # noqa: E402

from ibstrata.patterns import term_values  # noqa: E402
from ibstrata.selection import (  # noqa: E402
    fold_scores,
    intersect,
    map_bounds,
    score_bounds,
    simultaneous_interval,
)
from ibstrata.simulate import make_regime_dgp  # noqa: E402
from ibstrata.stratify import _fold_labels  # noqa: E402
from ibstrata.twostage import tuned_classes  # noqa: E402

TWO = np.array([0.5, 0.5, 0.0])
CELL_PI3 = np.repeat(PI, [2, 2, 4])
CELL_PI2 = np.repeat(TWO, [2, 2, 4])
EXP11_TYPES = np.array([[0.15, 0.15, 0.10, 0.60],
                        [0.15, 0.60, 0.10, 0.15],
                        [0.60, 0.15, 0.10, 0.15]])
EXP11_CHOICE = (-0.8, 0.0, 0.8)


# ---------------------------------------------------------------------------
# Experiment 11


@dataclass(frozen=True)
class DesignCell:
    gamma: float
    lam: float
    n: int
    experiment: int = 11

    @property
    def tag(self) -> str:
        return (f"exp11-g{int(round(10 * self.gamma)):02d}-l{int(round(10 * self.lam)):02d}"
                f"-n{self.n}")


def cells_design() -> list[DesignCell]:
    return [DesignCell(g, lam, n) for g in (0.0, 2.0) for lam in (0.0, 1.0, 2.0, 4.0)
            for n in (600, 1500, 3000)]


def design_dgp(gamma: float, lam: float, master: int):
    proto = int(np.random.SeedSequence([master, 11]).generate_state(1)[0])
    return make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=gamma,
                           level_selection=lam, type_probs=EXP11_TYPES,
                           choice_base=EXP11_CHOICE, seed=proto)


def design_data(cell: DesignCell, rep: int, master: int):
    key = [master, 11, int(round(10 * cell.gamma)), int(round(10 * cell.lam)), cell.n, rep]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    dgp = design_dgp(cell.gamma, cell.lam, master)
    truth = dgp.truth()
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    return key, dgp, truth, data, eval_data


# ---------------------------------------------------------------------------
# Population quantities (Q27)


def type_form(dgp, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tian-Pearl PNS bounds at every covariate value in the response-type form, with the
    shares of the types and of their choices conditional on the covariates."""
    post = dgp.posterior(features)
    choice = dgp.choice_prob()
    w = post @ dgp.type_probs                      # (rows, 4): never, helped, hurt, always
    wx = post @ (dgp.type_probs * choice)          # joint with the choice of x
    wxp = w - wx
    n, h, u, a = w.T
    lo = np.max(np.stack([np.zeros_like(h), h - u, wx[:, 1] - wx[:, 2],
                          wxp[:, 1] - wxp[:, 2]]), axis=0)
    hi = h + np.min(np.stack([a, n, wx[:, 3] + wxp[:, 0], wxp[:, 3] + wx[:, 0]]), axis=0)
    return lo, hi


def population_columns(dgp, eval_data, q_eval: np.ndarray, regimes: bool) -> dict:
    """Widths of the Tian-Pearl and the Frechet bounds without covariates and with the
    full covariates, and the check of the response-type form."""
    q_bar = q_eval.mean(axis=0, keepdims=True)
    lo0, hi0 = term_values(q_bar, PI)
    flo0, fhi0 = term_values(q_bar, PI, arms="forced")
    out = dict(none_lower=float(lo0.max()), none_upper=float(hi0.min()),
               forced_none_lower=float(flo0.max()), forced_none_upper=float(fhi0.min()),
               type_form_diff=np.nan)
    if regimes:
        lo, hi = term_values(q_eval, PI)
        t_lo, t_hi = type_form(dgp, eval_data.features)
        out["type_form_diff"] = float(max(np.abs(lo.max(axis=1) - t_lo).max(),
                                          np.abs(hi.min(axis=1) - t_hi).max()))
    return out


# ---------------------------------------------------------------------------
# Rows


def two_arm_row(base: dict, dgp, key: list[int], n: int, rep: int, ctx: dict) -> dict:
    """The two-arm estimator and the whole-sample forced intervals on a two-arm sample of
    the same size from the same population (Q28, estimators d and e)."""
    rng = np.random.default_rng(np.random.SeedSequence(key + [6]))
    data, _ = dataclasses.replace(dgp, pi=TWO).sample(n, rng)
    crit = np.random.SeedSequence(key + [7]).spawn(3)
    w95 = simultaneous_interval(data, LEVEL, seed=crit[0], arms="forced")
    w9875 = simultaneous_interval(data, RECALIBRATED, seed=crit[2], arms="forced")
    row = dict(base, estimator="two-arm", error="", n_arm0=int((data.arm == 0).sum()),
               n_arm1=int((data.arm == 1).sum()),
               fsim_lower=w95.lower, fsim_upper=w95.upper,
               fsim_ci_lower=w95.ci_lower, fsim_ci_upper=w95.ci_upper,
               fsim9875_ci_lower=w9875.ci_lower, fsim9875_ci_upper=w9875.ci_upper)
    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    splits = np.random.SeedSequence(key + [10]).spawn(2)
    t0 = time.time()
    maps = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        tuned = tuned_classes(part, splits[f], rep)
        maps.append(("person", tuned.model))
        row.update({f"k_fold{f}": tuned.k, f"penalty_fold{f}": tuned.penalty})
    row["fit_seconds"] = time.time() - t0
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps, arms="forced")
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    comb = intersect((wide.ci_lower, wide.ci_upper), (w9875.ci_lower, w9875.ci_upper))
    q2 = ctx["q_eval"] / CELL_PI3[None, :] * CELL_PI2[None, :]
    share = np.bincount(fold_of, minlength=2) / data.n
    pop = np.zeros(2)
    for f in (0, 1):
        train = data.subset(np.flatnonzero(fold_of != f))
        pop += share[f] * np.array(map_bounds(train, maps[f], ctx["eval"], q2, arms="forced"))
    row.update(sel_lower=est.lower, sel_upper=est.upper,
               sel_se_lower=est.se_lower, sel_se_upper=est.se_upper,
               sel_ci_lower=est.ci_lower, sel_ci_upper=est.ci_upper,
               sel975_ci_lower=wide.ci_lower, sel975_ci_upper=wide.ci_upper,
               comb9875_ci_lower=comb[0], comb9875_ci_upper=comb[1],
               pop_lower=float(pop[0]), pop_upper=float(pop[1]))
    return row


def three_arm_rows(base: dict, data, key: list[int], rep: int, sims: dict, ctx: dict) -> list:
    """The proposed estimator and the same models with the terms of the forced-treatment
    arms on the three-arm sample of Experiment 11 (Q28, estimators a and b), with the
    folds, inner splits and seeds of ``simulation_review.py``."""
    seeds = np.random.SeedSequence(key + [4]).spawn(12)
    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    maps = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        tuned = tune_fold(part, seeds[f], rep, False)
        maps.append(fold_maps(part, tuned, rep, False)["person-classes"])
    row = bounds_row(base, "person-classes", data, fold_of, maps, ctx)
    comb = intersect((row["sel975_ci_lower"], row["sel975_ci_upper"]),
                     (sims["sim9875_ci_lower"], sims["sim9875_ci_upper"]))
    row.update(comb9875_ci_lower=comb[0], comb9875_ci_upper=comb[1])
    return [row, forced_row(base, data, fold_of, maps, sims, ctx)]


def run_design(args) -> list[dict]:
    """Rows of one replicate. ``args`` holds the label of the experiment, the cell, the
    replicate and the master seed."""
    label, cell, rep, master = args
    if label == "11":
        key, dgp, truth, data, eval_data = design_data(cell, rep, master)
    else:
        key, dgp, truth, data, eval_data = replicate_data(cell, rep, master)
    index = label in ("4", "5")
    sims = whole_sample(data, key)
    base = dict(experiment=int(label), n=cell.n, replicate=rep, true_pns=truth["PNS"],
                purity=np.nan if (index or label == "11") else cell.purity,
                decoy=False if (index or label == "11") else cell.decoy,
                k=4 if index else (3 if label == "11" else cell.k),
                gamma=cell.gamma if label == "11" else np.nan,
                lam=cell.lam if label == "11" else np.nan, **sims)
    q_eval = dgp.exact_relevance(eval_data.features)
    ctx = context(dgp, eval_data, q_eval, sims)
    base.update(full_lower=float(ctx["lo_eval"].mean()), full_upper=float(ctx["hi_eval"].mean()),
                forced_full_lower=float(ctx["flo_all"].max(axis=1).mean()),
                forced_full_upper=float(ctx["fhi_all"].min(axis=1).mean()))
    base.update(population_columns(dgp, eval_data, q_eval, regimes=not index and rep == 0))
    rows = []
    if label == "11":
        try:
            rows.extend(three_arm_rows(base, data, key, rep, sims, ctx))
        except Exception as exc:  # recorded, never rerun
            rows.append(dict(base, estimator="three-arm", error=f"{type(exc).__name__}: {exc}",
                             traceback=traceback.format_exc(limit=3)))
    try:
        rows.append(two_arm_row(base, dgp, key, cell.n, rep, ctx))
    except Exception as exc:
        rows.append(dict(base, estimator="two-arm", error=f"{type(exc).__name__}: {exc}",
                         traceback=traceback.format_exc(limit=3)))
    return rows


# ---------------------------------------------------------------------------
# Entry point


PLANS = {
    "11": (cells_design, 200, lambda c: c.tag),
    "1": (cells_exp1, 200, cell_tag),
    "2": (cells_exp2, 200, cell_tag),
    "3": (cells_exp3, 200, cell_tag),
    "4": (lambda: cells_index(4), 200, lambda c: c.tag),
    "5": (lambda: cells_index(5), 200, lambda c: c.tag),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=[*PLANS, "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="replicates per cell (harness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=MASTER_SEED,
                    help="master seed (harness tests use a seed other than the seed of the study)")
    ap.add_argument("--only", default="", help="comma-separated parts of cell tags")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--list", action="store_true", help="print the tags of all cells and stop")
    args = ap.parse_args()
    if args.list:
        for label, (make_cells, _, tag) in PLANS.items():
            for cell in make_cells():
                print(label, tag(cell))
        return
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
                part = out / "parts" / f"design-{tag(cell)}.csv"
                if part.exists() and pd.read_csv(part)["replicate"].nunique() == reps:
                    continue
                tasks = [(label, cell, r, args.seed) for r in range(reps)]
                rows = [row for res in ex.map(run_design, tasks, chunksize=2) for row in res]
                pd.DataFrame(rows).to_csv(part, index=False)
                print(f"exp{label}: cell {i + 1}/{len(cells)} ({tag(cell)}), "
                      f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
