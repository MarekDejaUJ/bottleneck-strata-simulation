"""Checks of the critical appraisal (PROTOCOL.md, section 8, questions Q20 to Q25).

Every replicate of Experiments 1 to 5, 7 and 9 reuses the data set, the evaluation sample,
the folds, the inner splits and the seeds of the replicate in ``simulation_added.py`` and
``simulation_more.py``, so the rows of the proposed estimator repeat the rows of Q14.
Experiment 10 is new: three latent profiles whose PNS is point identified or nearly so.
Usage:

    python simulation_review.py --experiment all --workers 14      # every cell
    python simulation_review.py --limit 2 --seed 4242 --out tmp    # harness test only
    python simulation_review.py --list                             # tags of all cells

Every cell is written to ``<out>/parts`` as ``review-<tag>.csv`` when its replicates are
complete, and a rerun with the same arguments continues with the cells that are missing.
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
import simulation_more as sm  # noqa: E402
from simulation import MASTER_SEED, N_EVAL, PI, cell_tag, cells_exp1, cells_exp2, cells_exp3  # noqa: E402
from simulation_added import (  # noqa: E402
    LABEL_K,
    LEVEL,
    REDUCED,
    bounds_row,
    class_model,
    fold_maps,
    person_pns,
    replicate_data,
    tune_fold,
)
from simulation_more import cells_index, cells_tied, tag_of  # noqa: E402

from ibstrata.patterns import term_values  # noqa: E402
from ibstrata.selection import (  # noqa: E402
    fitted_terms,
    fold_scores,
    intersect,
    label_bounds,
    map_bounds,
    score_bounds,
    simultaneous_interval,
    stratum_term_bounds,
)
from ibstrata.simulate import make_regime_dgp  # noqa: E402
from ibstrata.stratify import Design, LogisticRelevance, _fold_labels  # noqa: E402

RECALIBRATED = 1.0 - (1.0 - LEVEL) / 4  # 0.9875 per side of the whole-sample interval
TOL = 1e-9


# ---------------------------------------------------------------------------
# Experiment 10


@dataclass(frozen=True)
class PointCell:
    always: float
    n: int
    experiment: int = 10

    @property
    def tag(self) -> str:
        return f"exp10-a{int(round(100 * self.always)):02d}-n{self.n}"


def cells_point() -> list[PointCell]:
    return [PointCell(a, n) for a in (0.0, 0.02, 0.06) for n in (600, 1500)]


def point_dgp(always: float, master: int):
    """Three latent profiles with helped shares 0.1, 0.3 and 0.5, no hurt units, the
    always share ``always`` and almost no choice of x in the free-choice arm."""
    helped = np.array([0.1, 0.3, 0.5])
    types = np.column_stack([1.0 - helped - always, helped, np.zeros(3), np.full(3, always)])
    proto = int(np.random.SeedSequence([master, 10]).generate_state(1)[0])
    return make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=0.0,
                           type_probs=types, choice_base=[-6.0, -6.0, -6.0], seed=proto)


def point_data(cell: PointCell, rep: int, master: int):
    key = [master, 10, int(round(100 * cell.always)), cell.n, rep]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    dgp = point_dgp(cell.always, master)
    truth = dgp.truth()
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    return key, dgp, truth, data, eval_data


# ---------------------------------------------------------------------------
# Rows


def whole_sample(data: Design, key: list[int]) -> dict:
    """Whole-sample intervals: 0.95 and 0.975 per side as in Q14 (first two children of
    the sequence extended by 3), 0.9875 per side from the third child, and the intervals
    of the forced-treatment arms at 0.95 and 0.9875 with the same draws."""
    s = np.random.SeedSequence(key + [3]).spawn(3)
    out = {}
    for tag, level, seed in (("sim", LEVEL, s[0]), ("sim975", 0.975, s[1]),
                             ("sim9875", RECALIBRATED, s[2])):
        iv = simultaneous_interval(data, level, seed=seed)
        out[f"{tag}_ci_lower"], out[f"{tag}_ci_upper"] = iv.ci_lower, iv.ci_upper
    for tag, level, seed in (("fsim", LEVEL, s[0]), ("fsim9875", RECALIBRATED, s[2])):
        iv = simultaneous_interval(data, level, seed=seed, arms="forced")
        out[f"{tag}_ci_lower"], out[f"{tag}_ci_upper"] = iv.ci_lower, iv.ci_upper
        out[f"{tag}_lower"], out[f"{tag}_upper"] = iv.lower, iv.upper
    return out


def context(dgp, data_eval: Design, q_eval: np.ndarray, sims: dict) -> dict:
    lo, hi = term_values(q_eval, PI)
    flo, fhi = term_values(q_eval, PI, arms="forced")
    return dict(eval=data_eval, q_eval=q_eval,
                sim975=(sims["sim975_ci_lower"], sims["sim975_ci_upper"]),
                bind_lo=lo.argmax(axis=1), bind_hi=hi.argmin(axis=1),
                lo_eval=lo.max(axis=1), hi_eval=hi.min(axis=1), lo_all=lo, hi_all=hi,
                flo_all=flo, fhi_all=fhi, pns_eval=person_pns(dgp, data_eval.features))


def selection_loss(maps: list, fold_of: np.ndarray, data: Design, ctx: dict) -> dict:
    """Share of the evaluation sample whose pair selected at the fitted distribution has
    the width of the binding pair at the exact distribution (Q24), averaged over the
    fold maps with the shares of the folds."""
    share = np.bincount(fold_of, minlength=len(maps)) / data.n
    idx = np.arange(ctx["q_eval"].shape[0])
    width_bind = ctx["hi_eval"] - ctx["lo_eval"]
    zero, regret = 0.0, 0.0
    for f, fold_map in enumerate(maps):
        i_lo, i_hi = fitted_terms(fold_map[1].predict(ctx["eval"]), PI)
        width_sel = ctx["hi_all"][idx, i_hi] - ctx["lo_all"][idx, i_lo]
        zero += share[f] * float((width_sel - width_bind <= TOL).mean())
        regret += share[f] * float((width_sel - width_bind).mean())
    return dict(zero_loss_share=zero, mean_selection_loss=regret)


def forced_row(base: dict, data: Design, fold_of: np.ndarray, maps: list, sims: dict,
               ctx: dict) -> dict:
    """The proposed estimator with the terms of the forced-treatment arms (Q22)."""
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps, arms="forced")
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    comb = intersect((wide.ci_lower, wide.ci_upper),
                     (sims["fsim9875_ci_lower"], sims["fsim9875_ci_upper"]))
    share = np.bincount(fold_of, minlength=len(maps)) / data.n
    pop = np.zeros(2)
    for f, fold_map in enumerate(maps):
        train = data.subset(np.flatnonzero(fold_of != f))
        pop += share[f] * np.array(map_bounds(train, fold_map, ctx["eval"], ctx["q_eval"],
                                              arms="forced"))
    return dict(base, estimator="person-classes-forced", error="", folds=len(maps),
                sel_lower=est.lower, sel_upper=est.upper,
                sel_ci_lower=est.ci_lower, sel_ci_upper=est.ci_upper,
                sel975_ci_lower=wide.ci_lower, sel975_ci_upper=wide.ci_upper,
                sel_avg_ci_lower=est.pooled_ci_lower, sel_avg_ci_upper=est.pooled_ci_upper,
                comb9875_ci_lower=comb[0], comb9875_ci_upper=comb[1],
                pop_lower=float(pop[0]), pop_upper=float(pop[1]))


def subgroup_row(base: dict, data: Design, fold_of: np.ndarray, part0: Design, tuned0: dict,
                 rep: int, ctx: dict) -> dict:
    """Labels and terms from the three-class model fitted on fold 1, bounds per label on
    the units of fold 0 alone, intervals at the level 1 - 0.05/K (Q23)."""
    logistic = LogisticRelevance(tuned0["p_log"]).fit(part0)
    model = class_model(LABEL_K, tuned0["p_class"][LABEL_K], rep, part0, logistic)
    h_lo, h_hi, _, _ = fold_scores(data, fold_of, [("person", model), None])
    rows0 = np.flatnonzero(fold_of == 0)
    sub = data.subset(rows0)
    labels = np.asarray(model.memberships(sub)).argmax(axis=1)
    found = label_bounds(sub, labels, np.zeros(rows0.size, dtype=int), h_lo[rows0],
                         h_hi[rows0], LEVEL, joint=True)
    row = dict(base, estimator="labels-single-split", error="", labels=len(found))
    if not found:
        return row
    lab_ev = np.asarray(model.memberships(ctx["eval"])).argmax(axis=1)
    vals = []
    for b in found:
        member = lab_ev == b.label
        if not member.any():
            return row
        vals.append((ctx["pns_eval"][member].mean(), ctx["lo_eval"][member].mean(),
                     ctx["hi_eval"][member].mean(), b.ci_lower, b.ci_upper))
    a = np.array(sorted(vals))
    lo, hi = a[:, 3], a[:, 4]
    row.update(label_cover_truth=bool(((lo <= a[:, 0]) & (a[:, 0] <= hi)).all()),
               label_cover_lower=bool(((lo <= a[:, 1]) & (a[:, 1] <= hi)).all()),
               label_cover_upper=bool(((lo <= a[:, 2]) & (a[:, 2] <= hi)).all()),
               label_length=float((hi - lo).mean()),
               label_disjoint=bool((lo[:, None] > hi[None, :]).any()))
    return row


def run_review(args) -> list[dict]:
    """Rows of one replicate. ``args`` holds the label of the experiment, the cell, the
    replicate and the master seed."""
    label, cell, rep, master = args
    if label == "10":
        key, dgp, truth, data, eval_data = point_data(cell, rep, master)
    else:
        key, dgp, truth, data, eval_data = replicate_data(cell, rep, master)
    sims = whole_sample(data, key)
    index = label in ("4", "5")
    base = dict(experiment=int(label), n=cell.n, replicate=rep, true_pns=truth["PNS"],
                purity=np.nan if (index or label == "10") else cell.purity,
                decoy=False if (index or label == "10") else cell.decoy,
                k=4 if index else (3 if label == "10" else cell.k),
                always=cell.always if label == "10" else np.nan, **sims)
    if label == "7":
        return [dict(base, estimator="whole-sample")]
    q_eval = dgp.exact_relevance(eval_data.features)
    ctx = context(dgp, eval_data, q_eval, sims)
    base.update(full_lower=float(ctx["lo_eval"].mean()), full_upper=float(ctx["hi_eval"].mean()),
                forced_full_lower=float(ctx["flo_all"].max(axis=1).mean()),
                forced_full_upper=float(ctx["fhi_all"].min(axis=1).mean()))
    seeds = np.random.SeedSequence(key + [4]).spawn(12)
    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    rows = []
    t0 = time.time()
    try:
        tuned, maps, parts = [], [], []
        for f in (0, 1):
            part = data.subset(np.flatnonzero(fold_of != f))
            tuned.append(tune_fold(part, seeds[f], rep, False))
            maps.append(fold_maps(part, tuned[-1], rep, False))
            parts.append(part)
    except Exception as exc:  # recorded, never rerun
        return [dict(base, estimator="fit", error=f"{type(exc).__name__}: {exc}",
                     traceback=traceback.format_exc(limit=3))]
    fit_seconds = time.time() - t0
    names = REDUCED if label == "10" else ("person-classes",)
    for name in names:
        try:
            row = bounds_row(base, name, data, fold_of, [m[name] for m in maps], ctx)
            comb = intersect((row["sel975_ci_lower"], row["sel975_ci_upper"]),
                             (sims["sim9875_ci_lower"], sims["sim9875_ci_upper"]))
            row.update(comb9875_ci_lower=comb[0], comb9875_ci_upper=comb[1])
            if name == "person-classes":
                row.update(selection_loss([m[name] for m in maps], fold_of, data, ctx))
        except Exception as exc:
            row = dict(base, estimator=name, error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc(limit=3))
        row["fit_seconds"] = fit_seconds
        rows.append(row)
    if label != "10":
        for build in (lambda: forced_row(base, data, fold_of,
                                         [m["person-classes"] for m in maps], sims, ctx),
                      lambda: subgroup_row(base, data, fold_of, parts[0], tuned[0], rep, ctx)):
            try:
                rows.append(build())
            except Exception as exc:
                rows.append(dict(base, estimator="check", error=f"{type(exc).__name__}: {exc}",
                                 traceback=traceback.format_exc(limit=3)))
    return rows


def run_arms_ht(args) -> list[dict]:
    """Experiment 9 with both forms of the weighted arm means (Q25); the data, the
    encoders and the folds of ``simulation_more.run_arms``."""
    label, cell, rep, master = args
    key = [master, 9, cell.n, rep]
    seq = np.random.SeedSequence(key)
    rng = np.random.default_rng(seq)
    proto_seed = sm.child_seed(master, 9, 0, rep)
    base_dgp = sm.make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                                  type_probs=sm.purity_compositions(3, 0.85), seed=proto_seed)
    dgp = sm.with_covariate_arms(base_dgp, sm.ARM_COLUMNS, sm.ARM_STRENGTH, seed=proto_seed)
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    q_eval = dgp.exact_relevance(eval_data.features)
    p_arm = dgp.arm_probabilities(data.features)
    weights = 1.0 / p_arm[np.arange(data.n), data.arm]
    lo_c, hi_c = sm.tp_bounds_from_q(q_eval)
    base = dict(experiment=9, n=cell.n, replicate=rep, true_pns=base_dgp.truth()["PNS"],
                full_lower=float(lo_c.mean()), full_upper=float(hi_c.mean()))
    eval_fold = np.random.default_rng(seq.spawn(1)[0]).integers(0, 2, size=N_EVAL)
    rows = []
    for name, encoder in (("plain", sm.OneStratum()),
                          ("bottleneck-logistic", sm.DistributionEncoder(
                              k=3, rule="bottleneck", seed=rep, max_fit=sm.MAX_FIT))):
        try:
            cf, fo = sm.crossfit(data, encoder, folds=2, seed=rep)
            g = cf.memberships(data, fo)
            train_g = cf.training_memberships(data, fo)
            g_eval = cf.memberships(eval_data, eval_fold)
            pop = sm.stratified_width(q_eval, g_eval, PI)
            for form in ("hajek", "horvitz-thompson"):
                est = stratum_term_bounds(data, g, fo, train_g, weights=weights, weighting=form)
                rows.append(dict(base, estimator=f"{name}, weighted, {form}", error="",
                                 pop_lower=pop[0], pop_upper=pop[1],
                                 sel_lower=est.lower, sel_upper=est.upper,
                                 sel_se_lower=est.se_lower, sel_se_upper=est.se_upper,
                                 sel_ci_lower=est.ci_lower, sel_ci_upper=est.ci_upper))
        except Exception as exc:
            rows.append(dict(base, estimator=name, error=f"{type(exc).__name__}: {exc}",
                             traceback=traceback.format_exc(limit=3)))
    return rows


# ---------------------------------------------------------------------------
# Entry point


PLANS = {
    "10": (cells_point, 1000, lambda c: c.tag, run_review),
    "1": (cells_exp1, 200, cell_tag, run_review),
    "2": (cells_exp2, 200, cell_tag, run_review),
    "3": (cells_exp3, 200, cell_tag, run_review),
    "4": (lambda: cells_index(4), 200, lambda c: c.tag, run_review),
    "5": (lambda: cells_index(5), 200, lambda c: c.tag, run_review),
    "7": (cells_tied, sm.TIED_REPLICATES, tag_of, run_review),
    "9": (sm.cells_arms, 200, lambda c: c.tag, run_arms_ht),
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
        for label, (make_cells, _, tag, _) in PLANS.items():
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
            make_cells, reps, tag, runner = PLANS[label]
            reps = args.limit or reps
            cells = [c for c in make_cells() if not only or any(s in tag(c) for s in only)]
            for i, cell in enumerate(cells):
                part = out / "parts" / f"review-{tag(cell)}.csv"
                if part.exists() and pd.read_csv(part)["replicate"].nunique() == reps:
                    continue
                tasks = [(label, cell, r, args.seed) for r in range(reps)]
                rows = [row for res in ex.map(runner, tasks, chunksize=2) for row in res]
                pd.DataFrame(rows).to_csv(part, index=False)
                print(f"exp{label}: cell {i + 1}/{len(cells)} ({tag(cell)}), "
                      f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
