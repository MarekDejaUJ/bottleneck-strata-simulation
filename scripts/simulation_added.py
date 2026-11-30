"""Simulation study of strata for bounds on probabilities of causation: first stages
tuned inside the fitting fold, the latent-class relevance model, the choice of the family
of the selection map, bounds per subgroup and five folds.

Implements PROTOCOL.md for the estimators of questions Q14 to Q17 on the data sets of
Experiments 1 to 5 and 7. The data set of a replicate is the data set of
``simulation.py`` and ``simulation_more.py``: the same seed sequence, population, sample
and folds. Usage:

    python simulation_added.py --experiment all --workers 14     # every cell
    python simulation_added.py --limit 2 --seed 4242 --out tmp   # harness test only
    python simulation_added.py --list                            # tags of all cells
    python simulation_added.py --cell exp4-n1500 --workers 24    # one cell, for a job array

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
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from simulation import (  # noqa: E402
    BOOT,
    MASTER_SEED,
    N_EVAL,
    PI,
    build_dgp,
    cell_tag,
    cells_exp1,
    cells_exp2,
    cells_exp3,
    crossfit_from,
    population_pn_ps,
)
from simulation_more import (  # noqa: E402
    INDEX_KIND,
    TIED_REPLICATES,
    IndexCell,
    OneStratum,
    boost,
    cells_index,
    cells_tied,
    child_seed,
    tag_of,
)

from ibstrata.choice import choose_family, inner_split, log_probability, map_gains  # noqa: E402
from ibstrata.latent import LatentClassRelevance  # noqa: E402
from ibstrata.patterns import term_values  # noqa: E402
from ibstrata.selection import (  # noqa: E402
    fitted_terms,
    fold_scores,
    intersect,
    label_bounds,
    map_bounds,
    score_bounds,
    simultaneous_interval,
)
from ibstrata.simulate import make_index_dgp  # noqa: E402
from ibstrata.strata import ClassifierRelevance, DistributionEncoder, choose_strata  # noqa: E402
from ibstrata.stratify import (  # noqa: E402
    Design,
    LogisticRelevance,
    _fold_labels,
    selected_term_bounds,
)

# Candidates of the choices inside the fitting fold.
K_VALUES = (2, 3, 4, 6)
LOGISTIC_PENALTIES = (1.0, 10.0, 100.0)
CLASS_PENALTIES = (1.0, 10.0, 30.0)
LABEL_K = 3
LEVEL = 0.95

# Families of the two choices, with the estimator that supplies the map of the family.
CHOICE = {"clusters-tuned": "clusters-tuned", "boost-clusters": "boost-clusters",
          "person-classes": "person-classes-rule"}
CHOICE_FIT = {"clusters-tuned": "clusters-tuned", "boost-clusters": "boost-clusters",
              "person-classes": "person-classes"}

# Estimators with two folds, in the order of the rows.
TWO_FOLDS = ("one-stratum", "clusters", "clusters-tuned", "boost-clusters",
             "person-logistic-tuned", "person-classes", "person-classes-guard",
             "person-classes-rule", "classes-strata", "choice", "choice-fit")
REDUCED = ("one-stratum", "clusters-tuned", "person-classes")
LABEL_RULES = ("labels-clusters", "labels-classes", "labels-classes-person")
# Estimators with strata that also receive intervals for PN and PS.
RATIO_RULES = ("clusters-tuned", "classes-strata")


# ---------------------------------------------------------------------------
# Cells and data sets


def five_fold_cell(cell) -> bool:
    """Cells of Experiments 1 to 5 that run the estimators with five folds: Experiment 4
    up to n = 1,500 and the cells of Experiment 1 with three regimes and decoy structure
    at purity 0 and 0.85."""
    if isinstance(cell, IndexCell):
        return cell.experiment == 4 and cell.n <= 1500
    return (cell.experiment == 1 and cell.k == 3 and cell.decoy
            and cell.purity in (0.0, 0.85))


def replicate_data(cell, rep: int, master: int):
    """Seed key, population, true values, sample and evaluation sample of a replicate, as
    drawn by ``simulation.py`` (Experiments 1 to 3 and 7) and ``simulation_more.py``
    (Experiments 4 and 5)."""
    if isinstance(cell, IndexCell):
        key = [master, cell.experiment, cell.n, rep]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        pop_seed = child_seed(master, cell.experiment, 0, rep)
        dgp = make_index_dgp(INDEX_KIND[cell.experiment], d=10, strength=1.2, confounding=1.0,
                             seed=pop_seed)
        truth = dgp.truth(400_000, seed=pop_seed)
    else:
        key = [master, cell.experiment, int(cell.purity * 100), int(cell.decoy), cell.n,
               cell.k, rep]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        dgp = build_dgp(cell, master, rep)
        truth = dgp.truth()
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    return key, dgp, truth, data, eval_data


def person_pns(dgp, features: np.ndarray) -> np.ndarray:
    """True PNS at every covariate value: the probability of the response type helped."""
    if hasattr(dgp, "posterior"):
        return dgp.posterior(features) @ np.asarray(dgp.type_probs)[:, 1]
    return dgp.type_probs(features)[:, 1]


# ---------------------------------------------------------------------------
# Choices inside the fitting fold


def clusters(k: int, seed: int, part: Design, model) -> DistributionEncoder:
    """k-means clusters of the fitted distributions of a fitted relevance model."""
    return DistributionEncoder(k=k, rule="kmeans", seed=seed).fit(part, model=model)


def class_model(k: int, penalty: float, seed: int, part: Design, logistic) -> LatentClassRelevance:
    """Latent-class model started from the k-means clusters of the fitted distributions
    of a logistic relevance model fitted on the same persons."""
    start = clusters(k, seed, part, logistic).memberships(part)
    return LatentClassRelevance(k=k, penalty=penalty).fit(part, start)


def tune_fold(part: Design, split_seed, kseed: int, full: bool) -> dict:
    """Choices from the persons outside a fold. On one inner split the function chooses
    the penalty of the logistic relevance model and, for every number of classes, the
    penalty of the latent-class model by the log probability of the observed cells of the
    second half, measures the gain of every candidate map against one pair of terms on
    the second half, and applies the rule for the number of strata or classes and the
    choice of the family. With ``full`` false only the candidates of ``REDUCED`` enter."""
    inner = inner_split(part, split_seed)
    fit_part = part.subset(np.flatnonzero(inner == 0))
    val_rows = np.flatnonzero(inner == 1)
    logistic = {p: LogisticRelevance(p).fit(fit_part) for p in LOGISTIC_PENALTIES}
    fit_log = {p: log_probability(m, part, val_rows) for p, m in logistic.items()}
    p_log = max(LOGISTIC_PENALTIES, key=lambda p: fit_log[p])
    maps = {}
    for k in K_VALUES:
        maps[("clusters-tuned", k)] = ("strata", clusters(k, kseed, fit_part, logistic[p_log]))
    if full:
        boosted = ClassifierRelevance(boost).fit(fit_part)
        for k in K_VALUES:
            maps[("clusters", k)] = (maps[("clusters-tuned", k)] if p_log == 1.0 else
                                     ("strata", clusters(k, kseed, fit_part, logistic[1.0])))
            maps[("boost-clusters", k)] = ("strata", clusters(k, kseed, fit_part, boosted))
    fit_class, p_class = {}, {}
    for k in K_VALUES:
        start = maps[("clusters-tuned", k)][1].memberships(fit_part)
        best = None
        for p in CLASS_PENALTIES:
            model = LatentClassRelevance(k=k, penalty=p).fit(fit_part, start)
            score = log_probability(model, part, val_rows)
            if best is None or score > best[0]:
                best = (score, p, model)
        fit_class[k], p_class[k] = best[0], best[1]
        maps[("person-classes", k)] = ("person", best[2])
    gains = map_gains(part, inner, maps)
    families = sorted({fam for fam, _ in maps}, key=["clusters", "clusters-tuned",
                                                     "boost-clusters", "person-classes"].index)
    by_family = {fam: {k: gains[(fam, k)] for k in K_VALUES} for fam in families}
    number = {fam: choose_strata(by_family[fam], 0.0) for fam in families}
    k_fit = max(K_VALUES, key=lambda k: fit_class[k])
    out = dict(p_log=p_log, p_class=p_class, k_fit=k_fit, number=number, gains=gains,
               gain_fit=gains[("person-classes", k_fit)], choice=None, choice_fit=None)
    if full:
        out["choice"], _ = choose_family({fam: by_family[fam] for fam in CHOICE})
        with_fit = {fam: by_family[fam] for fam in ("clusters-tuned", "boost-clusters")}
        with_fit["person-classes"] = {k_fit: gains[("person-classes", k_fit)]}
        out["choice_fit"], _ = choose_family(with_fit)
    return out


def fold_maps(part: Design, tuned: dict, kseed: int, full: bool) -> dict:
    """Selection maps of one fold, fitted on all persons outside the fold with the
    choices of :func:`tune_fold`. ``None`` stands for one pair of terms."""
    logistic = LogisticRelevance(tuned["p_log"]).fit(part)
    number = tuned["number"]
    cache = {}

    def strata(k, model):
        return None if k <= 1 else ("strata", clusters(k, kseed, part, model))

    def classes(k):
        if k not in cache:
            cache[k] = class_model(k, tuned["p_class"][k], kseed, part, logistic)
        return cache[k]

    k_fit = tuned["k_fit"]
    out = {"one-stratum": None,
           "clusters-tuned": strata(number["clusters-tuned"], logistic),
           "person-classes": ("person", classes(k_fit))}
    if not full:
        return out
    plain = logistic if tuned["p_log"] == 1.0 else LogisticRelevance(1.0).fit(part)
    out["clusters"] = strata(number["clusters"], plain)
    out["boost-clusters"] = strata(number["boost-clusters"], ClassifierRelevance(boost).fit(part))
    out["person-logistic-tuned"] = ("person", logistic)
    out["person-classes-guard"] = out["person-classes"] if tuned["gain_fit"][0] > 0.0 else None
    k_rule = number["person-classes"]
    out["person-classes-rule"] = None if k_rule <= 1 else ("person", classes(k_rule))
    out["classes-strata"] = ("strata", classes(k_fit))
    out["choice"] = None if tuned["choice"] is None else out[CHOICE[tuned["choice"]]]
    out["choice-fit"] = (None if tuned["choice_fit"] is None
                         else out[CHOICE_FIT[tuned["choice_fit"]]])
    out["labels-clusters"] = ("strata", clusters(LABEL_K, kseed, part, logistic))
    out["labels-classes"] = ("strata", classes(LABEL_K))
    out["labels-classes-person"] = ("person", classes(LABEL_K))
    return out


def describe(fold_map) -> tuple[str, int, float]:
    """Family, number of strata or classes and penalty of the first stage of a map."""
    if fold_map is None:
        return "one", 1, np.nan
    kind, fitted = fold_map
    if isinstance(fitted, LatentClassRelevance):
        return ("classes" if kind == "person" else "classes-strata"), fitted.k, fitted.penalty
    if isinstance(fitted, LogisticRelevance):
        return "logistic", 0, fitted.penalty
    model = fitted._model
    if isinstance(model, ClassifierRelevance):
        return "boost-clusters", fitted.k, np.nan
    return "clusters", fitted.k, model.penalty


# ---------------------------------------------------------------------------
# Rows


def bounds_row(base: dict, name: str, data: Design, fold_of: np.ndarray, maps: list,
               ctx: dict) -> dict:
    """Row of an estimator: estimates as sums of arm means adjusted by fitted means,
    intervals, the population value of the maps, and the choices of the folds."""
    folds = len(maps)
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps)
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    sim = ctx["sim975"]
    comb = intersect((wide.ci_lower, wide.ci_upper), sim)
    comb_avg = intersect((wide.pooled_ci_lower, wide.pooled_ci_upper), sim)
    share = np.bincount(fold_of, minlength=folds) / data.n
    pop = np.zeros(2)
    rmse, agree_lo, agree_hi, logp, persons = 0.0, 0.0, 0.0, 0.0, 0
    for f, fold_map in enumerate(maps):
        train = data.subset(np.flatnonzero(fold_of != f))
        pop += share[f] * np.array(map_bounds(train, fold_map, ctx["eval"], ctx["q_eval"]))
        if fold_map is not None and fold_map[0] == "person":
            fitted = fold_map[1].predict(ctx["eval"])
            e_lo, e_hi = fitted_terms(fitted, PI)
            rmse += share[f] * float(np.sqrt(((fitted - ctx["q_eval"]) ** 2).sum(axis=1).mean()))
            agree_lo += share[f] * float((e_lo == ctx["bind_lo"]).mean())
            agree_hi += share[f] * float((e_hi == ctx["bind_hi"]).mean())
            logp += share[f] * log_probability(fold_map[1], ctx["eval"])
            persons += 1
    row = dict(base, estimator=name, error="", folds=folds,
               sel_lower=est.lower, sel_upper=est.upper,
               sel_se_lower=est.se_lower, sel_se_upper=est.se_upper,
               sel_ci_lower=est.ci_lower, sel_ci_upper=est.ci_upper,
               sel_avg_ci_lower=est.pooled_ci_lower, sel_avg_ci_upper=est.pooled_ci_upper,
               sel975_ci_lower=wide.ci_lower, sel975_ci_upper=wide.ci_upper,
               sel_avg975_ci_lower=wide.pooled_ci_lower,
               sel_avg975_ci_upper=wide.pooled_ci_upper,
               comb_ci_lower=comb[0], comb_ci_upper=comb[1],
               combavg_ci_lower=comb_avg[0], combavg_ci_upper=comb_avg[1],
               pop_lower=float(pop[0]), pop_upper=float(pop[1]),
               loss=(base["full_lower"] - float(pop[0])) + (float(pop[1]) - base["full_upper"]))
    if persons == folds:
        row.update(fit_rmse=rmse, agree_lower=agree_lo, agree_upper=agree_hi,
                   eval_log_prob=logp)
    for f, fold_map in enumerate(maps):
        family, k, penalty = describe(fold_map)
        row.update({f"family_fold{f}": family, f"k_fold{f}": k, f"penalty_fold{f}": penalty})
    return row


def ratio_columns(data: Design, fold_of: np.ndarray, maps: list, seeds) -> dict:
    """Estimates and intervals for PN and PS with the terms of the strata of the fold
    maps selected out of fold (``ibstrata.stratify.selected_term_bounds``)."""
    encoders = [OneStratum() if m is None else m[1] for m in maps]
    cf = crossfit_from(data, encoders)
    g = cf.memberships(data, fold_of)
    train_g = cf.training_memberships(data, fold_of)
    out = {}
    for qn, seed in zip(("pn", "ps"), seeds):
        s = selected_term_bounds(data, g, fold_of, train_g, boot=BOOT, seed=seed, quantity=qn)
        out.update({f"sel_{qn}_lower": s.lower, f"sel_{qn}_upper": s.upper,
                    f"sel_{qn}_ci_lower": s.ci_lower, f"sel_{qn}_ci_upper": s.ci_upper})
    return out


def label_row(base: dict, name: str, data: Design, fold_of: np.ndarray, encoders: list,
              maps: list, dgp, ctx: dict) -> dict:
    """Row of the bounds per label. ``encoders`` give the labels of the two folds, mapped
    onto common labels; ``maps`` give the terms. The intervals have the joint level
    ``LEVEL``; a label is compared with the true PNS of its persons and with the ends of
    the bounds of its persons with the full covariates."""
    ev = ctx["eval"]
    cf = crossfit_from(data, encoders)
    labels = cf.memberships(data, fold_of).argmax(axis=1)
    h_lo, h_hi, _, _ = fold_scores(data, fold_of, maps)
    found = label_bounds(data, labels, fold_of, h_lo, h_hi, LEVEL, joint=True)
    row = dict(base, estimator=name, error="", folds=2, labels=len(found))
    if not found:
        return row
    truth = np.full((2, cf.k, 3), np.nan)
    for f, enc in enumerate(encoders):
        lab_ev = cf.maps[f][np.asarray(enc.memberships(ev)).argmax(axis=1)]
        for t in range(cf.k):
            member = lab_ev == t
            if member.any():
                truth[f, t] = (ctx["pns_eval"][member].mean(), ctx["lo_eval"][member].mean(),
                               ctx["hi_eval"][member].mean())
    values = []
    for b in found:
        size = np.array([((labels == b.label) & (fold_of == f)).sum() for f in (0, 1)], float)
        target = (size / size.sum()) @ truth[:, b.label]
        values.append((target[0], b.share, b.lower, b.upper, b.ci_lower, b.ci_upper,
                       target[1], target[2]))
    a = np.array(sorted(values))
    if np.isnan(a).any():
        return row
    lo, hi = a[:, 4], a[:, 5]
    row.update(label_cover_truth=bool(((lo <= a[:, 0]) & (a[:, 0] <= hi)).all()),
               label_cover_lower=bool(((lo <= a[:, 6]) & (a[:, 6] <= hi)).all()),
               label_cover_upper=bool(((lo <= a[:, 7]) & (a[:, 7] <= hi)).all()),
               label_length=float((hi - lo).mean()),
               label_disjoint=bool((lo[:, None] > hi[None, :]).any()),
               label_truth_range=float(a[:, 0].max() - a[:, 0].min()))
    for j, v in enumerate(a):
        row.update({f"label{j}_true_pns": v[0], f"label{j}_share": v[1],
                    f"label{j}_lower": v[2], f"label{j}_upper": v[3],
                    f"label{j}_ci_lower": v[4], f"label{j}_ci_upper": v[5],
                    f"label{j}_full_lower": v[6], f"label{j}_full_upper": v[7]})
    return row


def run_added(args) -> list[dict]:
    """Rows of one replicate. ``args`` holds the label of the experiment, the cell, the
    replicate and the master seed."""
    label, cell, rep, master = args
    key, dgp, truth, data, eval_data = replicate_data(cell, rep, master)
    q_eval = dgp.exact_relevance(eval_data.features)
    lo_eval, hi_eval = term_values(q_eval, PI)
    full_lower, full_upper = float(lo_eval.max(axis=1).mean()), float(hi_eval.min(axis=1).mean())
    sim_seeds = np.random.SeedSequence(key + [3]).spawn(2)
    s95 = simultaneous_interval(data, 0.95, seed=sim_seeds[0])
    s975 = simultaneous_interval(data, 0.975, seed=sim_seeds[1])
    index = isinstance(cell, IndexCell)
    full_pn_ps = population_pn_ps(q_eval, None)
    base = dict(experiment=7 if label == "7" else cell.experiment,
                purity=np.nan if index else cell.purity, decoy=False if index else cell.decoy,
                n=cell.n, k=4 if index else cell.k, replicate=rep, true_pns=truth["PNS"],
                true_pn=truth["PN"], true_ps=truth["PS"],
                full_lower=full_lower, full_upper=full_upper,
                full_pn_lower=full_pn_ps["pn_lower"], full_pn_upper=full_pn_ps["pn_upper"],
                full_ps_lower=full_pn_ps["ps_lower"], full_ps_upper=full_pn_ps["ps_upper"],
                sim_ci_lower=s95.ci_lower, sim_ci_upper=s95.ci_upper,
                sim975_ci_lower=s975.ci_lower, sim975_ci_upper=s975.ci_upper,
                eval_log_prob_exact=float(np.log(
                    q_eval[np.arange(N_EVAL), eval_data.cell()] / PI[eval_data.arm]).mean()))
    ctx = dict(eval=eval_data, q_eval=q_eval, sim975=(s975.ci_lower, s975.ci_upper),
               bind_lo=lo_eval.argmax(axis=1), bind_hi=hi_eval.argmin(axis=1),
               lo_eval=lo_eval.max(axis=1), hi_eval=hi_eval.min(axis=1),
               pns_eval=person_pns(dgp, eval_data.features))
    seeds = np.random.SeedSequence(key + [4]).spawn(12)
    full = label != "7"
    rows = []

    def guarded(name, build, extra=None):
        t0 = time.time()
        try:
            row = build()
        except Exception as exc:  # recorded in the row of the estimator, never rerun
            row = dict(base, estimator=name, error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc(limit=3))
        row["seconds"] = time.time() - t0
        row.update(extra or {})
        rows.append(row)

    def fit_all(fold_of, split_seeds, whole):
        """Choices and maps of every fold; a failure is recorded for every estimator."""
        t0 = time.time()
        tuned, maps = [], []
        for f in range(int(fold_of.max()) + 1):
            part = data.subset(np.flatnonzero(fold_of != f))
            tuned.append(tune_fold(part, split_seeds[f], rep, whole))
            maps.append(fold_maps(part, tuned[-1], rep, whole))
        return tuned, maps, time.time() - t0

    def run_folds(fold_of, split_seeds, whole, names, suffix):
        try:
            tuned, maps, seconds = fit_all(fold_of, split_seeds, whole)
        except Exception as exc:
            for name in names:
                rows.append(dict(base, estimator=name + suffix,
                                 error=f"{type(exc).__name__}: {exc}",
                                 traceback=traceback.format_exc(limit=3)))
            return None, None
        folds = len(maps)
        extra = {"fit_seconds": seconds}
        for f in range(folds):
            extra[f"logistic_penalty_fold{f}"] = tuned[f]["p_log"]
            extra[f"gain_fit_fold{f}"] = tuned[f]["gain_fit"][0]
            extra[f"gain_fit_se_fold{f}"] = tuned[f]["gain_fit"][1]
            if whole:
                extra[f"choice_fold{f}"] = tuned[f]["choice"] or "one"
                extra[f"choice_fit_fold{f}"] = tuned[f]["choice_fit"] or "one"
        for name in names:
            guarded(name + suffix, lambda name=name: bounds_row(
                base, name + suffix, data, fold_of, [m[name] for m in maps], ctx), extra)
        return tuned, maps

    def add_ratios(fold_of, maps):
        """Intervals for PN and PS, written into the rows of the estimators with strata."""
        for j, name in enumerate(RATIO_RULES):
            row = next(r for r in rows if r["estimator"] == name)
            if row.get("error"):
                continue
            try:
                row.update(ratio_columns(data, fold_of, [m[name] for m in maps],
                                         seeds[8 + 2 * j:10 + 2 * j]))
            except Exception as exc:  # recorded in the row of the estimator
                row["ratio_error"] = f"{type(exc).__name__}: {exc}"

    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    _, maps = run_folds(fold_of, seeds[:2], full, TWO_FOLDS if full else REDUCED, "")
    if full and maps is not None:
        add_ratios(fold_of, maps)
        for name in LABEL_RULES:
            source = "labels-classes" if name == "labels-classes-person" else name
            guarded(name, lambda name=name, source=source: label_row(
                base, name, data, fold_of, [m[source][1] for m in maps],
                [m[name] for m in maps], dgp, ctx))
    if full and five_fold_cell(cell):
        five = _fold_labels(data, 5, np.random.default_rng(seeds[2]))
        run_folds(five, seeds[3:8], False, REDUCED[1:], "-f5")
    return rows


# ---------------------------------------------------------------------------
# Entry point


PLANS = {
    "4": (lambda: cells_index(4), 200, lambda c: c.tag),
    "5": (lambda: cells_index(5), 200, lambda c: c.tag),
    "1": (cells_exp1, 200, cell_tag),
    "2": (cells_exp2, 200, cell_tag),
    "3": (cells_exp3, 200, cell_tag),
    "7": (cells_tied, TIED_REPLICATES, tag_of),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=[*PLANS, "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="replicates per cell (harness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=MASTER_SEED,
                    help="master seed (harness tests use a seed other than the seed of the study)")
    ap.add_argument("--only", default="",
                    help="comma-separated parts of cell tags; other cells are skipped")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--cell", default="",
                    help="run the one cell with this tag and write its part only (job arrays)")
    ap.add_argument("--list", action="store_true", help="print the tags of all cells and stop")
    args = ap.parse_args()
    if args.list:
        for make_cells, _, tag in PLANS.values():
            for cell in make_cells():
                print(tag(cell))
        return
    only = [s for s in args.only.split(",") if s]
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    wanted = list(PLANS) if args.experiment == "all" else [args.experiment]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for label in wanted:
            make_cells, reps, tag = PLANS[label]
            reps = args.limit or reps
            cells = [c for c in make_cells() if not only or any(s in tag(c) for s in only)]
            if args.cell:
                cells = [c for c in cells if tag(c) == args.cell]
            if not cells:
                continue
            frames = []
            for i, cell in enumerate(cells):
                part = out / "parts" / f"added-{tag(cell)}.csv"
                if part.exists():
                    df = pd.read_csv(part, dtype={"error": str})
                    if df["replicate"].nunique() == reps:
                        frames.append(df)
                        continue
                tasks = [(label, cell, r, args.seed) for r in range(reps)]
                rows = [row for res in ex.map(run_added, tasks, chunksize=2) for row in res]
                pd.DataFrame(rows).to_csv(part, index=False)
                frames.append(pd.read_csv(part, dtype={"error": str}))
                print(f"exp{label}: cell {i + 1}/{len(cells)} ({tag(cell)}), "
                      f"{time.time() - t0:.0f}s", flush=True)
            if not args.cell:
                pd.concat(frames, ignore_index=True).to_csv(
                    out / "tables" / f"exp{label}-added-replicates.csv", index=False)


if __name__ == "__main__":
    main()
