"""Experiments 4 to 9 of the simulation study (PROTOCOL.md). Usage:

    python simulation_more.py --experiment all --workers 8            # the study
    python simulation_more.py --experiment 4 --limit 2 --out tmp      # harness test only
    python simulation_more.py --list                                  # tags of all cells
    python simulation_more.py --cell exp4-n600 --workers 48           # one cell, for a job array

Experiment 4: graded heterogeneity. Experiment 5: interactions. Experiment 6: clustering
rules under rare outcomes and unequal design arms. Experiment 7: the cells of Experiment 1
with tied terms, 1,000 replicates. Experiment 8: clustering rules against the error of
the fitted distributions. Experiment 9: design-arm probabilities that depend on
covariates. Every cell is written to ``<out>/parts`` when its replicates are complete,
and a rerun with the same arguments continues with the cells that are missing.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

# One processor thread per worker process: the replicates run in parallel, and the
# numerical libraries read the setting when they are imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from simulation import (
    BOOT,
    MASTER_SEED,
    N_EVAL,
    PI,
    Cell,
    auto_rows,
    binding_patterns,
    finish_rows,
    margin_columns,
    population_pn_ps,
    run_replicate,
    strata_row,
    tp_bounds_from_q,
    unit_rows,
)
from sklearn.ensemble import HistGradientBoostingClassifier

from ibstrata.patterns import (
    binding_pattern,
    covariate_information,
    margin,
    pattern_error,
    pattern_information,
    stratified_width,
    term_values,
)
from ibstrata.selection import (
    fitted_average_bounds,
    fitted_terms,
    simultaneous_interval,
    stratum_term_bounds,
)
from ibstrata.simulate import (
    make_index_dgp,
    make_regime_dgp,
    purity_compositions,
    rare_compositions,
    with_covariate_arms,
)
from ibstrata.strata import ClassifierRelevance, DistributionEncoder
from ibstrata.stratify import (
    BottleneckEncoder,
    LogisticRelevance,
    _fold_labels,
    best_term_pairs,
    crossfit,
    pair_widths,
    pns_terms,
    selected_term_bounds,
)

INDEX_KIND = {4: "graded", 5: "interaction"}
INDEX_N = {4: (600, 1500, 3000, 6000), 5: (600, 1500, 3000)}
INDEX_K = (2, 3, 4, 6, 8)  # fixed numbers of strata in Experiment 4
INDEX_RULE_K = (2, 3, 4, 6)  # numbers of strata offered to the rule
MAX_FIT = 1500  # fitted distributions that enter the annealing of the bottleneck
NEIGHBORS_MAX_N = 1500  # largest sample with the nearest-neighbor relevance model
ALLOCATIONS = ((1 / 3, 1 / 3, 1 / 3), (0.2, 0.2, 0.6), (0.4, 0.4, 0.2))
RULES = ("bottleneck", "kmeans", "kmeans-arm", "kmeans-root")
TIED_REPLICATES = 1000
FIT_SIZES = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)
NOISE_RULES = ("bottleneck", "kmeans", "kmeans-terms", "term-pairs")
SOFT_SHARPNESS = (20.0, 60.0, 200.0)
EXP3_TYPES = ((0.08, 0.66, 0.05, 0.21),
              (0.25, 0.05, 0.52, 0.18),
              (0.58, 0.10, 0.06, 0.26),
              (0.12, 0.20, 0.10, 0.58))
EXP3_CHOICE = (0.7, -0.6, -0.1, 0.3)
ARM_COLUMNS = (0, 1, 2)
ARM_STRENGTH = 0.8


def boost():
    """Flexible relevance model: gradient-boosted trees for the observed cell."""
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=3,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          early_stopping=False, random_state=0)


def logistic_model():
    return LogisticRelevance(1.0)


def boosted_model():
    return ClassifierRelevance(boost)


class OneStratum:
    """Encoder with a single stratum."""

    def fit(self, data):
        return self

    def memberships(self, data):
        return np.ones((data.n, 1))


def child_seed(*key: int) -> int:
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0])


class Collector:
    """Rows of a replicate; a failing estimator is recorded and never rerun."""

    def __init__(self, base: dict):
        self.base, self.rows = base, []

    def add(self, name: str, build) -> None:
        t0 = time.time()
        try:
            new = build()
        except Exception as exc:
            new = [dict(self.base, estimator=name, error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(limit=3))]
        for row in new:
            row["seconds"] = time.time() - t0
        self.rows.extend(new)


# ---------------------------------------------------------------------------
# Experiments 4 and 5: continuous covariates without latent profiles


@dataclass(frozen=True)
class IndexCell:
    experiment: int
    n: int

    @property
    def tag(self) -> str:
        return f"exp{self.experiment}-n{self.n}"


def cells_index(experiment: int) -> list[IndexCell]:
    return [IndexCell(experiment, n) for n in INDEX_N[experiment]]


def run_index(args) -> list[dict]:
    cell, rep, master = args
    key = [master, cell.experiment, cell.n, rep]
    seq = np.random.SeedSequence(key)
    rng = np.random.default_rng(seq)
    pop_seed = child_seed(master, cell.experiment, 0, rep)
    dgp = make_index_dgp(INDEX_KIND[cell.experiment], d=10, strength=1.2, confounding=1.0,
                         seed=pop_seed)
    truth = dgp.truth(400_000, seed=pop_seed)
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    q_eval = dgp.exact_relevance(eval_data.features)
    lo_c, hi_c = tp_bounds_from_q(q_eval)
    full_pn_ps = population_pn_ps(q_eval, None)
    w_eval = pair_widths(q_eval, PI)
    narrowest = {f"best_width_{j}": best_term_pairs(w_eval, j)[1] for j in (2, 3, 4, 6)}
    base = dict(experiment=cell.experiment, purity=np.nan, decoy=False, n=cell.n, k=4,
                replicate=rep, true_pns=truth["PNS"], true_pn=truth["PN"], true_ps=truth["PS"],
                full_lower=float(lo_c.mean()), full_upper=float(hi_c.mean()),
                full_pn_lower=full_pn_ps["pn_lower"], full_pn_upper=full_pn_ps["pn_upper"],
                full_ps_lower=full_pn_ps["ps_lower"], full_ps_upper=full_pn_ps["ps_upper"],
                oracle_lower=np.nan, oracle_upper=np.nan,
                binding_patterns=binding_patterns(q_eval), **narrowest)
    base.update(margin_columns(q_eval))
    eval_fold = np.random.default_rng(seq.spawn(1)[0]).integers(0, 2, size=N_EVAL)
    seeds = iter(np.random.SeedSequence(key + [2]).spawn(200))
    out = Collector(base)
    ctx = {}

    def dist(k, rule="bottleneck", model=None):
        return DistributionEncoder(k=k, rule=rule, seed=rep, make_model=model, max_fit=MAX_FIT)

    def strata(name, encoder):
        def build():
            cf, fo = crossfit(data, encoder, folds=2, seed=rep)
            row, c = strata_row(base, name, data, cf, fo, eval_data, eval_fold, q_eval, seeds)
            ctx[name] = c
            return [row]
        out.add(name, build)

    strata("plain", OneStratum())
    if cell.experiment == 4:
        for k in INDEX_K:
            strata(f"bottleneck-k{k}", dist(k))
        strata("kmeans-k4", dist(4, "kmeans"))
        out.add("bottleneck-auto", lambda: auto_rows(
            base, "bottleneck-auto", data, rep, lambda k: dist(k), INDEX_RULE_K, eval_data,
            eval_fold, q_eval, seeds))
    else:
        strata("bottleneck-k4", dist(4))
        out.add("bottleneck-boost-auto", lambda: auto_rows(
            base, "bottleneck-boost-auto", data, rep, lambda k: dist(k, model=boosted_model),
            INDEX_RULE_K, eval_data, eval_fold, q_eval, seeds))
    strata("bottleneck-boost-k4", dist(4, model=boosted_model))
    if cell.n <= NEIGHBORS_MAX_N:
        strata("bottleneck-neighbors-k4", BottleneckEncoder(k=4, seed=rep))
    fold_of = _fold_labels(data, 2, np.random.default_rng(rep))
    out.add("unit-terms", lambda: unit_rows(
        base, data, fold_of, eval_data, eval_fold, q_eval, logistic_model, "",
        ctx.get("bottleneck-k4"), seeds))
    out.add("unit-terms-boost", lambda: unit_rows(
        base, data, fold_of, eval_data, eval_fold, q_eval, boosted_model, "-boost",
        ctx.get("bottleneck-boost-k4"), seeds))
    finish_rows(out.rows, data, key)
    return out.rows


# ---------------------------------------------------------------------------
# Experiment 6: clustering rules under rare outcomes and unequal design arms


@dataclass(frozen=True)
class RuleCell:
    population: str  # "rare" or "balanced"
    allocation: int  # index into ALLOCATIONS
    n: int

    @property
    def tag(self) -> str:
        return f"exp6-{self.population}-a{self.allocation}-n{self.n}"


def cells_rule() -> list[RuleCell]:
    return [RuleCell(p, a, n) for p in ("rare", "balanced") for a in range(len(ALLOCATIONS))
            for n in (1500, 4000)]


def run_rule(args) -> list[dict]:
    cell, rep, master = args
    pop_index = 0 if cell.population == "rare" else 1
    key = [master, 6, pop_index, cell.allocation, cell.n, rep]
    seq = np.random.SeedSequence(key)
    rng = np.random.default_rng(seq)
    pi = np.asarray(ALLOCATIONS[cell.allocation], dtype=float)
    # one population per replicate, shared by the allocations and the sample sizes
    pop_rng = np.random.default_rng(np.random.SeedSequence([master, 6, pop_index, rep]))
    proto_seed = int(pop_rng.integers(1 << 30))
    if cell.population == "rare":
        types, choice = rare_compositions(pop_rng, k=3, min_gain=0.3)
    else:
        types, choice = purity_compositions(3, 0.85), None
    dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                          pi=tuple(pi), type_probs=types, choice_base=choice, seed=proto_seed)
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    q_eval = dgp.exact_relevance(eval_data.features)
    lo_c, hi_c = term_values(q_eval, pi)
    full_lower, full_upper = float(lo_c.max(axis=1).mean()), float(hi_c.min(axis=1).mean())
    none_lower, none_upper = stratified_width(q_eval, np.ones((N_EVAL, 1)), pi)
    oracle = dgp.oracle_bounds().pns
    base = dict(experiment=6, population=cell.population, allocation=cell.allocation,
                pi_choice=float(pi[2]), n=cell.n, k=3, replicate=rep, true_pns=dgp.truth()["PNS"],
                full_lower=full_lower, full_upper=full_upper, none_lower=none_lower,
                none_upper=none_upper, oracle_lower=oracle.lower, oracle_upper=oracle.upper)
    eval_fold = np.random.default_rng(seq.spawn(1)[0]).integers(0, 2, size=N_EVAL)
    seeds = iter(np.random.SeedSequence(key + [2]).spawn(16))
    out = Collector(base)
    for rule in RULES:

        def build(rule=rule):
            enc = DistributionEncoder(k=3, rule=rule, seed=rep, max_fit=MAX_FIT)
            cf, fo = crossfit(data, enc, folds=2, seed=rep)
            g = cf.memberships(data, fo)
            g_eval = cf.memberships(eval_data, eval_fold)
            pop_lower, pop_upper = stratified_width(q_eval, g_eval, pi)
            sel = selected_term_bounds(data, g, fo, cf.training_memberships(data, fo),
                                       boot=BOOT, seed=next(seeds))
            return [dict(base, estimator=rule, error="", pop_lower=pop_lower,
                         pop_upper=pop_upper, sel_lower=sel.lower, sel_upper=sel.upper,
                         sel_ci_lower=sel.ci_lower, sel_ci_upper=sel.ci_upper,
                         info_c_v_given_t=covariate_information(q_eval, g_eval),
                         info_b_v_given_t=pattern_information(q_eval, g_eval, pi),
                         pattern_error=pattern_error(q_eval, g_eval, pi))]

        out.add(rule, build)
    return out.rows


# ---------------------------------------------------------------------------
# Experiment 7: the cells of Experiment 1 with tied terms, 1,000 replicates


def cells_tied() -> list[Cell]:
    """Cells of Experiment 1 without decoy structure in which the covariates leave the
    bounds unchanged: purity 0 with two and three profiles, and two profiles at purity
    0.6 and 0.85; sample sizes 300 and 1,500."""
    combos = [(0.0, 2), (0.0, 3), (0.6, 2), (0.85, 2)]
    return [Cell(1, p, False, n, k) for p, k in combos for n in (300, 1500)]


def run_tied(args) -> list[dict]:
    cell, rep, master = args
    rows = run_replicate((cell, rep, master, ("plain", "bottleneck-logistic")))
    for row in rows:
        row["experiment"] = 7
    return rows


# ---------------------------------------------------------------------------
# Experiment 8: clustering rules against the error of the fitted distributions


@dataclass(frozen=True)
class NoiseCell:
    population: int  # 1: three profiles at purity 0.85; 3: four profiles of Experiment 3

    @property
    def tag(self) -> str:
        return f"exp8-pop{self.population}"


def cells_noise() -> list[NoiseCell]:
    return [NoiseCell(1), NoiseCell(3)]


def run_noise(args) -> list[dict]:
    cell, rep, master = args
    key = [master, 8, cell.population, rep]
    seq = np.random.SeedSequence(key)
    rng = np.random.default_rng(seq)
    proto_seed = child_seed(master, 8, cell.population, 0, rep)
    if cell.population == 1:
        k = 3
        dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                              type_probs=purity_compositions(3, 0.85), seed=proto_seed)
    else:
        k = 4
        dgp = make_regime_dgp(k=4, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                              type_probs=EXP3_TYPES, choice_base=EXP3_CHOICE, seed=proto_seed)
    fit_data, _ = dgp.sample(max(FIT_SIZES), rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    q_eval = dgp.exact_relevance(eval_data.features)
    lo_all, hi_all = term_values(q_eval, PI)
    full_lower, full_upper = float(lo_all.max(axis=1).mean()), float(hi_all.min(axis=1).mean())
    none_lower, none_upper = stratified_width(q_eval, np.ones((N_EVAL, 1)), PI)
    w_eval = pair_widths(q_eval, PI)
    m_eval = margin(q_eval, PI)
    b_lo, b_hi = binding_pattern(q_eval, PI)
    idx = np.arange(N_EVAL)
    a_lo, a_hi = pns_terms()
    rows = []
    for size in FIT_SIZES:
        base = dict(experiment=8, population=cell.population, k=k, fit_size=size, replicate=rep,
                    true_pns=dgp.truth()["PNS"],
                    full_lower=full_lower, full_upper=full_upper, none_lower=none_lower,
                    none_upper=none_upper, best_width=best_term_pairs(w_eval, k)[1],
                    margin_below_02=float((m_eval < 0.02).mean()),
                    margin_below_05=float((m_eval < 0.05).mean()))
        out = Collector(base)
        part = fit_data.subset(np.arange(size))
        model = LogisticRelevance(1.0).fit(part)
        fitted = model.predict(eval_data)
        p_hat = fitted / np.repeat(PI, [2, 2, 4])[None, :]
        err_terms = np.maximum(np.abs(p_hat @ a_lo.T - lo_all).max(axis=1),
                               np.abs(p_hat @ a_hi.T - hi_all).max(axis=1))
        base.update(fit_rmse=float(np.sqrt(((fitted - q_eval) ** 2).sum(axis=1).mean())),
                    term_error=float(err_terms.mean()),
                    within_margin=float((m_eval <= 2.0 * err_terms).mean()))

        def clustered(name, rule, sharpness=60.0, part=part, model=model, base=base):
            def build():
                enc = DistributionEncoder(k=k, rule=rule, seed=rep, sharpness=sharpness,
                                          max_fit=MAX_FIT).fit(part, model=model)
                g = enc.memberships(eval_data)
                lower, upper = stratified_width(q_eval, g, PI)
                return [dict(base, estimator=name, error="", pop_lower=lower, pop_upper=upper,
                             pattern_error=pattern_error(q_eval, g, PI))]
            return build

        for rule in NOISE_RULES:
            out.add(rule, clustered(rule, rule))
        for sharp in SOFT_SHARPNESS:
            name = f"term-pairs-soft{int(sharp)}"
            out.add(name, clustered(name, "term-pairs-soft", sharp))

        def unit(base=base, fitted=fitted):
            e_lo, e_hi = fitted_terms(fitted, PI)
            avg = fitted_average_bounds(fitted, PI)
            return [dict(base, estimator="unit-terms", error="",
                         pop_lower=float(lo_all[idx, e_lo].mean()),
                         pop_upper=float(hi_all[idx, e_hi].mean()),
                         agree_lower=float((e_lo == b_lo).mean()),
                         agree_upper=float((e_hi == b_hi).mean())),
                    dict(base, estimator="fitted-average", error="", pop_lower=avg.lower,
                         pop_upper=avg.upper)]

        out.add("unit-terms", unit)
        rows.extend(out.rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 9: design-arm probabilities that depend on covariates


@dataclass(frozen=True)
class ArmCell:
    n: int

    @property
    def tag(self) -> str:
        return f"exp9-n{self.n}"


def cells_arms() -> list[ArmCell]:
    return [ArmCell(1500), ArmCell(3000)]


def unweighted_population(q_eval: np.ndarray, g_eval: np.ndarray, p_arm: np.ndarray
                          ) -> tuple[float, float]:
    """Population value of stratified bounds computed without weights when the design-arm
    probabilities depend on the covariates: the distribution of a stratum in a design arm
    is the mean over the covariate distribution of the arm within the stratum."""
    cond = q_eval / np.repeat(PI, [2, 2, 4])[None, :]
    arm_of_cell = np.repeat(np.arange(3), [2, 2, 4])
    a_lo, a_hi = pns_terms()
    share = (g_eval * p_arm.sum(axis=1, keepdims=True)).sum(axis=0)
    lower = upper = 0.0
    for t in range(g_eval.shape[1]):
        if share[t] <= 0:
            continue
        mix = np.zeros(8)
        for s in range(3):
            w = g_eval[:, t] * p_arm[:, s]
            cells = arm_of_cell == s
            mix[cells] = (w[:, None] * cond[:, cells]).sum(axis=0) / w.sum()
        weight = g_eval[:, t].mean()
        lower += weight * float((a_lo @ mix).max())
        upper += weight * float((a_hi @ mix).min())
    return lower, upper


def run_arms(args) -> list[dict]:
    cell, rep, master = args
    key = [master, 9, cell.n, rep]
    seq = np.random.SeedSequence(key)
    rng = np.random.default_rng(seq)
    proto_seed = child_seed(master, 9, 0, rep)
    base_dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                               type_probs=purity_compositions(3, 0.85), seed=proto_seed)
    dgp = with_covariate_arms(base_dgp, ARM_COLUMNS, ARM_STRENGTH, seed=proto_seed)
    data, _ = dgp.sample(cell.n, rng)
    eval_data, _ = dgp.sample(N_EVAL, rng)
    q_eval = dgp.exact_relevance(eval_data.features)
    p_arm_eval = dgp.arm_probabilities(eval_data.features)
    p_arm = dgp.arm_probabilities(data.features)
    weights = 1.0 / p_arm[np.arange(data.n), data.arm]
    lo_c, hi_c = tp_bounds_from_q(q_eval)
    base = dict(experiment=9, n=cell.n, k=3, replicate=rep, true_pns=base_dgp.truth()["PNS"],
                full_lower=float(lo_c.mean()), full_upper=float(hi_c.mean()),
                smallest_arm_probability=float(p_arm_eval.min()),
                arm_share_0=float((data.arm == 0).mean()),
                arm_share_1=float((data.arm == 1).mean()),
                arm_share_2=float((data.arm == 2).mean()))
    eval_fold = np.random.default_rng(seq.spawn(1)[0]).integers(0, 2, size=N_EVAL)
    out = Collector(base)
    for name, encoder in (("plain", OneStratum()),
                          ("bottleneck-logistic", DistributionEncoder(k=3, rule="bottleneck",
                                                                      seed=rep, max_fit=MAX_FIT))):

        def build(name=name, encoder=encoder):
            cf, fo = crossfit(data, encoder, folds=2, seed=rep)
            g = cf.memberships(data, fo)
            train_g = cf.training_memberships(data, fo)
            g_eval = cf.memberships(eval_data, eval_fold)
            pop = stratified_width(q_eval, g_eval, PI)
            raw = unweighted_population(q_eval, g_eval, p_arm_eval)
            new = []
            for tag, w, target in (("weighted", weights, pop), ("unweighted", None, raw)):
                est = stratum_term_bounds(data, g, fo, train_g, weights=w)
                new.append(dict(base, estimator=f"{name}, {tag}", error="",
                                pop_lower=target[0], pop_upper=target[1],
                                sel_lower=est.lower, sel_upper=est.upper,
                                sel_se_lower=est.se_lower, sel_se_upper=est.se_upper,
                                sel_ci_lower=est.ci_lower, sel_ci_upper=est.ci_upper))
            return new

        out.add(name, build)
    sim = simultaneous_interval(data, 0.95, seed=np.random.SeedSequence(key + [3]))
    for row in out.rows:
        row.update(sim_ci_lower=sim.ci_lower, sim_ci_upper=sim.ci_upper)
    return out.rows


# ---------------------------------------------------------------------------
# Run

PLANS = {
    "4": (run_index, lambda: cells_index(4), 200),
    "5": (run_index, lambda: cells_index(5), 200),
    "6": (run_rule, cells_rule, 200),
    "7": (run_tied, cells_tied, TIED_REPLICATES),
    "8": (run_noise, cells_noise, 200),
    "9": (run_arms, cells_arms, 200),
}


def tag_of(cell) -> str:
    if isinstance(cell, Cell):
        return (f"exp7-p{int(cell.purity * 100):02d}-d{int(cell.decoy)}-n{cell.n}-k{cell.k}")
    return cell.tag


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
        for _, make_cells, _ in PLANS.values():
            for cell in make_cells():
                print(tag_of(cell))
        return
    only = [s for s in args.only.split(",") if s]
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    wanted = list(PLANS) if args.experiment == "all" else [args.experiment]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for label in wanted:
            runner, make_cells, reps = PLANS[label]
            reps = args.limit or reps
            cells = [c for c in make_cells() if not only or any(s in tag_of(c) for s in only)]
            if args.cell:
                cells = [c for c in cells if tag_of(c) == args.cell]
            if not cells:
                continue
            frames = []
            for i, cell in enumerate(cells):
                part = out / "parts" / f"{tag_of(cell)}.csv"
                if part.exists():
                    df = pd.read_csv(part, dtype={"error": str})
                    if df["replicate"].nunique() == reps:
                        frames.append(df)
                        continue
                tasks = [(cell, r, args.seed) for r in range(reps)]
                rows = [row for res in ex.map(runner, tasks, chunksize=2) for row in res]
                pd.DataFrame(rows).to_csv(part, index=False)
                frames.append(pd.read_csv(part, dtype={"error": str}))
                print(f"exp{label}: cell {i + 1}/{len(cells)} ({tag_of(cell)}), "
                      f"{time.time() - t0:.0f}s", flush=True)
            if not args.cell:
                pd.concat(frames, ignore_index=True).to_csv(
                    out / "tables" / f"exp{label}-replicates.csv", index=False)


if __name__ == "__main__":
    main()
