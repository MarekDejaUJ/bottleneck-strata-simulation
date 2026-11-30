"""Bounds on the probability of persuasion by an account of abortion care, from the survey
experiment of Schenk, Testa and Essel (data: https://doi.org/10.7910/DVN/3BSS5C).

Implements PROTOCOL.md of the application. Usage:

    python application.py <analysis file written by extract.R> --workers 8

The estimators are those of the simulation study; the functions that make the choices
inside the fitting sample are imported from ``simulation_added.py``.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
for _folder in (HERE.parents[1] / "method-validation" / "scripts", HERE.parents[1] / "scripts"):
    if (_folder / "simulation_added.py").exists():
        sys.path.insert(0, str(_folder))
        break

from simulation import crossfit_from  # noqa: E402
from simulation_added import describe, fold_maps, tune_fold  # noqa: E402
from simulation_more import OneStratum  # noqa: E402

from ibstrata.selection import (  # noqa: E402
    fold_scores,
    intersect,
    label_bounds,
    score_bounds,
    simultaneous_interval,
)
from ibstrata.stratify import (  # noqa: E402
    Design,
    LogisticRelevance,
    _fold_labels,
    selected_term_bounds,
    stratified_from_memberships,
)

MASTER = 20261129
PI = np.array([2.0, 2.0, 3.0]) / 7.0
BOOT = 200
ANALYSES = ("personal", "general")
ITEMS = (1, 2, 3, 4, 5, 6)
DIRECTIONS = ("persuasion", "backlash")
COVARIATES = ("age", "woman", "man", "white", "black", "hispanic", "asian", "education",
              "income", "income_refused", "ideology", "party", "legal_pre_1", "legal_pre_2",
              "legal_pre_3", "legal_pre_4", "legal_pre_5", "legal_pre_6", "knowledge",
              "importance", "influence_personal", "influence_friends_family",
              "influence_news", "influence_social", "influence_religion",
              "influence_politicians")
ESTIMATORS = ("one-stratum", "clusters-tuned", "person-logistic-tuned", "person-classes")
LEVEL = 0.95


# ---------------------------------------------------------------------------
# Data


def load(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Analysis file and the covariates with missing values replaced by the medians of
    all respondents."""
    frame = pd.read_csv(path)
    features = frame[list(COVARIATES)].astype(float)
    features = features.fillna(features.median())
    return frame, features.to_numpy()


def design(frame: pd.DataFrame, features: np.ndarray, analysis: str, item: int,
           direction: str) -> tuple[Design, np.ndarray]:
    """Design of one analysis: forced control (arm 0), forced account (arm 1) and the
    choice arm with the account offered (arm 2). Returns the design and the rows kept."""
    forced = frame["forced"].to_numpy() == 1
    control = forced & (frame["forced_condition"] == "control").to_numpy()
    account = forced & (frame["forced_condition"] == analysis).to_numpy()
    choice = ~forced & (frame["offer"] == analysis).to_numpy()
    arm = np.select([control, account, choice], [0, 1, 2], default=-1)
    accepted = frame["accepted"].to_numpy(dtype=float)
    outcome = frame[f"legal_post_{item}"].to_numpy(dtype=float)
    keep = (arm >= 0) & ~np.isnan(outcome) & ((arm != 2) | ~np.isnan(accepted))
    rows = np.flatnonzero(keep)
    x = np.where(arm[rows] == 2, np.nan_to_num(accepted[rows]), arm[rows]).astype(int)
    y = outcome[rows].astype(int)
    if direction == "backlash":
        y = 1 - y
    return Design(arm[rows], x, y, features[rows], m=2, n_y=2, pi=PI), rows


def key_of(analysis: str, item: int, direction: str) -> list[int]:
    return [MASTER, ANALYSES.index(analysis), item, DIRECTIONS.index(direction)]


# ---------------------------------------------------------------------------
# Estimates


def fit_folds(data: Design, fold_of: np.ndarray, seeds, kseed: int, full: bool) -> list[dict]:
    """Selection maps of the two folds with the choices inside the fitting samples."""
    out = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        tuned = tune_fold(part, seeds[f], kseed, full)
        maps = fold_maps(part, tuned, kseed, full)
        if not full:
            logistic = LogisticRelevance(tuned["p_log"]).fit(part)
            maps["person-logistic-tuned"] = ("person", logistic)
        out.append(maps)
    return out


def interval_row(data: Design, fold_of: np.ndarray, maps: list, sim975) -> dict:
    """Estimates and intervals of one estimator."""
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps)
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    comb = intersect((wide.ci_lower, wide.ci_upper), (sim975.ci_lower, sim975.ci_upper))
    row = dict(lower=est.lower, upper=est.upper, se_lower=est.se_lower, se_upper=est.se_upper,
               fold_ci_lower=est.ci_lower, fold_ci_upper=est.ci_upper,
               pooled_ci_lower=est.pooled_ci_lower, pooled_ci_upper=est.pooled_ci_upper,
               comb_ci_lower=comb[0], comb_ci_upper=comb[1])
    for f, fold_map in enumerate(maps):
        family, k, penalty = describe(fold_map)
        row.update({f"family_fold{f}": family, f"k_fold{f}": k, f"penalty_fold{f}": penalty})
    return row


def whole_sample(data: Design, key: list[int]):
    seeds = np.random.SeedSequence(key + [3]).spawn(2)
    return (simultaneous_interval(data, LEVEL, seed=seeds[0]),
            simultaneous_interval(data, 0.975, seed=seeds[1]))


def run_split(args) -> list[dict]:
    """Rows of the estimators for one analysis, item, direction and fold seed. The fold
    seed 0 also gives the subgroups and the bounds on PN and PS."""
    path, analysis, item, direction, split = args
    frame, features = load(path)
    data, rows = design(frame, features, analysis, item, direction)
    key = key_of(analysis, item, direction)
    sim95, sim975 = whole_sample(data, key)
    seeds = np.random.SeedSequence(key + [split]).spawn(8)
    fold_of = _fold_labels(data, 2, np.random.default_rng(split))
    full = split == 0
    maps = fit_folds(data, fold_of, seeds[:2], split, full)
    base = dict(analysis=analysis, item=item, direction=direction, split=split, n=data.n)
    out = []
    if full:
        out.append(dict(base, table="bounds", estimator="no-covariates", lower=sim95.lower,
                        upper=sim95.upper, whole_ci_lower=sim95.ci_lower,
                        whole_ci_upper=sim95.ci_upper))
    for name in ESTIMATORS:
        out.append(dict(base, table="bounds" if full else "splits", estimator=name,
                        **interval_row(data, fold_of, [m[name] for m in maps], sim975)))
    if not full:
        return out
    if direction == "persuasion":
        out += subgroup_rows(base, data, rows, features, fold_of, maps)
        out += ratio_rows(base, data, fold_of, maps, seeds[2:6])
    return out


def subgroup_rows(base: dict, data: Design, rows: np.ndarray, features: np.ndarray,
                  fold_of: np.ndarray, maps: list) -> list[dict]:
    """Bounds per subgroup with the joint level, and the covariate means of the members."""
    out = []
    for rule, source in (("classes", "labels-classes-person"), ("clusters", "labels-clusters")):
        encoders = [m["labels-classes" if rule == "classes" else source][1] for m in maps]
        cf = crossfit_from(data, encoders)
        labels = cf.memberships(data, fold_of).argmax(axis=1)
        h_lo, h_hi, _, _ = fold_scores(data, fold_of, [m[source] for m in maps])
        for b in label_bounds(data, labels, fold_of, h_lo, h_hi, LEVEL, joint=True):
            member = labels == b.label
            row = dict(base, table="subgroups", rule=rule, label=b.label, share=b.share,
                       members=int(member.sum()), lower=b.lower, upper=b.upper,
                       se_lower=b.se_lower, se_upper=b.se_upper, ci_lower=b.ci_lower,
                       ci_upper=b.ci_upper)
            profile = dict(base, table="profiles", rule=rule, label=b.label,
                           members=int(member.sum()))
            profile.update({name: float(features[rows][member, j].mean())
                            for j, name in enumerate(COVARIATES)})
            out += [row, profile]
    return out


def ratio_rows(base: dict, data: Design, fold_of: np.ndarray, maps: list, seeds) -> list[dict]:
    """Bounds on PN and PS without covariates and with the classes as strata."""
    plain = np.ones((data.n, 1))
    plug = stratified_from_memberships(data, plain, alpha=0.0, min_weight=0.0)[0]
    cf = crossfit_from(data, [OneStratum() if m["classes-strata"] is None
                              else m["classes-strata"][1] for m in maps])
    strata = (cf.memberships(data, fold_of), cf.training_memberships(data, fold_of))
    out = []
    for j, quantity in enumerate(("pn", "ps")):
        whole = getattr(plug, quantity)
        for name, (g, train_g), seed in (("no-covariates", (plain, None), seeds[2 * j]),
                                         ("classes-strata", strata, seeds[2 * j + 1])):
            s = selected_term_bounds(data, g, fold_of, train_g, boot=BOOT, seed=seed,
                                     quantity=quantity)
            out.append(dict(base, table="ratios", quantity=quantity, estimator=name,
                            lower=s.lower, upper=s.upper, fold_ci_lower=s.ci_lower,
                            fold_ci_upper=s.ci_upper, plug_lower=whole.lower,
                            plug_upper=whole.upper))
    return out


# ---------------------------------------------------------------------------
# Checks of the design assumptions


def balance(frame: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    """Standardized differences of the covariates between the arms of each analysis."""
    out = []
    for analysis in ANALYSES:
        data, _ = design(frame.assign(legal_post_0=0), features, analysis, 0, "persuasion")
        for j, name in enumerate(COVARIATES):
            col = data.features[:, j]
            mean = [col[data.arm == s].mean() for s in range(3)]
            var = [col[data.arm == s].var(ddof=1) for s in range(3)]

            def smd(a, b, mean=mean, var=var):
                scale = np.sqrt((var[a] + var[b]) / 2)
                return float((mean[b] - mean[a]) / scale) if scale > 0 else 0.0

            out.append(dict(analysis=analysis, covariate=name, mean_control=mean[0],
                            mean_forced=mean[1], mean_choice=mean[2], forced_vs_control=smd(0, 1),
                            choice_vs_control=smd(0, 2), choice_vs_forced=smd(1, 2)))
    return pd.DataFrame(out)


def compatibility(frame: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    """Differences between a margin of a forced arm and the joint probability of the
    choice arm that the margin bounds from above, with one-sided upper limits."""
    out = []
    for analysis in ANALYSES:
        for item in ITEMS:
            data, _ = design(frame, features, analysis, item, "persuasion")
            choice = data.arm == 2
            for x in (1, 0):
                forced = data.arm == x
                for y in (1, 0):
                    p_f = float((data.y[forced] == y).mean())
                    p_c = float(((data.x[choice] == x) & (data.y[choice] == y)).mean())
                    se = float(np.sqrt(p_f * (1 - p_f) / forced.sum()
                                       + p_c * (1 - p_c) / choice.sum()))
                    out.append(dict(analysis=analysis, item=item, treatment=x, answer=y,
                                    forced_margin=p_f, choice_joint=p_c, difference=p_f - p_c,
                                    se=se, upper_limit=p_f - p_c + 1.6448536269514722 * se))
    return pd.DataFrame(out)


def analysis_sets(frame: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    out = []
    for analysis in ANALYSES:
        for item in ITEMS:
            data, _ = design(frame, features, analysis, item, "persuasion")
            choice = data.arm == 2
            out.append(dict(analysis=analysis, item=item, n=data.n,
                            forced_control=int((data.arm == 0).sum()),
                            forced_account=int((data.arm == 1).sum()),
                            choice=int(choice.sum()), accepted=int(data.x[choice].sum()),
                            yes_share=float(data.y.mean())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Entry point


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="analysis file written by extract.R")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", type=int, default=200, help="further fold seeds, 1 to this number")
    ap.add_argument("--out", default=str(HERE.parents[0] / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame, features = load(args.data)
    analysis_sets(frame, features).to_csv(out / "analysis-sets.csv", index=False)
    balance(frame, features).to_csv(out / "balance.csv", index=False)
    compatibility(frame, features).to_csv(out / "compatibility.csv", index=False)
    tasks = [(args.data, a, i, d, s) for s in range(args.splits + 1) for a in ANALYSES
             for i in ITEMS for d in DIRECTIONS]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [row for res in ex.map(run_split, tasks, chunksize=4) for row in res]
    table = pd.DataFrame(rows)
    keys = ["analysis", "item", "direction"]
    names = {"bounds": "bounds.csv", "subgroups": "subgroups.csv",
             "profiles": "subgroup-profiles.csv", "ratios": "pn-ps.csv"}
    for tag, name in names.items():
        part = table[table["table"] == tag].drop(columns="table").dropna(axis=1, how="all")
        part.to_csv(out / name, index=False)
    limits = ["lower", "upper", "fold_ci_lower", "fold_ci_upper", "pooled_ci_lower",
              "pooled_ci_upper", "comb_ci_lower", "comb_ci_upper"]
    every = table[table["table"].isin(["bounds", "splits"]) & table["estimator"].isin(ESTIMATORS)]
    g = every.groupby(keys + ["estimator"], sort=False)[limits]
    summary = pd.concat([g.size().rename("splits"),
                         g.median().add_suffix("_median"),
                         g.quantile(0.05).add_suffix("_p05"),
                         g.quantile(0.95).add_suffix("_p95")], axis=1).reset_index()
    summary.to_csv(out / "splits.csv", index=False)


if __name__ == "__main__":
    main()
