"""Checks of the critical appraisal for the application (PROTOCOL.md, section 9, A7 to A9).

Usage:

    python review.py <analysis file written by extract.R> --workers 14

The data, the folds, the inner splits and the seeds are those of ``application.py``, so
the rows of person-classes repeat the rows of ``results/bounds.csv``.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from application import (  # noqa: E402
    ANALYSES,
    COVARIATES,
    DIRECTIONS,
    HERE,
    ITEMS,
    LEVEL,
    design,
    key_of,
    load,
)
from simulation_added import fold_maps, tune_fold  # noqa: E402

from ibstrata.selection import fold_scores, intersect, score_bounds, simultaneous_interval  # noqa: E402
from ibstrata.stratify import Design, _fold_labels  # noqa: E402

RECALIBRATED = 1.0 - (1.0 - LEVEL) / 4


def whole(data: Design, key: list[int], arms: str = "all") -> dict:
    s = np.random.SeedSequence(key + [3]).spawn(3)
    out = {}
    for tag, level, seed in (("95", LEVEL, s[0]), ("975", 0.975, s[1]),
                             ("9875", RECALIBRATED, s[2])):
        iv = simultaneous_interval(data, level, seed=seed, arms=arms)
        out[tag] = iv
    return out


def maps_of(data: Design, fold_of: np.ndarray, seeds, kseed: int) -> list:
    out = []
    for f in (0, 1):
        part = data.subset(np.flatnonzero(fold_of != f))
        out.append(fold_maps(part, tune_fold(part, seeds[f], kseed, False), kseed, False))
    return out


def interval(data: Design, fold_of: np.ndarray, scores, sim9875, sim975=None) -> dict:
    h_lo, h_hi, m_lo, m_hi = scores
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    comb = intersect((wide.ci_lower, wide.ci_upper), (sim9875.ci_lower, sim9875.ci_upper))
    row = dict(lower=est.lower, upper=est.upper, fold_ci_lower=est.ci_lower,
               fold_ci_upper=est.ci_upper, comb9875_ci_lower=comb[0],
               comb9875_ci_upper=comb[1])
    if sim975 is not None:
        old = intersect((wide.ci_lower, wide.ci_upper), (sim975.ci_lower, sim975.ci_upper))
        row.update(comb_ci_lower=old[0], comb_ci_upper=old[1])
    return row


def imputed_scores(frame: pd.DataFrame, raw: np.ndarray, analysis: str, item: int,
                   direction: str, fold_of: np.ndarray, seeds, kseed: int):
    """Scores of person-classes with the covariates of every fold imputed by the medians
    of the respondents outside the fold (A9)."""
    h = [None] * 4
    for f in (0, 1):
        data_all, rows = design(frame, raw, analysis, item, direction)
        train = np.flatnonzero(fold_of != f)
        feats = raw[rows].copy()
        med = np.nanmedian(feats[train], axis=0)
        bad = np.isnan(feats)
        feats[bad] = np.take(med, np.nonzero(bad)[1])
        data_f = Design(data_all.arm, data_all.x, data_all.y, feats, m=2, n_y=2, pi=data_all.pi)
        part = data_f.subset(train)
        fmap = fold_maps(part, tune_fold(part, seeds[f], kseed, False), kseed, False)
        maps = [None, None]
        maps[f] = fmap["person-classes"]
        maps[1 - f] = fmap["person-classes"]
        s = fold_scores(data_f, fold_of, maps)
        test = fold_of == f
        for j in range(4):
            if h[j] is None:
                h[j] = np.zeros_like(s[j])
            h[j][test] = s[j][test]
    return tuple(h)


def run(args) -> list[dict]:
    path, analysis, item, direction, split = args
    frame, features = load(path)
    data, rows = design(frame, features, analysis, item, direction)
    key = key_of(analysis, item, direction)
    sims = whole(data, key)
    seeds = np.random.SeedSequence(key + [split]).spawn(8)
    fold_of = _fold_labels(data, 2, np.random.default_rng(split))
    maps = maps_of(data, fold_of, seeds[:2], split)
    base = dict(analysis=analysis, item=item, direction=direction, split=split, n=data.n)
    pc = [m["person-classes"] for m in maps]
    out = [dict(base, estimator="person-classes",
                **interval(data, fold_of, fold_scores(data, fold_of, pc), sims["9875"],
                           sims["975"]))]
    if split != 0:
        return out
    forced = whole(data, key, "forced")
    out.append(dict(base, estimator="no-covariates-forced", lower=forced["95"].lower,
                    upper=forced["95"].upper, whole_ci_lower=forced["95"].ci_lower,
                    whole_ci_upper=forced["95"].ci_upper))
    out.append(dict(base, estimator="no-covariates", lower=sims["95"].lower,
                    upper=sims["95"].upper, whole_ci_lower=sims["95"].ci_lower,
                    whole_ci_upper=sims["95"].ci_upper,
                    whole9875_ci_lower=sims["9875"].ci_lower,
                    whole9875_ci_upper=sims["9875"].ci_upper))
    out.append(dict(base, estimator="person-classes-forced",
                    **interval(data, fold_of, fold_scores(data, fold_of, pc, arms="forced"),
                               forced["9875"])))
    raw = frame[list(COVARIATES)].astype(float).to_numpy()
    out.append(dict(base, estimator="person-classes-fold-imputation",
                    **interval(data, fold_of, imputed_scores(frame, raw, analysis, item,
                                                             direction, fold_of, seeds[:2],
                                                             split), sims["9875"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="analysis file written by extract.R")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", type=int, default=200, help="further fold seeds, 1 to this number")
    ap.add_argument("--out", default=str(HERE.parents[0] / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(args.data, a, i, d, s) for s in range(args.splits + 1) for a in ANALYSES
             for i in ITEMS for d in DIRECTIONS]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [row for res in ex.map(run, tasks, chunksize=4) for row in res]
    table = pd.DataFrame(rows)
    table[table["split"] == 0].dropna(axis=1, how="all").to_csv(out / "review-bounds.csv",
                                                                index=False)
    keys = ["analysis", "item", "direction"]
    limits = ["fold_ci_lower", "fold_ci_upper", "comb_ci_lower", "comb_ci_upper",
              "comb9875_ci_lower", "comb9875_ci_upper"]
    every = table[table["estimator"] == "person-classes"]
    g = every.groupby(keys, sort=False)[limits]
    summary = pd.concat([g.size().rename("splits"), g.median().add_suffix("_median"),
                         g.quantile(0.05).add_suffix("_p05"),
                         g.quantile(0.95).add_suffix("_p95")], axis=1).reset_index()
    summary.to_csv(out / "review-splits.csv", index=False)


if __name__ == "__main__":
    main()
