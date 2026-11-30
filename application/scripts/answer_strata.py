"""Additional check A6 of PROTOCOL.md: two strata by the answer to the same question before
the treatment stage, without a fitted model, with the terms of a stratum selected out of
fold and the intervals of section 4 of the protocol.

Usage:
    python answer_strata.py data/analysis.csv --workers 8 --splits 200
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from application import (
    ANALYSES,
    COVARIATES,
    DIRECTIONS,
    ITEMS,
    LEVEL,
    design,
    key_of,
    load,
    whole_sample,
)

from ibstrata.selection import fold_scores, intersect, score_bounds
from ibstrata.stratify import _fold_labels

HERE = Path(__file__).resolve().parent


class AnswerStrata:
    """Two strata by one binary covariate: the earlier answer to the question."""

    def __init__(self, column: int):
        self.column = column
        self.k = 2

    def memberships(self, data) -> np.ndarray:
        answer = (np.asarray(data.features)[:, self.column] >= 0.5).astype(int)
        return np.eye(2)[answer]


def run_split(args) -> dict:
    path, analysis, item, direction, split = args
    frame, features = load(path)
    data, _ = design(frame, features, analysis, item, direction)
    sim95, sim975 = whole_sample(data, key_of(analysis, item, direction))
    fold_of = _fold_labels(data, 2, np.random.default_rng(split))
    strata = AnswerStrata(COVARIATES.index(f"legal_pre_{item}"))
    maps = [("strata", strata), ("strata", strata)]
    h_lo, h_hi, m_lo, m_hi = fold_scores(data, fold_of, maps)
    est = score_bounds(data, h_lo, h_hi, fold_of, LEVEL, None, m_lo, m_hi)
    wide = score_bounds(data, h_lo, h_hi, fold_of, 0.975, None, m_lo, m_hi)
    comb = intersect((wide.ci_lower, wide.ci_upper), (sim975.ci_lower, sim975.ci_upper))
    shares = strata.memberships(data).mean(axis=0)
    return dict(analysis=analysis, item=item, direction=direction, split=split, n=data.n,
                estimator="answer-strata", lower=est.lower, upper=est.upper,
                se_lower=est.se_lower, se_upper=est.se_upper,
                whole_ci_lower=sim95.ci_lower, whole_ci_upper=sim95.ci_upper,
                fold_ci_lower=est.ci_lower, fold_ci_upper=est.ci_upper,
                pooled_ci_lower=est.pooled_ci_lower, pooled_ci_upper=est.pooled_ci_upper,
                comb_ci_lower=comb[0], comb_ci_upper=comb[1],
                share_no=float(shares[0]), share_yes=float(shares[1]))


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
        rows = list(ex.map(run_split, tasks, chunksize=8))
    table = pd.DataFrame(rows)
    table[table["split"] == 0].to_csv(out / "answer-strata.csv", index=False)
    keys = ["analysis", "item", "direction", "estimator"]
    limits = ["lower", "upper", "fold_ci_lower", "fold_ci_upper", "pooled_ci_lower",
              "pooled_ci_upper", "comb_ci_lower", "comb_ci_upper"]
    g = table.groupby(keys, sort=False)[limits]
    summary = pd.concat([g.size().rename("splits"),
                         g.median().add_suffix("_median"),
                         g.quantile(0.05).add_suffix("_p05"),
                         g.quantile(0.95).add_suffix("_p95")], axis=1).reset_index()
    summary.to_csv(out / "answer-strata-splits.csv", index=False)


if __name__ == "__main__":
    main()
