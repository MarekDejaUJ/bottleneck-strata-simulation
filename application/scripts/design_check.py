"""Check A10 of PROTOCOL.md (section 10): the two strata by the earlier answer with the
Tian-Pearl terms and with the terms of the forced-treatment arms, and the combined interval
of A7 (fold intervals at 0.9875 each, whole-sample interval at 0.9875 per side).

Usage:
    python design_check.py data/analysis.csv --workers 8 --splits 200
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from answer_strata import AnswerStrata
from application import ANALYSES, COVARIATES, DIRECTIONS, ITEMS, design, key_of, load
from review import interval, whole

from ibstrata.selection import fold_scores
from ibstrata.stratify import _fold_labels

HERE = Path(__file__).resolve().parent


def run_split(args) -> list[dict]:
    path, analysis, item, direction, split = args
    frame, features = load(path)
    data, _ = design(frame, features, analysis, item, direction)
    key = key_of(analysis, item, direction)
    fold_of = _fold_labels(data, 2, np.random.default_rng(split))
    strata = AnswerStrata(COVARIATES.index(f"legal_pre_{item}"))
    maps = [("strata", strata), ("strata", strata)]
    base = dict(analysis=analysis, item=item, direction=direction, split=split, n=data.n)
    out = []
    for name, arms in (("answer-strata", "all"), ("answer-strata-forced", "forced")):
        sims = whole(data, key, arms)
        row = interval(data, fold_of, fold_scores(data, fold_of, maps, arms=arms), sims["9875"])
        out.append(dict(base, estimator=name, whole_ci_lower=sims["95"].ci_lower,
                        whole_ci_upper=sims["95"].ci_upper,
                        whole9875_ci_lower=sims["9875"].ci_lower,
                        whole9875_ci_upper=sims["9875"].ci_upper, **row))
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
        rows = [row for res in ex.map(run_split, tasks, chunksize=8) for row in res]
    table = pd.DataFrame(rows)
    table[table["split"] == 0].to_csv(out / "design-answer-strata.csv", index=False)
    keys = ["analysis", "item", "direction", "estimator"]
    limits = ["lower", "upper", "fold_ci_lower", "fold_ci_upper", "comb9875_ci_lower",
              "comb9875_ci_upper"]
    g = table.groupby(keys, sort=False)[limits]
    summary = pd.concat([g.size().rename("splits"), g.median().add_suffix("_median"),
                         g.quantile(0.05).add_suffix("_p05"),
                         g.quantile(0.95).add_suffix("_p95")], axis=1).reset_index()
    summary.to_csv(out / "design-answer-strata-splits.csv", index=False)


if __name__ == "__main__":
    main()
