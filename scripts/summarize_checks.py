"""Tables of the additional checks (PROTOCOL.md, section 7) from
``results/tables/checks-replicates.csv``: ``q18-constants.csv`` and ``q19-single-split.csv``.

Usage: python summarize_checks.py [results folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
CELL = ["experiment", "purity", "decoy", "n", "k"]
TOL = 1e-3


def covers(lo, hi, value):
    out = ((lo <= value) & (value <= hi)).astype(float)
    return out.where(lo.notna() & hi.notna())


def interval_measures(frame: pd.DataFrame, lo: str, hi: str, tag: str) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out[f"{tag}_ci_width"] = (frame[hi] - frame[lo]).clip(lower=0.0)
    out[f"{tag}_covers_truth"] = covers(frame[lo], frame[hi], frame["true_pns"])
    out[f"{tag}_covers_lower_end"] = covers(frame[lo], frame[hi], frame["full_lower"])
    out[f"{tag}_covers_upper_end"] = covers(frame[lo], frame[hi], frame["full_upper"])
    return out


def main() -> None:
    rows = pd.read_csv(ROOT / "tables" / "checks-replicates.csv", dtype={"error": str})
    rows["error"] = rows["error"].fillna("")
    failed = rows[rows["error"] != ""]
    print(f"{len(rows)} rows, {len(failed)} with an error")
    ok = rows[rows["error"] == ""].copy()
    ok["pop_width"] = ok["pop_upper"] - ok["pop_lower"]
    ok["valid_pns"] = covers(ok["pop_lower"], ok["pop_upper"], ok["true_pns"])
    for tag, lo, hi in (("sel", "sel_ci_lower", "sel_ci_upper"),
                        ("comb", "comb_ci_lower", "comb_ci_upper")):
        ok = pd.concat([ok, interval_measures(ok, lo, hi, tag)], axis=1)

    # Q18: constants of the proposed estimator
    keep = ["pop_width", "valid_pns", "sel_ci_width", "sel_covers_truth", "sel_covers_lower_end",
            "sel_covers_upper_end", "comb_ci_width", "comb_covers_truth", "comb_covers_lower_end",
            "comb_covers_upper_end", "k_chosen", "penalty_chosen", "fit_rmse", "agree_lower",
            "agree_upper", "fit_seconds"]
    g = ok.groupby(CELL + ["variant"], sort=False, dropna=False)
    q18 = g[keep].mean()
    q18.insert(0, "replicates", g.size())
    q18["comb_ci_width_se"] = g["comb_ci_width"].std(ddof=1) / np.sqrt(g.size())
    # paired difference of the length of the combined interval against the study's constants
    study = ok[ok["variant"] == "study"].set_index(CELL + ["replicate"])["comb_ci_width"]
    diff = ok.set_index(CELL + ["replicate"])["comb_ci_width"] - study.reindex(
        ok.set_index(CELL + ["replicate"]).index)
    ok["comb_diff"] = diff.to_numpy()
    gd = ok.groupby(CELL + ["variant"], sort=False, dropna=False)["comb_diff"]
    q18["comb_diff_vs_study"] = gd.mean()
    q18["comb_diff_vs_study_se"] = gd.std(ddof=1) / np.sqrt(gd.size())
    q18 = q18.reset_index()
    order = ["study", "pseudo-0.25", "pseudo-4", "long-fit", "wide-grids", "random-start",
             "inner-thirds"]
    q18["variant"] = pd.Categorical(q18["variant"], order)
    q18 = q18.sort_values(CELL + ["variant"]).reset_index(drop=True)
    q18.to_csv(ROOT / "tables" / "q18-constants.csv", index=False)

    # Q19: single split against the intersection of two folds
    s = ok[ok["variant"] == "study"].copy()
    for tag, lo, hi in (("single", "single_ci_lower", "single_ci_upper"),
                        ("singlecomb", "singlecomb_ci_lower", "singlecomb_ci_upper")):
        s = pd.concat([s, interval_measures(s, lo, hi, tag)], axis=1)
    cols = []
    for tag in ("single", "singlecomb", "sel", "comb"):
        cols += [f"{tag}_ci_width", f"{tag}_covers_truth", f"{tag}_covers_lower_end",
                 f"{tag}_covers_upper_end"]
    gs = s.groupby(CELL, sort=False, dropna=False)
    q19 = gs[cols].mean()
    q19.insert(0, "replicates", gs.size())
    for tag in ("single", "singlecomb", "sel", "comb"):
        q19[f"{tag}_ci_width_se"] = gs[f"{tag}_ci_width"].std(ddof=1) / np.sqrt(gs.size())
    q19 = q19.reset_index()
    q19.to_csv(ROOT / "tables" / "q19-single-split.csv", index=False)
    print("q18-constants.csv:", q18.shape, "| q19-single-split.csv:", q19.shape)


if __name__ == "__main__":
    main()
