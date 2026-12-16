"""Tables of the checks of the critical appraisal (PROTOCOL.md, section 8, Q20 to Q26).

Usage:

    python summarize_review.py            # reads results/parts, writes results/tables
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL = ["experiment", "purity", "decoy", "n", "k"]
PARTS = [ROOT / "results" / "parts"]


def covers(lo, hi, value):
    return ((lo <= value + 1e-12) & (value <= hi + 1e-12)).astype(float).where(lo.notna() & hi.notna())


def mc_se(p: pd.Series, r: pd.Series) -> pd.Series:
    return np.sqrt(p * (1 - p) / r)


def narrowing(df: pd.DataFrame) -> pd.Series:
    """The 33 cells of Experiments 1 to 5 in which the covariates narrow the bounds."""
    e1 = (df["experiment"] == 1) & (df["k"] == 3) & (df["purity"] > 0)
    return e1 | df["experiment"].between(2, 5)


def interval_measures(df: pd.DataFrame, tag: str, lo: str, hi: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["interval"] = tag
    out["length"] = (df[hi] - df[lo]).clip(lower=0.0)
    out["empty"] = (df[lo] > df[hi]).astype(float)
    out["covers_truth"] = covers(df[lo], df[hi], df["true_pns"])
    out["covers_lower_end"] = covers(df[lo], df[hi], df["full_lower"])
    out["covers_upper_end"] = covers(df[lo], df[hi], df["full_upper"])
    out["covers_both_ends"] = out["covers_lower_end"] * out["covers_upper_end"]
    return out


def summarize_intervals(df: pd.DataFrame, specs, keys) -> pd.DataFrame:
    frames = []
    for tag, lo, hi in specs:
        if lo not in df or hi not in df:
            continue
        m = interval_measures(df, tag, lo, hi)
        frames.append(pd.concat([df[keys], m], axis=1))
    long = pd.concat(frames, ignore_index=True)
    g = long.groupby(keys + ["interval"], dropna=False, sort=False)
    res = g.agg(replicates=("length", "size"), mean_length=("length", "mean"),
                empty=("empty", "mean"), covers_truth=("covers_truth", "mean"),
                covers_lower_end=("covers_lower_end", "mean"),
                covers_upper_end=("covers_upper_end", "mean"),
                covers_both_ends=("covers_both_ends", "mean")).reset_index()
    for c in ("covers_truth", "covers_lower_end", "covers_upper_end", "covers_both_ends"):
        res[c + "_se"] = mc_se(res[c], res["replicates"])
    return res


def read(pattern: str, stored: bool = False) -> pd.DataFrame:
    files = sorted((ROOT / "results" / "parts" if stored else PARTS[0]).glob(pattern))
    return pd.concat([pd.read_csv(f, dtype={"error": str}) for f in files], ignore_index=True)


def paired(df: pd.DataFrame, first: tuple, second: tuple, keys) -> pd.DataFrame:
    d = (df[first[1]] - df[first[0]]).clip(lower=0) - (df[second[1]] - df[second[0]]).clip(lower=0)
    g = pd.concat([df[keys], d.rename("difference")], axis=1).groupby(keys, dropna=False, sort=False)
    res = g["difference"].agg(["size", "mean", "std"]).reset_index()
    res["se"] = res["std"] / np.sqrt(res["size"])
    return res.drop(columns="std").rename(columns={"size": "replicates", "mean": "difference"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--parts", default=str(ROOT / "results" / "parts"))
    args = ap.parse_args()
    out = Path(args.out)
    PARTS[0] = Path(args.parts)
    out.mkdir(parents=True, exist_ok=True)

    review = read("review-*.csv")
    added = read("added-*.csv", stored=True)
    review.to_csv(out / "review-replicates.csv", index=False)

    # Q20: recalibrated combined interval of the proposed estimator, Experiments 1 to 5 and 7
    pc = review[(review["estimator"] == "person-classes") & review["experiment"].between(1, 5)]
    ws = review[review["estimator"] == "whole-sample"]
    stored7 = added[(added["experiment"] == 7) & (added["estimator"] == "person-classes")]
    e7 = stored7.merge(ws[["purity", "k", "n", "replicate", "sim9875_ci_lower",
                           "sim9875_ci_upper", "sim975_ci_lower", "sim975_ci_upper"]],
                       on=["purity", "k", "n", "replicate"], suffixes=("", "_review"))
    assert np.allclose(e7["sim975_ci_lower"], e7["sim975_ci_lower_review"])
    assert np.allclose(e7["sim975_ci_upper"], e7["sim975_ci_upper_review"])
    lo7 = np.maximum(e7["sel975_ci_lower"], e7["sim9875_ci_lower"])
    hi7 = np.minimum(e7["sel975_ci_upper"], e7["sim9875_ci_upper"])
    e7 = e7.assign(comb9875_ci_lower=lo7, comb9875_ci_upper=hi7)
    q20_rows = pd.concat([pc, e7], ignore_index=True)
    specs = [("combined", "comb_ci_lower", "comb_ci_upper"),
             ("combined, recalibrated", "comb9875_ci_lower", "comb9875_ci_upper"),
             ("fold intersection", "sel_ci_lower", "sel_ci_upper"),
             ("whole sample 0.95", "sim_ci_lower", "sim_ci_upper")]
    q20 = summarize_intervals(q20_rows, specs, CELL)
    pr = paired(q20_rows, ("comb9875_ci_lower", "comb9875_ci_upper"),
                ("sim_ci_lower", "sim_ci_upper"), CELL)
    pr_old = paired(q20_rows, ("comb9875_ci_lower", "comb9875_ci_upper"),
                    ("comb_ci_lower", "comb_ci_upper"), CELL)
    q20 = q20.merge(pr.rename(columns={"difference": "recal_minus_whole", "se": "recal_minus_whole_se"})
                    .drop(columns="replicates"), on=CELL, how="left")
    q20 = q20.merge(pr_old.rename(columns={"difference": "recal_minus_combined",
                                           "se": "recal_minus_combined_se"})
                    .drop(columns="replicates"), on=CELL, how="left")
    q20["narrowing"] = narrowing(q20)
    q20.to_csv(out / "q20-recalibrated.csv", index=False)

    # Q21: Experiment 10
    e10 = review[review["experiment"] == 10]
    specs10 = [("fold intersection 0.95", "sel_ci_lower", "sel_ci_upper"),
               ("fold intersection 0.975", "sel975_ci_lower", "sel975_ci_upper"),
               ("pooled", "sel_avg_ci_lower", "sel_avg_ci_upper"),
               ("combined", "comb_ci_lower", "comb_ci_upper"),
               ("combined, recalibrated", "comb9875_ci_lower", "comb9875_ci_upper"),
               ("whole sample 0.95", "sim_ci_lower", "sim_ci_upper"),
               ("whole sample 0.975", "sim975_ci_lower", "sim975_ci_upper"),
               ("whole sample 0.9875", "sim9875_ci_lower", "sim9875_ci_upper")]
    q21 = summarize_intervals(e10, specs10, ["always", "n", "estimator"])
    q21 = q21.merge(e10.groupby(["always", "n", "estimator"])[["full_lower", "full_upper", "true_pns"]]
                    .mean().reset_index(), on=["always", "n", "estimator"])
    q21.to_csv(out / "q21-point-identification.csv", index=False)

    # Q22: forced-treatment arms
    fo = review[review["estimator"] == "person-classes-forced"].copy()
    fo["full_lower_tp"], fo["full_upper_tp"] = fo["full_lower"], fo["full_upper"]
    fo["full_lower"], fo["full_upper"] = fo["forced_full_lower"], fo["forced_full_upper"]
    sf = summarize_intervals(fo, [("forced combined, recalibrated", "comb9875_ci_lower",
                                   "comb9875_ci_upper"),
                                  ("forced whole sample 0.95", "fsim_ci_lower", "fsim_ci_upper")],
                             CELL)
    widths = fo.groupby(CELL, dropna=False).agg(
        forced_full_width=("forced_full_upper", "mean"), forced_full_lower=("forced_full_lower", "mean"),
        full_width_tp=("full_upper_tp", "mean"), full_lower_tp=("full_lower_tp", "mean"),
        forced_pop_upper=("pop_upper", "mean"), forced_pop_lower=("pop_lower", "mean"),
        forced_none_upper=("fsim_upper", "mean"), forced_none_lower=("fsim_lower", "mean")).reset_index()
    widths["forced_full_width"] -= widths.pop("forced_full_lower")
    widths["full_width_tp"] -= widths.pop("full_lower_tp")
    widths["forced_pop_width"] = widths.pop("forced_pop_upper") - widths.pop("forced_pop_lower")
    widths["forced_none_width_estimate"] = widths.pop("forced_none_upper") - widths.pop("forced_none_lower")
    tp_len = q20[q20["interval"] == "combined, recalibrated"][CELL + ["mean_length"]].rename(
        columns={"mean_length": "tp_length"})
    q22 = sf.merge(widths, on=CELL, how="left").merge(tp_len, on=CELL, how="left")
    sel = q22["interval"] == "forced combined, recalibrated"
    q22.loc[sel, "share_removed_by_choice_arm"] = 1 - q22.loc[sel, "tp_length"] / q22.loc[sel, "mean_length"]
    q22.to_csv(out / "q22-forced-arms.csv", index=False)
    # reproduction of Q14
    st = added[(added["estimator"] == "person-classes") & added["experiment"].between(1, 5)]
    keys = CELL + ["replicate"]
    m = pc.merge(st, on=keys, suffixes=("", "_q14"))
    cols = ["sel_lower", "sel_upper", "sel_ci_lower", "sel_ci_upper", "sel975_ci_lower",
            "sel975_ci_upper", "comb_ci_lower", "comb_ci_upper", "pop_lower", "pop_upper"]
    diff = max(float(np.nanmax(np.abs(m[c] - m[c + "_q14"]))) for c in cols)
    pd.DataFrame([dict(rows_compared=len(m), rows_q14=len(st), max_abs_difference=diff)]).to_csv(
        out / "q22-reproduction.csv", index=False)

    # Q23: subgroups from a single split
    lab = review[review["estimator"] == "labels-single-split"].copy()
    for c in ("label_cover_truth", "label_cover_lower", "label_cover_upper", "label_disjoint"):
        lab[c] = lab[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    lab["all_labels"] = (lab["labels"] == 3).astype(float)
    q23 = lab.groupby(CELL, dropna=False).agg(
        replicates=("replicate", "size"), all_labels=("all_labels", "mean"),
        cover_truth=("label_cover_truth", "mean"), cover_lower=("label_cover_lower", "mean"),
        cover_upper=("label_cover_upper", "mean"), length=("label_length", "mean"),
        disjoint=("label_disjoint", "mean")).reset_index()
    q23.to_csv(out / "q23-single-split-subgroups.csv", index=False)

    # Q24: selection without loss
    q24 = pc.groupby(CELL, dropna=False).agg(
        zero_loss_share=("zero_loss_share", "mean"),
        mean_selection_loss=("mean_selection_loss", "mean"),
        agree_lower=("agree_lower", "mean"), agree_upper=("agree_upper", "mean")).reset_index()
    q24.to_csv(out / "q24-selection-loss.csv", index=False)

    # Q25: Experiment 9, Hajek and Horvitz-Thompson
    e9 = review[review["experiment"] == 9].copy()
    e9["form"] = e9["estimator"].str.split(", ").str[-1]
    e9["encoder"] = e9["estimator"].str.split(", ").str[0]
    m9 = summarize_intervals(e9, [("fold intersection", "sel_ci_lower", "sel_ci_upper")],
                             ["n", "encoder", "form"])
    e9["covers_target_lower"] = (e9["sel_ci_lower"] <= e9["pop_lower"]).astype(float)
    e9["covers_target_upper"] = (e9["pop_upper"] <= e9["sel_ci_upper"]).astype(float)
    e9["err_lower"] = e9["sel_lower"] - e9["pop_lower"]
    e9["err_upper"] = e9["sel_upper"] - e9["pop_upper"]
    t9 = e9.groupby(["n", "encoder", "form"]).agg(
        covers_target_lower=("covers_target_lower", "mean"),
        covers_target_upper=("covers_target_upper", "mean"),
        mean_error_lower=("err_lower", "mean"), mean_error_upper=("err_upper", "mean"),
        sd_lower=("sel_lower", "std"), sd_upper=("sel_upper", "std"),
        mean_se_lower=("sel_se_lower", "mean"), mean_se_upper=("sel_se_upper", "mean")).reset_index()
    q25 = m9.merge(t9, on=["n", "encoder", "form"])
    old9 = read("exp9-*.csv", stored=True)
    hj = e9[e9["form"] == "hajek"].copy()
    hj["estimator"] = hj["encoder"] + ", weighted"
    chk = hj.merge(old9, on=["n", "replicate", "estimator"], suffixes=("", "_q13"))
    q25["hajek_max_abs_difference_to_q13"] = float(
        np.nanmax(np.abs(chk["sel_lower"] - chk["sel_lower_q13"]))) if len(chk) else np.nan
    q25.to_csv(out / "q25-horvitz-thompson.csv", index=False)

    # Q26: coverage detail from the replicate rows of Q14
    st = st.copy()
    width = st["full_upper"] - st["full_lower"]
    frames = []
    for tag, lo, hi in (("combined", "comb_ci_lower", "comb_ci_upper"),
                        ("fold intersection", "sel_ci_lower", "sel_ci_upper"),
                        ("pooled", "sel_avg_ci_lower", "sel_avg_ci_upper")):
        m = interval_measures(st, tag, lo, hi)
        for frac in (0.25, 0.5, 0.75):
            m[f"covers_point_{int(frac * 100)}"] = covers(st[lo], st[hi], st["full_lower"] + frac * width)
        frames.append(pd.concat([st[CELL], m], axis=1))
    long = pd.concat(frames, ignore_index=True)
    meas = [c for c in long.columns if c.startswith("covers")]
    g = long.groupby(CELL + ["interval"], dropna=False, sort=False)
    q26 = g[meas].mean().reset_index().merge(
        g.size().rename("replicates").reset_index(), on=CELL + ["interval"])
    for c in meas:
        q26[c + "_se"] = mc_se(q26[c], q26["replicates"])
    q26.to_csv(out / "q26-coverage-detail.csv", index=False)
    print("tables written to", out)


if __name__ == "__main__":
    main()
