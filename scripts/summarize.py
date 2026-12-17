"""Tables for the questions of the protocol.

Reads the replicate tables written by ``simulation.py`` and ``simulation_more.py`` and
writes, into ``results/tables``: ``exp1-cells.csv`` to ``exp9-cells.csv`` and
``q1-validity.csv`` to ``q13-design-arms.csv``.

Usage:
    python summarize.py [results folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

RESULTS = (Path(sys.argv[1]) if len(sys.argv) > 1
           else Path(__file__).resolve().parents[1] / "results")
TABLES = RESULTS / "tables"
CELL = ["experiment", "purity", "decoy", "n", "k"]
PAIRS = [("bottleneck", "kmeans-weighted"), ("bottleneck", "bottleneck-unweighted"),
         ("bottleneck", "bottleneck-logistic"), ("bottleneck-logistic", "kmeans-fitted"),
         ("bottleneck-logistic", "effect-quantiles"), ("bottleneck-logistic", "term-pairs"),
         ("bottleneck-logistic", "term-pairs-soft"),
         ("reach-practice", "bottleneck"),
         ("reach-practice", "bottleneck-logistic"), ("reach-practice", "kmeans-fitted"),
         ("reach-practice", "kmeans-groups"), ("reach-practice", "bottleneck-groups"),
         ("bottleneck-groups", "kmeans-groups"),
         ("unit-terms", "bottleneck-logistic"), ("unit-terms", "bottleneck-k4"),
         ("unit-terms-boost", "bottleneck-boost-k4"), ("bottleneck-k4", "kmeans-k4"),
         ("bottleneck-boost-k4", "bottleneck-k4")]
TOL = 1e-3  # Monte Carlo error of the evaluation sample
STRATA_EXPERIMENTS = (1, 2, 3, 4, 5, 7)  # replicate tables with the columns of Experiments 1 to 3
# intervals of a row: tag, lower limit, upper limit
INTERVALS = [("plug", "ci_lower", "ci_upper"), ("sel", "sel_ci_lower", "sel_ci_upper"),
             ("selavg", "sel_avg_ci_lower", "sel_avg_ci_upper"),
             ("comb", "comb_ci_lower", "comb_ci_upper"), ("sim", "sim_ci_lower", "sim_ci_upper"),
             ("selnorm", "selnorm_ci_lower", "selnorm_ci_upper"),
             ("cand", "cand_ci_lower", "cand_ci_upper"),
             ("cand3", "cand3_ci_lower", "cand3_ci_upper"), ("raw", "raw_ci_lower", "raw_ci_upper"),
             ("arm", "arm_ci_lower", "arm_ci_upper"),
             ("armavg", "arm_avg_ci_lower", "arm_avg_ci_upper")] + [
    (tag, f"{tag}_ci_lower", f"{tag}_ci_upper")
    for tag in ("shrink0", "shrink5", "shrink50", "minarm5", "minarm10")]
ESTIMATES = [("plug", "pns_lower", "pns_upper"), ("sel", "sel_lower", "sel_upper"),
             ("raw", "raw_lower", "raw_upper"), ("arm", "arm_lower", "arm_upper")]


def table_file(folder: Path, name: str) -> Path:
    """Path of a table in plain form or, when the plain file is absent, in compressed form
    (``<name>.gz``); pandas reads both."""
    plain = folder / name
    packed = folder / (name + ".gz")
    return packed if packed.exists() and not plain.exists() else plain


def covers(lower: pd.Series, upper: pd.Series, value: pd.Series) -> pd.Series:
    """Share-ready indicator that an interval contains a value; missing where the interval
    is missing."""
    out = ((lower <= value) & (value <= upper)).astype(float)
    return out.where(lower.notna() & upper.notna())


def load(exp: int) -> pd.DataFrame:
    df = pd.read_csv(table_file(TABLES, f"exp{exp}-replicates.csv"), dtype={"error": str},
                     low_memory=False)
    df["error"] = df["error"].fillna("")
    df["purity"] = df["purity"].fillna(-1.0)
    ok = df[df["error"] == ""].copy()
    ok.attrs["failures"] = int((df["error"] != "").sum())
    for col in ("oracle_lower", "oracle_upper", "best_width_2", "best_width_3", "best_width_4"):
        if col not in ok:
            ok[col] = np.nan
    oracle = ok["estimator"] == "oracle"
    # ends of the identified set: full covariates; for the true profiles, their exact bounds
    ok["end_lower"] = np.where(oracle, ok["oracle_lower"], ok["full_lower"])
    ok["end_upper"] = np.where(oracle, ok["oracle_upper"], ok["full_upper"])
    ok["pop_width"] = ok["pop_upper"] - ok["pop_lower"]
    ok["full_width"] = ok["full_upper"] - ok["full_lower"]
    ok["oracle_width"] = ok["oracle_upper"] - ok["oracle_lower"]
    # narrowest population width that as many strata as the cell uses can give
    ok["best_width"] = np.select([ok["k"] == 2, ok["k"] == 3], [ok["best_width_2"], ok["best_width_3"]],
                                 ok["best_width_4"])
    ok["pop_pn_width"] = ok["pop_pn_upper"] - ok["pop_pn_lower"]
    ok["pop_ps_width"] = ok["pop_ps_upper"] - ok["pop_ps_lower"]
    ok["full_pn_width"] = ok["full_pn_upper"] - ok["full_pn_lower"]
    ok["full_ps_width"] = ok["full_ps_upper"] - ok["full_ps_lower"]
    for q in ("pns", "pn", "ps"):
        lo = "pop_lower" if q == "pns" else f"pop_{q}_lower"
        hi = "pop_upper" if q == "pns" else f"pop_{q}_upper"
        valid = (ok[lo] <= ok[f"true_{q}"] + TOL) & (ok[f"true_{q}"] <= ok[hi] + TOL)
        ok[f"valid_{q}"] = valid.astype(float).where(ok[lo].notna())
    for tag, lo, hi in ESTIMATES:
        if lo not in ok:
            continue
        ok[f"{tag}_width"] = ok[hi] - ok[lo]
        ok[f"{tag}_err_lower"] = ok[lo] - ok["pop_lower"]
        ok[f"{tag}_err_upper"] = ok[hi] - ok["pop_upper"]
        ok[f"{tag}_contains"] = covers(ok[lo], ok[hi], ok["true_pns"])
    for tag, cl, ch in INTERVALS:
        if cl not in ok:
            continue
        ok[f"{tag}_ci_width"] = (ok[ch] - ok[cl]).clip(lower=0.0)
        ok[f"{tag}_covers_truth"] = covers(ok[cl], ok[ch], ok["true_pns"])
        ok[f"{tag}_covers_lower_end"] = covers(ok[cl], ok[ch], ok["end_lower"])
        ok[f"{tag}_covers_upper_end"] = covers(ok[cl], ok[ch], ok["end_upper"])
    for q in ("pn", "ps"):
        cl, ch = f"sel_{q}_ci_lower", f"sel_{q}_ci_upper"
        if cl not in ok:
            continue
        ok[f"sel_{q}_width"] = ok[f"sel_{q}_upper"] - ok[f"sel_{q}_lower"]
        ok[f"sel_{q}_ci_width"] = (ok[ch] - ok[cl]).clip(lower=0.0)
        ok[f"sel_{q}_covers_truth"] = covers(ok[cl], ok[ch], ok[f"true_{q}"])
        ok[f"sel_{q}_covers_lower_end"] = covers(ok[cl], ok[ch], ok[f"full_{q}_lower"])
        ok[f"sel_{q}_covers_upper_end"] = covers(ok[cl], ok[ch], ok[f"full_{q}_upper"])
    ok["bound_ratio"] = np.where(ok["information_bound"] > 1e-9,
                                 ok["loss"] / ok["information_bound"], np.nan)
    if "pattern_bound" in ok:
        ok["pattern_ratio"] = np.where(ok["pattern_bound"] > 1e-9,
                                       ok["loss"] / ok["pattern_bound"], np.nan)
        ok["information_share"] = np.where(ok["info_c_v_given_t"] > 1e-12,
                                           ok["info_b_v_given_t"] / ok["info_c_v_given_t"], np.nan)
        ok["loss_identity_gap"] = (ok["loss"] - ok["loss_patterns"]).abs()
    average = ok["estimator"].str.startswith("fitted-average")
    ok["average_err_lower"] = (ok["pop_lower"] - ok["full_lower"]).where(average)
    ok["average_err_upper"] = (ok["pop_upper"] - ok["full_upper"]).where(average)
    ok["average_negative_width"] = (ok["pns_upper"] < ok["pns_lower"]).astype(float).where(average)
    return ok


MEANS = ["pop_lower", "pop_upper", "pop_width", "full_lower", "full_upper", "full_width",
         "oracle_width", "best_width", "best_width_2", "best_width_3", "best_width_4",
         "pop_pn_width", "pop_ps_width", "full_pn_width", "full_ps_width",
         "valid_pns", "valid_pn", "valid_ps", "binding_patterns", "strata", "sel_strata",
         "incompatible", "info_c_v_given_t", "information_bound", "loss", "seconds"] + [
    f"{tag}_{m}" for tag in ("plug", "sel")
    for m in ("width", "err_lower", "err_upper", "contains", "ci_width", "covers_truth",
              "covers_lower_end", "covers_upper_end")] + [
    f"selavg_{m}" for m in ("ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")]
ADDED = ["best_width_6", "margin_below_02", "margin_below_05", "info_b_v_given_t", "pattern_bound",
         "pattern_error", "pattern_ratio", "information_share", "loss_identity_gap",
         "agree_lower", "agree_upper", "fit_rmse", "k_fold0", "k_fold1",
         "average_err_lower", "average_err_upper", "average_negative_width",
         "raw_width", "raw_contains", "arm_width", "arm_contains"] + [
    f"{tag}_{m}" for tag, _, _ in INTERVALS if tag not in ("plug", "sel", "selavg")
    for m in ("ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")] + [
    f"sel_{q}_{m}" for q in ("pn", "ps")
    for m in ("width", "ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")]


def per_cell(ok: pd.DataFrame) -> pd.DataFrame:
    g = ok.groupby(CELL + ["estimator"])
    cols = [c for c in MEANS + ADDED if c in ok]
    errors = {col + "_se": g[col].std(ddof=1) / np.sqrt(g[col].count())
              for col in ("pop_width", "plug_width", "sel_width", "sel_ci_width", "comb_ci_width")
              if col in ok}
    out = pd.concat([g.size().rename("replicates"), g[cols].mean(), pd.DataFrame(errors)],
                    axis=1).reset_index()
    plain = out[out["estimator"] == "plain"].set_index(CELL)["pop_width"].rename("plain_pop_width")
    out = out.join(plain, on=CELL).copy()
    for ref, name in (("full_width", "share_of_full_gain"), ("oracle_width", "share_of_oracle_gain"),
                      ("best_width", "share_of_best_gain")):
        span = out["plain_pop_width"] - out[ref]
        out[name] = np.where(span > 1e-6, (out["plain_pop_width"] - out["pop_width"]) / span, np.nan)
    for col in ("ami_combined", "ami_access", "ami_practice"):
        if col in ok and ok[col].notna().any():
            out = out.merge(g[col].mean().reset_index(), on=CELL + ["estimator"], how="left")
    return out


def paired(ok: pd.DataFrame, value: str = "pop_width", pairs=PAIRS) -> pd.DataFrame:
    """Mean paired differences of a column between two estimators per cell."""
    wide = ok.pivot_table(index=CELL + ["replicate"], columns="estimator", values=value)
    rows = []
    for a, b in pairs:
        if a not in wide or b not in wide:
            continue
        d = (wide[a] - wide[b]).dropna()
        for cell, v in d.groupby(level=list(range(len(CELL)))):
            rows.append(dict(zip(CELL, cell), first=a, second=b, replicates=len(v),
                             difference=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)),
                             first_smaller=float((v < 0).mean())))
    return pd.DataFrame(rows)


def coverage_reference(cells: pd.DataFrame) -> pd.DataFrame:
    """Entries (cell, estimator, end of the identified set) of Experiments 1 to 3 with a
    coverage at or below a threshold, against the number expected when every entry has
    coverage 0.95 exactly. Every interval is summarized over the same estimator-cell rows,
    those with all four intervals."""
    rows = []
    base = cells[cells["experiment"].isin([1, 2, 3])]
    tags = [t for t in ("plug", "sel", "selavg", "comb") if f"{t}_covers_lower_end" in base]
    every = [f"{t}_covers_{end}_end" for t in tags for end in ("lower", "upper")]
    base = base[base[every].notna().all(axis=1)]
    for tag in tags:
        cols = [f"{tag}_covers_lower_end", f"{tag}_covers_upper_end"]
        part = base[["replicates"] + cols]
        cov = np.concatenate([part[c].to_numpy() for c in cols])
        reps = np.concatenate([part["replicates"].to_numpy()] * 2)
        for thr in (0.90, 0.91, 0.92, 0.93):
            expected = float(binom.cdf(np.floor(thr * reps + 1e-9), reps, 0.95).sum())
            rows.append(dict(interval=tag, entries=cov.size, threshold=thr,
                             observed=int((cov <= thr + 1e-9).sum()), expected=expected,
                             mean_coverage=float(cov.mean()), lowest=float(cov.min())))
    return pd.DataFrame(rows)


def other(exp: int) -> pd.DataFrame | None:
    path = table_file(TABLES, f"exp{exp}-replicates.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"error": str}, low_memory=False)
    df["error"] = df["error"].fillna("")
    out = df[df["error"] == ""].copy()
    out.attrs["failures"] = int((df["error"] != "").sum())
    out["pop_width"] = out["pop_upper"] - out["pop_lower"]
    out["full_width"] = out["full_upper"] - out["full_lower"]
    if "none_lower" in out:
        out["none_width"] = out["none_upper"] - out["none_lower"]
        span = out["none_width"] - out["full_width"]
        out["share_of_full_gain"] = np.where(span > 1e-6, (out["none_width"] - out["pop_width"]) / span,
                                             np.nan)
    return out


def mean_se(g, col: str) -> pd.DataFrame:
    return pd.DataFrame({col: g[col].mean(), col + "_se": g[col].std(ddof=1) / np.sqrt(g[col].count())})


def main() -> None:
    exps = [e for e in STRATA_EXPERIMENTS
            if table_file(TABLES, f"exp{e}-replicates.csv").exists()]
    data = {e: load(e) for e in exps}
    cells = {e: per_cell(data[e]) for e in exps}
    for e in exps:
        cells[e].to_csv(TABLES / f"exp{e}-cells.csv", index=False)
    main_exps = [e for e in exps if e != 7]
    both = pd.concat([data[e] for e in main_exps], ignore_index=True)
    allc = pd.concat([cells[e] for e in main_exps], ignore_index=True)
    failures = {e: (len(data[e]), data[e].attrs["failures"]) for e in exps}

    # Q1
    q1 = both.groupby(["experiment", "estimator"]).agg(
        replicates=("valid_pns", "size"), valid_pns=("valid_pns", "mean"),
        valid_pn=("valid_pn", "mean"), valid_ps=("valid_ps", "mean")).reset_index()

    # Q2
    q2_cols = CELL + ["estimator", "replicates", "pop_lower", "pop_upper", "pop_width",
                      "pop_width_se", "full_width", "oracle_width", "best_width",
                      "best_width_2", "best_width_3", "best_width_4", "best_width_6",
                      "share_of_full_gain", "share_of_oracle_gain", "share_of_best_gain",
                      "pop_pn_width", "full_pn_width", "pop_ps_width", "full_ps_width",
                      "binding_patterns", "margin_below_02", "margin_below_05"]
    allc[[c for c in q2_cols if c in allc]].to_csv(TABLES / "q2-widths.csv", index=False)
    pd.concat([paired(data[e]) for e in main_exps], ignore_index=True).to_csv(
        TABLES / "q2-paired.csv", index=False)

    # Q3: every cell of every experiment
    q3_tags = ("plug", "sel", "selavg", "comb", "sim")
    q3_cols = [f"{tag}_{m}" for tag in ("plug", "sel")
               for m in ("width", "width_se", "err_lower", "err_upper", "contains")] + [
        f"{tag}_{m}" for tag in q3_tags
        for m in ("ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")] + [
        "sel_ci_width_se", "comb_ci_width_se"] + [
        f"sel_{q}_{m}" for q in ("pn", "ps")
        for m in ("width", "ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")]
    q3 = allc[CELL + ["estimator", "replicates", "pop_width"] + [c for c in q3_cols if c in allc]]
    q3.to_csv(TABLES / "q3-finite-sample.csv", index=False)
    # coverage by group of cells: strata can narrow the bounds or not
    plain = allc[allc["estimator"] == "plain"].set_index(CELL)
    gain = plain["pop_width"] - plain["full_width"]
    both = both.join((gain > 1e-3).rename("narrowing_available"), on=CELL)
    cov = [f"{tag}_{m}" for tag in ("plug", "sel")
           for m in ("contains", "covers_truth", "covers_lower_end", "covers_upper_end")] + [
        f"{tag}_{m}" for tag in ("selavg", "comb", "sim")
        for m in ("covers_truth", "covers_lower_end", "covers_upper_end")]
    cov = [c for c in cov if c in both]
    q3g = both.groupby(["experiment", "narrowing_available", "estimator", "n"]).agg(
        replicates=("replicate", "size"), **{c: (c, "mean") for c in cov}).reset_index()
    q3g.to_csv(TABLES / "q3-coverage.csv", index=False)

    # Q4
    lr = both[both["bound_ratio"].notna()].copy()
    plain_w = both[both["estimator"] == "plain"].set_index(CELL + ["replicate"])["pop_width"]
    lr = lr.join(plain_w.rename("plain_w"), on=CELL + ["replicate"])
    lr["largest_loss"] = lr["plain_w"] - lr["full_width"]
    lr["bound_below_largest_loss"] = lr["information_bound"] < lr["largest_loss"]
    lr["pattern_bound_below_largest_loss"] = lr["pattern_bound"] < lr["largest_loss"]
    q4 = lr.groupby(["experiment", "estimator"]).agg(
        replicates=("bound_ratio", "size"), ratio_max=("bound_ratio", "max"),
        ratio_median=("bound_ratio", "median"), bound_min=("information_bound", "min"),
        bound_mean=("information_bound", "mean"), loss_mean=("loss", "mean"),
        largest_loss_max=("largest_loss", "max"),
        bound_below_largest_loss=("bound_below_largest_loss", "mean"),
        pattern_ratio_max=("pattern_ratio", "max"), pattern_ratio_median=("pattern_ratio", "median"),
        pattern_bound_min=("pattern_bound", "min"), pattern_bound_mean=("pattern_bound", "mean"),
        pattern_bound_below_largest_loss=("pattern_bound_below_largest_loss", "mean"),
        information_share=("information_share", "mean"), pattern_error=("pattern_error", "mean"),
        loss_identity_gap_max=("loss_identity_gap", "max")).reset_index()

    q1.to_csv(TABLES / "q1-validity.csv", index=False)
    q4.to_csv(TABLES / "q4-information-bound.csv", index=False)

    # Q5 and Q6
    if 2 in cells:
        keep = ["decoy", "n", "estimator", "replicates", "pop_width", "pop_width_se", "full_width",
                "oracle_width", "best_width", "share_of_full_gain", "share_of_oracle_gain",
                "share_of_best_gain", "plug_width", "sel_width", "sel_ci_width", "comb_ci_width",
                "sel_covers_truth", "sel_covers_lower_end", "sel_covers_upper_end"]
        keep += [c for c in ("ami_combined", "ami_access", "ami_practice") if c in cells[2]]
        cells[2][keep].to_csv(TABLES / "q5-two-group.csv", index=False)
    if 3 in cells:
        keep = ["decoy", "n", "estimator", "replicates", "pop_lower", "pop_upper", "pop_width",
                "pop_width_se", "full_lower", "full_upper", "full_width", "oracle_width",
                "best_width", "share_of_full_gain", "share_of_oracle_gain", "share_of_best_gain",
                "plug_width", "sel_width", "sel_ci_width", "comb_ci_width",
                "sel_covers_truth", "sel_covers_lower_end", "sel_covers_upper_end"]
        cells[3][keep].to_csv(TABLES / "q6-mixed-sign.csv", index=False)

    # Q7: estimators without strata beside the strata of the same relevance model
    names = ["plain", "bottleneck-logistic", "bottleneck-k4", "bottleneck-boost-k4", "unit-terms",
             "unit-terms-boost", "fitted-average", "fitted-average-boost"]
    q7_cols = ["pop_lower", "pop_upper", "pop_width", "pop_width_se", "share_of_full_gain",
               "valid_pns", "agree_lower", "agree_upper", "fit_rmse", "sel_width", "raw_width",
               "plug_width", "plug_contains", "average_err_lower", "average_err_upper",
               "average_negative_width"] + [
        f"{tag}_{m}" for tag in ("plug", "sel", "selavg", "selnorm", "cand", "cand3", "raw", "comb")
        for m in ("ci_width", "covers_truth", "covers_lower_end", "covers_upper_end")]
    q7 = allc[allc["estimator"].isin(names)]
    q7[CELL + ["estimator", "replicates"] + [c for c in q7_cols if c in q7]].to_csv(
        TABLES / "q7-without-strata.csv", index=False)
    unit_pairs = [("unit-terms", "bottleneck-logistic"), ("unit-terms", "bottleneck-k4"),
                  ("unit-terms-boost", "bottleneck-boost-k4")]
    pd.concat([paired(data[e], "sel_ci_width", unit_pairs) for e in main_exps],
              ignore_index=True).to_csv(TABLES / "q7-paired-intervals.csv", index=False)

    # Q8: Experiments 4 and 5
    q8 = allc[allc["experiment"].isin([4, 5])]
    if len(q8):
        keep = ["experiment", "n", "estimator", "replicates", "pop_width", "pop_width_se",
                "full_width", "best_width_2", "best_width_3", "best_width_4", "best_width_6",
                "share_of_full_gain", "valid_pns", "valid_pn", "valid_ps", "sel_width",
                "sel_ci_width", "comb_ci_width", "sim_ci_width", "sel_covers_truth",
                "sel_covers_lower_end", "sel_covers_upper_end", "comb_covers_truth",
                "comb_covers_lower_end", "comb_covers_upper_end", "k_fold0", "k_fold1",
                "binding_patterns", "margin_below_02", "margin_below_05"]
        q8[[c for c in keep if c in q8]].to_csv(TABLES / "q8-graded-interaction.csv", index=False)

    # Q9: clustering rules (Experiment 6)
    rule = other(6)
    if rule is not None:
        key = ["population", "allocation", "pi_choice", "n"]
        g = rule.groupby(key + ["estimator"])
        t = pd.concat([g.size().rename("replicates"), mean_se(g, "pop_width"),
                       g[["none_width", "full_width", "share_of_full_gain", "pattern_error"]].mean()],
                      axis=1).reset_index()
        wide = rule.pivot_table(index=key + ["replicate"], columns="estimator", values="pop_width")
        rows = []
        for b in ("kmeans", "kmeans-arm", "kmeans-root"):
            d = (wide["bottleneck"] - wide[b]).dropna()
            for cell, v in d.groupby(level=list(range(len(key)))):
                rows.append(dict(zip(key, cell), estimator=b, difference=v.mean(),
                                 difference_se=v.std(ddof=1) / np.sqrt(len(v)),
                                 bottleneck_narrower=float((v < 0).mean())))
        t = t.merge(pd.DataFrame(rows), on=key + ["estimator"], how="left")
        t.to_csv(TABLES / "q9-clustering-rule.csv", index=False)
        cell6 = rule.groupby(key + ["estimator"]).mean(numeric_only=True).reset_index()
        cell6.to_csv(TABLES / "exp6-cells.csv", index=False)
        failures[6] = (len(rule), rule.attrs["failures"])

    # Q10: number of strata
    fixed = both["estimator"].str.match(r"^(plain|bottleneck-logistic|bottleneck-k\d|"
                                        r"bottleneck-auto1?|bottleneck-boost-auto1?)$")
    q10 = both[fixed].copy()
    in_q10 = ((q10["experiment"] == 1) & (q10["k"] == 3) & q10["decoy"]) | q10["experiment"].isin(
        [3, 4, 5])
    q10 = q10[in_q10]
    if len(q10):
        g = q10.groupby(CELL + ["estimator"])
        cols = ["pop_width", "sel_width", "sel_ci_width", "comb_ci_width", "sel_covers_truth",
                "sel_covers_lower_end", "sel_covers_upper_end", "comb_covers_truth",
                "comb_covers_lower_end", "comb_covers_upper_end", "k_fold0", "k_fold1"]
        t = g[[c for c in cols if c in q10]].mean()
        t.insert(0, "replicates", g.size())
        if "k_fold0" in q10:
            chosen = pd.concat([q10[["k_fold0"]].rename(columns={"k_fold0": "chosen"}),
                                q10[["k_fold1"]].rename(columns={"k_fold1": "chosen"})])
            chosen = chosen.join(pd.concat([q10[CELL + ["estimator"]]] * 2))
            share = (chosen.dropna().groupby(CELL + ["estimator"])["chosen"]
                     .value_counts(normalize=True).unstack(fill_value=0.0))
            share.columns = [f"chosen_{int(c)}" for c in share.columns]
            t = t.join(share)
        t.reset_index().to_csv(TABLES / "q10-number-of-strata.csv", index=False)

    # Q11: sensitivity of the interval
    tags = ("sel", "shrink0", "shrink5", "shrink50", "minarm5", "minarm10", "arm", "armavg",
            "selnorm", "selavg", "comb")
    rows = []
    for e in (1, 7):
        if e not in data:
            continue
        part = data[e][data[e]["estimator"].isin(["plain", "bottleneck-logistic"])]
        for keyvals, grp in part.groupby(CELL + ["estimator"]):
            for tag in tags:
                if f"{tag}_ci_width" not in grp:
                    continue
                n = grp[f"{tag}_ci_width"].count()
                if n == 0:
                    continue
                row = dict(zip(CELL + ["estimator"], keyvals), interval=tag, replicates=int(n),
                           ci_width=grp[f"{tag}_ci_width"].mean())
                for end in ("truth", "lower_end", "upper_end"):
                    p = grp[f"{tag}_covers_{end}"].mean()
                    row[f"covers_{end}"] = p
                    row[f"covers_{end}_se"] = float(np.sqrt(p * (1 - p) / n))
                rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(TABLES / "q11-sensitivity.csv", index=False)
    coverage_reference(allc).to_csv(TABLES / "q11-coverage-reference.csv", index=False)

    # Q12: clustering rules against the error of the fitted distributions (Experiment 8)
    noise = other(8)
    if noise is not None:
        key = ["population", "fit_size", "estimator"]
        g = noise.groupby(key)
        t = pd.concat([g.size().rename("replicates"), mean_se(g, "pop_width"),
                       g[[c for c in ("none_width", "full_width", "best_width", "share_of_full_gain",
                                      "fit_rmse", "term_error", "within_margin", "pattern_error",
                                      "agree_lower", "agree_upper", "margin_below_02",
                                      "margin_below_05") if c in noise]].mean()], axis=1)
        t.reset_index().to_csv(TABLES / "q12-estimation-error.csv", index=False)
        t.reset_index().to_csv(TABLES / "exp8-cells.csv", index=False)
        failures[8] = (len(noise), noise.attrs["failures"])

    # Q13: design arms that depend on covariates (Experiment 9)
    arms = other(9)
    if arms is not None:
        arms["valid_pns"] = ((arms["pop_lower"] <= arms["true_pns"] + TOL)
                             & (arms["true_pns"] <= arms["pop_upper"] + TOL)).astype(float)
        arms["sel_width"] = arms["sel_upper"] - arms["sel_lower"]
        arms["sel_contains"] = covers(arms["sel_lower"], arms["sel_upper"], arms["true_pns"])
        arms["sel_ci_width"] = (arms["sel_ci_upper"] - arms["sel_ci_lower"]).clip(lower=0.0)
        for end, col in (("truth", "true_pns"), ("lower_end", "full_lower"),
                         ("upper_end", "full_upper")):
            arms[f"sel_covers_{end}"] = covers(arms["sel_ci_lower"], arms["sel_ci_upper"], arms[col])
        g = arms.groupby(["n", "estimator"])
        t = g[["true_pns", "full_lower", "full_upper", "pop_lower", "pop_upper", "pop_width",
               "valid_pns", "sel_lower", "sel_upper", "sel_width", "sel_contains", "sel_ci_width",
               "sel_covers_truth", "sel_covers_lower_end", "sel_covers_upper_end",
               "smallest_arm_probability"]].mean()
        t.insert(0, "replicates", g.size())
        t.reset_index().to_csv(TABLES / "q13-design-arms.csv", index=False)
        t.reset_index().to_csv(TABLES / "exp9-cells.csv", index=False)
        failures[9] = (len(arms), arms.attrs["failures"])
    print(failures)


if __name__ == "__main__":
    main()
