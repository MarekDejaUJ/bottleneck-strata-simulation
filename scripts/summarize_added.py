"""Tables for questions Q14 to Q17 of the protocol.

Reads the replicate tables written by ``simulation_added.py`` (``exp1-added-replicates.csv``
to ``exp5-added-replicates.csv`` and ``exp7-added-replicates.csv``) and, for the reference
estimators, the replicate tables of ``simulation.py`` and ``simulation_more.py``. Writes,
into the folder of the added tables: ``exp1-added-cells.csv`` to ``exp7-added-cells.csv``,
``q14-first-stage.csv``, ``q14-paired.csv``, ``q14-choices.csv``, ``q14-coverage.csv``,
``q14-pn-ps.csv``, ``q15-family.csv``, ``q16-subgroups.csv`` and ``q17-folds.csv``.

Usage:
    python summarize_added.py [results folder] [folder of the added replicate tables]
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
ADDED = Path(sys.argv[2]) if len(sys.argv) > 2 else TABLES
CELL = ["experiment", "purity", "decoy", "n", "k"]
EXPERIMENTS = (1, 2, 3, 4, 5, 7)
TOL = 1e-3  # Monte Carlo error of the evaluation sample
PRIMARY = "person-classes"
# estimators of the stored tables that serve as references, by experiment
REFERENCE = {1: ("plain", "bottleneck-logistic", "bottleneck-auto", "unit-terms"),
             2: ("plain", "bottleneck-logistic", "bottleneck-auto", "reach-practice", "unit-terms"),
             3: ("plain", "bottleneck-logistic", "bottleneck-auto", "unit-terms"),
             4: ("plain", "bottleneck-k4", "bottleneck-auto", "bottleneck-boost-k4", "unit-terms",
                 "unit-terms-boost"),
             5: ("plain", "bottleneck-k4", "bottleneck-boost-auto", "bottleneck-boost-k4",
                 "unit-terms", "unit-terms-boost"),
             7: ("plain", "bottleneck-logistic")}
# intervals of a row: tag, lower limit, upper limit
INTERVALS = [("sel", "sel_ci_lower", "sel_ci_upper"),
             ("selavg", "sel_avg_ci_lower", "sel_avg_ci_upper"),
             ("comb", "comb_ci_lower", "comb_ci_upper"),
             ("combavg", "combavg_ci_lower", "combavg_ci_upper"),
             ("sim", "sim_ci_lower", "sim_ci_upper")]
LABELS = ("labels-clusters", "labels-classes", "labels-classes-person")
FIVE = ("clusters-tuned", "person-classes", "clusters-tuned-f5", "person-classes-f5")


def table_file(folder: Path, name: str) -> Path:
    """Path of a table in plain form or, when the plain file is absent, in compressed form
    (``<name>.gz``); pandas reads both."""
    plain = folder / name
    packed = folder / (name + ".gz")
    return packed if packed.exists() and not plain.exists() else plain


def covers(lower: pd.Series, upper: pd.Series, value: pd.Series) -> pd.Series:
    """Indicator that an interval contains a value; missing where the interval is missing."""
    out = ((lower <= value) & (value <= upper)).astype(float)
    return out.where(lower.notna() & upper.notna())


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Columns of the measures of a replicate table: widths, lengths, coverage, effects."""
    df = df.copy()
    df["error"] = df["error"].fillna("")
    df["purity"] = df["purity"].fillna(-1.0)
    ok = df[df["error"] == ""].copy()
    ok.attrs["failures"] = int((df["error"] != "").sum())
    new = {}
    new["pop_width"] = ok["pop_upper"] - ok["pop_lower"]
    new["full_width"] = ok["full_upper"] - ok["full_lower"]
    valid = (ok["pop_lower"] <= ok["true_pns"] + TOL) & (ok["true_pns"] <= ok["pop_upper"] + TOL)
    new["valid_pns"] = valid.astype(float).where(ok["pop_lower"].notna())
    if "sel_lower" in ok:
        new["sel_width"] = ok["sel_upper"] - ok["sel_lower"]
        new["sel_err_lower"] = ok["sel_lower"] - ok["pop_lower"]
        new["sel_err_upper"] = ok["sel_upper"] - ok["pop_upper"]
    for tag, cl, ch in INTERVALS:
        if cl not in ok:
            continue
        new[f"{tag}_ci_width"] = (ok[ch] - ok[cl]).clip(lower=0.0)
        new[f"{tag}_covers_truth"] = covers(ok[cl], ok[ch], ok["true_pns"])
        new[f"{tag}_covers_lower_end"] = covers(ok[cl], ok[ch], ok["full_lower"])
        new[f"{tag}_covers_upper_end"] = covers(ok[cl], ok[ch], ok["full_upper"])
        if tag != "sim":
            # the population value of the fold maps is the target of the estimates
            new[f"{tag}_covers_lower_target"] = (ok[cl] <= ok["pop_lower"]).astype(float).where(
                ok[cl].notna() & ok["pop_lower"].notna())
            new[f"{tag}_covers_upper_target"] = (ok["pop_upper"] <= ok[ch]).astype(float).where(
                ok[ch].notna() & ok["pop_upper"].notna())
        new[f"{tag}_below_half"] = (ok[ch] < 0.5).astype(float).where(ok[ch].notna())
        new[f"{tag}_excludes_zero"] = (ok[cl] > 0.0).astype(float).where(ok[cl].notna())
    new["full_upper_below_half"] = (ok["full_upper"] < 0.5).astype(float)
    new["full_lower_above_zero"] = (ok["full_lower"] > 0.0).astype(float)
    for q in ("pn", "ps"):
        cl, ch = f"sel_{q}_ci_lower", f"sel_{q}_ci_upper"
        if cl not in ok:
            continue
        new[f"sel_{q}_width"] = ok[f"sel_{q}_upper"] - ok[f"sel_{q}_lower"]
        new[f"sel_{q}_ci_width"] = (ok[ch] - ok[cl]).clip(lower=0.0)
        new[f"sel_{q}_covers_truth"] = covers(ok[cl], ok[ch], ok[f"true_{q}"])
        new[f"sel_{q}_covers_lower_end"] = covers(ok[cl], ok[ch], ok[f"full_{q}_lower"])
        new[f"sel_{q}_covers_upper_end"] = covers(ok[cl], ok[ch], ok[f"full_{q}_upper"])
    out = pd.concat([ok, pd.DataFrame(new, index=ok.index)], axis=1)
    out.attrs["failures"] = ok.attrs["failures"]
    return out


def load_added(exp: int) -> pd.DataFrame | None:
    path = table_file(ADDED, f"exp{exp}-added-replicates.csv")
    if not path.exists():
        return None
    return derive(pd.read_csv(path, dtype={"error": str}, low_memory=False))


def load_reference(exp: int) -> pd.DataFrame | None:
    """Rows of the reference estimators of the stored replicate table of an experiment."""
    path = table_file(TABLES, f"exp{exp}-replicates.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"error": str}, low_memory=False)
    df = df[df["estimator"].isin(REFERENCE[exp])]
    return derive(df)


def cell_means(ok: pd.DataFrame) -> pd.DataFrame:
    """Means per cell and estimator of every numeric column, with the number of
    replicates and standard errors of the main lengths."""
    g = ok.groupby(CELL + ["estimator"], sort=False)
    skip = set(CELL) | {"replicate"}
    cols = [c for c in ok.columns if c not in skip and pd.api.types.is_numeric_dtype(ok[c])
            and not pd.api.types.is_bool_dtype(ok[c])]
    bools = [c for c in ok.columns if c not in skip and (
        pd.api.types.is_bool_dtype(ok[c]) or ok[c].dropna().isin([True, False]).all()
        and ok[c].dtype == object and ok[c].notna().any())]
    parts = [g.size().rename("replicates"), g[cols].mean()]
    for c in bools:
        if c not in cols:
            parts.append(g[c].apply(lambda s: s.dropna().astype(float).mean()).rename(c))
    errors = {col + "_se": g[col].std(ddof=1) / np.sqrt(g[col].count())
              for col in ("pop_width", "sel_ci_width", "selavg_ci_width", "comb_ci_width",
                          "sim_ci_width") if col in ok}
    return pd.concat(parts + [pd.DataFrame(errors)], axis=1).reset_index()


def first_stage(added: pd.DataFrame, ref: pd.DataFrame | None) -> pd.DataFrame:
    """Q14: per cell and estimator, the measures of the bounds and of the intervals, for
    the estimators of ``simulation_added.py`` and the reference estimators."""
    keep = ["replicates", "pop_width", "pop_width_se", "loss", "valid_pns", "sel_width",
            "sel_err_lower", "sel_err_upper", "full_width", "full_upper_below_half",
            "full_lower_above_zero", "fit_rmse", "eval_log_prob", "eval_log_prob_exact",
            "agree_lower", "agree_upper", "fit_seconds"]
    for tag, _, _ in INTERVALS:
        keep += [f"{tag}_ci_width", f"{tag}_ci_width_se", f"{tag}_covers_truth",
                 f"{tag}_covers_lower_end", f"{tag}_covers_lower_end_se",
                 f"{tag}_covers_upper_end", f"{tag}_covers_upper_end_se", f"{tag}_below_half",
                 f"{tag}_excludes_zero"]
    frames = []
    for source, ok in (("added", added), ("reference", ref)):
        if ok is None or ok.empty:
            continue
        ok = ok[~ok["estimator"].isin(LABELS)]
        cells = cell_means(ok)
        for tag, _, _ in INTERVALS:
            for end in ("lower_end", "upper_end"):
                col = f"{tag}_covers_{end}"
                if col in cells:
                    # Monte Carlo standard error of a share of the replicates
                    cells[col + "_se"] = np.sqrt(cells[col] * (1 - cells[col]) / cells["replicates"])
        cells.insert(len(CELL) + 1, "source", source)
        frames.append(cells[CELL + ["estimator", "source"] + [c for c in keep if c in cells]])
    out = pd.concat(frames, ignore_index=True)
    sim = out[out["estimator"] == "one-stratum"].set_index(CELL)["sim_ci_width"].rename("sim_width")
    out = out.join(sim, on=CELL)
    for tag in ("sel", "selavg", "comb"):
        if f"{tag}_ci_width" in out:
            out[f"{tag}_against_sim"] = out[f"{tag}_ci_width"] / out["sim_width"] - 1.0
    return out.drop(columns="sim_width")


def paired_lengths(added: pd.DataFrame, ref: pd.DataFrame | None) -> pd.DataFrame:
    """Q14: mean paired differences of the interval lengths between the primary estimator
    and every other estimator of a cell (primary minus other), with standard errors. The
    whole-sample interval without strata enters as the estimator ``whole-sample``."""
    rows = []
    two = added[(added["folds"] == 2) & ~added["estimator"].isin(LABELS)]
    both = two if ref is None else pd.concat([two, ref[ref["estimator"] != "plain"]])
    for tag in ("sel", "selavg", "comb"):
        col = f"{tag}_ci_width"
        if col not in both:
            continue
        wide = both.pivot_table(index=CELL + ["replicate"], columns="estimator", values=col)
        if PRIMARY not in wide:
            continue
        sim = two[two["estimator"] == PRIMARY].set_index(CELL + ["replicate"])["sim_ci_width"]
        wide["whole-sample"] = sim
        for other in wide.columns:
            if other == PRIMARY:
                continue
            d = (wide[PRIMARY] - wide[other]).dropna()
            for cell, v in d.groupby(level=list(range(len(CELL)))):
                rows.append(dict(zip(CELL, cell), interval=tag, first=PRIMARY, second=other,
                                 replicates=len(v), difference=v.mean(),
                                 se=v.std(ddof=1) / np.sqrt(len(v)),
                                 first_shorter=float((v < 0).mean())))
    return pd.DataFrame(rows)


def choices(added: pd.DataFrame) -> pd.DataFrame:
    """Q14 and Q15: distribution over folds and replicates of the chosen penalty of the
    logistic model, of the family, number and penalty of the fold maps of an estimator,
    and of the families of the two choices."""
    rows = []
    ok = added[~added["estimator"].isin(LABELS)]
    for keys, part in ok.groupby(CELL + ["estimator"], sort=False):
        folds = int(part["folds"].iloc[0])
        for quantity, stem in (("logistic_penalty", "logistic_penalty_fold"),
                               ("family", "family_fold"), ("number", "k_fold"),
                               ("penalty", "penalty_fold"), ("choice", "choice_fold"),
                               ("choice_fit", "choice_fit_fold")):
            cols = [f"{stem}{f}" for f in range(folds) if f"{stem}{f}" in part]
            if not cols:
                continue
            if quantity in ("choice", "choice_fit") and keys[-1] != quantity.replace("_", "-"):
                continue
            if quantity == "logistic_penalty" and keys[-1] != "clusters-tuned":
                continue
            values = pd.concat([part[c] for c in cols]).dropna()
            if values.empty:
                continue
            for value, share in values.value_counts(normalize=True).sort_index().items():
                rows.append(dict(zip(CELL + ["estimator"], keys), quantity=quantity,
                                 value=value, share=float(share), folds=len(values)))
    return pd.DataFrame(rows)


def coverage_reference(cells: pd.DataFrame) -> pd.DataFrame:
    """Q14: for every estimator and interval, the number of entries (cell and end of the
    identified set) of Experiments 1 to 5 with a coverage at or below a threshold, against
    the number expected when every entry has coverage 0.95 exactly."""
    rows = []
    base = cells[cells["experiment"].isin([1, 2, 3, 4, 5])]
    for estimator, part in base.groupby("estimator", sort=False):
        for tag in ("sel", "selavg", "comb", "combavg", "sim"):
            cols = [f"{tag}_covers_lower_end", f"{tag}_covers_upper_end"]
            if cols[0] not in part:
                continue
            sub = part[["replicates"] + cols].dropna()
            if sub.empty:
                continue
            cov = np.concatenate([sub[c].to_numpy() for c in cols])
            reps = np.concatenate([sub["replicates"].to_numpy()] * 2)
            for thr in (0.90, 0.91, 0.92, 0.93):
                expected = float(binom.cdf(np.floor(thr * reps + 1e-9), reps, 0.95).sum())
                rows.append(dict(estimator=estimator, interval=tag, entries=cov.size,
                                 threshold=thr, observed=int((cov <= thr + 1e-9).sum()),
                                 expected=expected, mean_coverage=float(cov.mean()),
                                 lowest=float(cov.min())))
    return pd.DataFrame(rows)


def pn_ps(added: pd.DataFrame, ref: pd.DataFrame | None) -> pd.DataFrame:
    """Q14: intervals for PN and PS with strata, per cell and estimator."""
    frames = []
    for source, ok in (("added", added), ("reference", ref)):
        if ok is None or "sel_pn_ci_width" not in ok:
            continue
        ok = ok[ok["sel_pn_ci_width"].notna()]
        if ok.empty:
            continue
        g = ok.groupby(CELL + ["estimator"], sort=False)
        cols = [f"sel_{q}_{m}" for q in ("pn", "ps")
                for m in ("width", "ci_width", "covers_truth", "covers_lower_end",
                          "covers_upper_end")]
        part = pd.concat([g.size().rename("replicates"), g[cols].mean()], axis=1).reset_index()
        part.insert(len(CELL) + 1, "source", source)
        frames.append(part)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def family(q14: pd.DataFrame) -> pd.DataFrame:
    """Q15: mean interval lengths of every estimator of a cell of Experiments 1 to 5 and the
    distance from the shortest mean length among the estimators of ``simulation_added.py``
    with two folds."""
    two = q14[(q14["source"] == "added") & ~q14["estimator"].str.endswith("-f5")
              & (q14["experiment"] != 7)]
    out = two[CELL + ["estimator", "replicates"]].copy()
    for tag in ("sel", "selavg", "comb"):
        col = f"{tag}_ci_width"
        out[col] = two[col]
        out[f"{tag}_distance"] = two[col] - two.groupby(CELL)[col].transform("min")
        out[f"{tag}_rank"] = two.groupby(CELL)[col].rank(method="min")
    return out


def subgroups(added: pd.DataFrame) -> pd.DataFrame:
    """Q16: bounds per subgroup with a joint level, per cell and rule."""
    ok = added[added["estimator"].isin(LABELS)].copy()
    if ok.empty:
        return pd.DataFrame()
    ok["three_labels"] = (ok["labels"] == 3).astype(float)
    flags = ["label_cover_truth", "label_cover_lower", "label_cover_upper", "label_disjoint"]
    for c in flags:
        ok[c] = ok[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    cols = ["three_labels", *flags, "label_length", "label_truth_range"]
    cols += [c for c in ok.columns if c.startswith("label") and c[5:6].isdigit()]
    g = ok.groupby(CELL + ["estimator"], sort=False)
    return pd.concat([g.size().rename("replicates"), g[cols].mean()], axis=1).reset_index()


def folds(added: pd.DataFrame) -> pd.DataFrame:
    """Q17: two and five folds in the cells that run five folds."""
    five_cells = added.loc[added["folds"] == 5, CELL].drop_duplicates()
    if five_cells.empty:
        return pd.DataFrame()
    ok = added.merge(five_cells, on=CELL)
    ok = ok[ok["estimator"].isin(FIVE)]
    rows = []
    for keys, part in ok.groupby(CELL + ["estimator"], sort=False):
        row = dict(zip(CELL + ["estimator"], keys), folds=int(part["folds"].iloc[0]),
                   replicates=len(part), pop_width=part["pop_width"].mean(),
                   sel_width=part["sel_width"].mean())
        for tag in ("sel", "selavg", "comb", "combavg"):
            for m in ("ci_width", "covers_truth", "covers_lower_end", "covers_upper_end",
                      "covers_lower_target", "covers_upper_target"):
                row[f"{tag}_{m}"] = part[f"{tag}_{m}"].mean()
        for side in ("lower", "upper"):
            sd = part[f"sel_err_{side}"].std(ddof=1)
            row[f"se_ratio_{side}"] = part[f"sel_se_{side}"].mean() / sd if sd > 0 else np.nan
            row[f"sel_err_{side}"] = part[f"sel_err_{side}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    added_all, ref_all = [], []
    for exp in EXPERIMENTS:
        added = load_added(exp)
        if added is None:
            continue
        ref = load_reference(exp)
        cell_means(added).to_csv(ADDED / f"exp{exp}-added-cells.csv", index=False)
        added_all.append(added)
        if ref is not None:
            ref_all.append(ref)
        print(f"Experiment {exp}: {len(added)} rows, {added.attrs['failures']} failures")
    added = pd.concat(added_all, ignore_index=True)
    ref = pd.concat(ref_all, ignore_index=True) if ref_all else None
    q14 = first_stage(added, ref)
    q14.to_csv(ADDED / "q14-first-stage.csv", index=False)
    paired_lengths(added, ref).to_csv(ADDED / "q14-paired.csv", index=False)
    choices(added).to_csv(ADDED / "q14-choices.csv", index=False)
    coverage_reference(q14).to_csv(ADDED / "q14-coverage.csv", index=False)
    pn_ps(added, ref).to_csv(ADDED / "q14-pn-ps.csv", index=False)
    family(q14).to_csv(ADDED / "q15-family.csv", index=False)
    subgroups(added).to_csv(ADDED / "q16-subgroups.csv", index=False)
    folds(added).to_csv(ADDED / "q17-folds.csv", index=False)


if __name__ == "__main__":
    main()
