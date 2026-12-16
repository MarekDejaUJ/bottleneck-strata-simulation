"""Tables of questions Q27 to Q29 (PROTOCOL.md, section 9).

Usage:

    python summarize_design.py            # reads results/parts and review-replicates.csv

Reads the parts ``design-*.csv`` of ``simulation_design.py``, the parts ``dualbounds-*.csv``
of ``design_dualbounds.py`` and, for the three-arm rows of Experiments 1 to 5, the rows of
Q20 and Q22 in ``results/tables/review-replicates.csv``. Writes
``results/tables/design-replicates.csv``, ``design-dualbounds-replicates.csv``,
``q27-free-choice-population.csv``, ``q28-two-arm.csv`` and ``q29-dualbounds.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL = ["experiment", "purity", "decoy", "n", "k", "gamma", "lam"]
Z = 1.959963984540054
GAIN_RULE = 0.02


def read_parts(folder: Path, pattern: str) -> pd.DataFrame:
    files = sorted(folder.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)


def normalize(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for col in ("purity", "k", "gamma", "lam"):
        if col not in d:
            d[col] = np.nan
    d["decoy"] = d["decoy"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    for col in ("purity", "gamma", "lam", "k"):
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(-1.0)
    d.loc[d["experiment"].isin([4, 5]), "k"] = 4.0
    d.loc[d["experiment"] == 11, "k"] = 3.0
    return d


def has_error(col: pd.Series) -> pd.Series:
    return col.notna() & (col.astype(str).str.len() > 0) & (col.astype(str) != "nan")


def interval_measures(g: pd.DataFrame, lo: str, hi: str, end_lo: str, end_hi: str) -> dict:
    """Mean length, empty share and coverage of the truth and of the ends of the identified
    set, with Monte Carlo standard errors."""
    a, b = g[lo].to_numpy(float), g[hi].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, t = a[ok], b[ok], g["true_pns"].to_numpy(float)[ok]
    el, eu = g[end_lo].to_numpy(float)[ok], g[end_hi].to_numpy(float)[ok]
    length = np.where(b >= a, b - a, 0.0)
    r = a.size

    def share(x):
        return float(x.mean()), float(np.sqrt(x.mean() * (1 - x.mean()) / max(r, 1)))

    out = dict(replicates=r, mean_length=float(length.mean()),
               length_se=float(length.std(ddof=1) / np.sqrt(r)) if r > 1 else np.nan,
               empty=float((b < a).mean()))
    for name, cov in (("covers_truth", (a <= t) & (t <= b)),
                      ("covers_lower_end", (a <= el) & (el <= b)),
                      ("covers_upper_end", (a <= eu) & (eu <= b)),
                      ("covers_both_ends", (a <= el) & (eu <= b))):
        m, se = share(cov.astype(float))
        out[name], out[name + "_se"] = m, se
    return out


def three_arm_rows(design: pd.DataFrame, tables: Path) -> pd.DataFrame:
    """Rows of the proposed estimator and of the forced terms on the three-arm sample:
    Experiment 11 from the design parts, Experiments 1 to 5 from the rows of Q20 and Q22."""
    own = design[design["estimator"].isin(["person-classes", "person-classes-forced"])]
    review = normalize(pd.read_csv(tables / "review-replicates.csv", low_memory=False))
    review = review[review["experiment"].isin([1, 2, 3, 4, 5])
                    & review["estimator"].isin(["person-classes", "person-classes-forced"])]
    return pd.concat([own, review], ignore_index=True)


def q27(design: pd.DataFrame) -> pd.DataFrame:
    rows = []
    two = design[design["estimator"] == "two-arm"]
    for key, g in two.groupby(CELL, sort=True):
        width = lambda lo, hi: float((g[hi] - g[lo]).mean())  # noqa: E731
        row = dict(zip(CELL, key))
        row.update(replicates=len(g),
                   none_width=width("none_lower", "none_upper"),
                   forced_none_width=width("forced_none_lower", "forced_none_upper"),
                   full_width=width("full_lower", "full_upper"),
                   forced_full_width=width("forced_full_lower", "forced_full_upper"),
                   gain_lower=float((g["full_lower"] - g["forced_full_lower"]).mean()),
                   gain_upper=float((g["forced_full_upper"] - g["full_upper"]).mean()),
                   type_form_diff=float(g["type_form_diff"].max()))
        row["gain_full"] = row["forced_full_width"] - row["full_width"]
        row["gain_none"] = row["forced_none_width"] - row["none_width"]
        row["gain_full_share"] = (row["gain_full"] / row["forced_full_width"]
                                  if row["forced_full_width"] > 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def q27_replicates(design: pd.DataFrame) -> pd.DataFrame:
    """Narrowing by the free-choice arm in single replicates: the evaluation sample of a
    replicate gives the population bounds of the replicate."""
    two = design[design["estimator"] == "two-arm"].copy()
    fw = two["forced_full_upper"] - two["forced_full_lower"]
    two["gain_full"] = fw - (two["full_upper"] - two["full_lower"])
    two["gain_none"] = ((two["forced_none_upper"] - two["forced_none_lower"])
                        - (two["none_upper"] - two["none_lower"]))
    two["gain_full_share"] = np.where(fw > 0, two["gain_full"] / fw.where(fw > 0, 1.0), np.nan)
    rows = []
    for e, g in two.groupby("experiment", sort=True):
        rows.append(dict(experiment=e, replicates=len(g),
                         gain_full_median=float(g["gain_full"].median()),
                         gain_full_p95=float(g["gain_full"].quantile(0.95)),
                         gain_full_max=float(g["gain_full"].max()),
                         gain_full_share_median=float(g["gain_full_share"].median()),
                         gain_full_share_p95=float(g["gain_full_share"].quantile(0.95)),
                         gain_full_share_max=float(g["gain_full_share"].max()),
                         gain_full_positive=float((g["gain_full"] > 1e-12).mean()),
                         gain_none_max=float(g["gain_none"].max())))
    return pd.DataFrame(rows)


def q28(design: pd.DataFrame, three: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    two = design[design["estimator"] == "two-arm"]
    rows = []
    for key, g2 in two.groupby(CELL, sort=True):
        g3 = three
        for col, v in zip(CELL, key):
            g3 = g3[g3[col] == v]
        tp = g3[g3["estimator"] == "person-classes"].set_index("replicate")
        fo = g3[g3["estimator"] == "person-classes-forced"].set_index("replicate")
        base = dict(zip(CELL, key))
        parts = {
            "three arms, proposed": (tp, "comb9875_ci_lower", "comb9875_ci_upper",
                                     "full_lower", "full_upper"),
            "three arms, forced terms": (fo, "comb9875_ci_lower", "comb9875_ci_upper",
                                         "forced_full_lower", "forced_full_upper"),
            "three arms, no covariates": (tp, "sim_ci_lower", "sim_ci_upper",
                                          "full_lower", "full_upper"),
            "two arms, two-arm estimator": (g2, "comb9875_ci_lower", "comb9875_ci_upper",
                                            "forced_full_lower", "forced_full_upper"),
            "two arms, no covariates": (g2, "fsim_ci_lower", "fsim_ci_upper",
                                        "forced_full_lower", "forced_full_upper"),
        }
        lengths = {}
        for name, (g, lo, hi, el, eu) in parts.items():
            if g.empty:
                continue
            m = interval_measures(g, lo, hi, el, eu)
            lengths[name] = (g[hi] - g[lo]).clip(lower=0)
            pw = float((g["pop_upper"] - g["pop_lower"]).mean()) if (
                "pop_upper" in g and "no covariates" not in name) else np.nan
            rows.append(dict(base, interval=name, population_width=pw, **m))
        if "three arms, proposed" in lengths and "three arms, forced terms" in lengths:
            d = (lengths["three arms, proposed"] - lengths["three arms, forced terms"]).dropna()
            pair = dict(base, interval="paired: proposed minus forced terms",
                        mean_length=float(d.mean()), length_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                        replicates=len(d))
            rows.append(pair)
        if "three arms, proposed" in lengths and "two arms, two-arm estimator" in lengths:
            a, b = lengths["three arms, proposed"], lengths["two arms, two-arm estimator"]
            diff = float(a.mean() - b.mean())
            se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
            cell_pop = pop
            for col, v in zip(CELL, key):
                cell_pop = cell_pop[cell_pop[col] == v]
            gain = float(cell_pop["gain_full"].iloc[0]) if len(cell_pop) else np.nan
            rows.append(dict(base, interval="proposed minus two-arm estimator",
                             mean_length=diff, length_se=se, replicates=min(len(a), len(b)),
                             gain_full=gain,
                             rule_population=bool(gain >= GAIN_RULE),
                             rule_length=bool(diff < -2 * se),
                             rule_both=bool(gain >= GAIN_RULE and diff < -2 * se),
                             two_arm_shorter=bool(diff > 2 * se)))
    return pd.DataFrame(rows)


def q29(dual: pd.DataFrame, design: pd.DataFrame, three: pd.DataFrame) -> pd.DataFrame:
    ends = design[design["estimator"] == "two-arm"][
        CELL + ["replicate", "true_pns", "forced_full_lower", "forced_full_upper",
                "full_lower", "full_upper"]]
    d = dual.merge(ends, on=CELL + ["replicate"], how="left", suffixes=("", "_design"))
    d["true_pns"] = d["true_pns_design"].fillna(d["true_pns"])
    rows = []
    for key, g in d.groupby(CELL + ["sample"], sort=True):
        base = dict(zip(CELL + ["sample"], key))
        m = interval_measures(g, "db_ci_lower", "db_ci_upper", "forced_full_lower",
                              "forced_full_upper")
        rows.append(dict(base, interval="dual bounds, package",
                         errors=int(has_error(g["error"]).sum()), **m))
        gc = g.assign(c_lo=g["db_ci_lower"].clip(lower=0.0), c_hi=g["db_ci_upper"].clip(upper=1.0))
        rows.append(dict(base, interval="dual bounds, package, clipped",
                         errors=int(has_error(g["error"]).sum()),
                         **interval_measures(gc, "c_lo", "c_hi", "forced_full_lower",
                                             "forced_full_upper")))
    matched = []
    two = design[design["estimator"] == "two-arm"].copy()
    tp = three[three["estimator"] == "person-classes"].copy()
    for name, g, el, eu in (("two arms, two-arm estimator, 1.96 SE", two,
                             "forced_full_lower", "forced_full_upper"),
                            ("three arms, proposed, 1.96 SE", tp, "full_lower", "full_upper")):
        if g.empty or "sel_se_lower" not in g:
            continue
        g = g.assign(m_lo=g["sel_lower"] - Z * g["sel_se_lower"],
                     m_hi=g["sel_upper"] + Z * g["sel_se_upper"])
        g["u_lo"], g["u_hi"] = g["m_lo"], g["m_hi"]
        g["m_lo"] = g["m_lo"].clip(lower=0.0)
        g["m_hi"] = g["m_hi"].clip(upper=1.0)
        for key, gg in g.groupby(CELL, sort=True):
            matched.append(dict(zip(CELL, key), sample="", interval=name,
                                **interval_measures(gg, "m_lo", "m_hi", el, eu)))
            matched.append(dict(zip(CELL, key), sample="", interval=name + ", uncut",
                                **interval_measures(gg, "u_lo", "u_hi", el, eu)))
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(matched)], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=str(ROOT / "results" / "parts"))
    ap.add_argument("--tables", default=str(ROOT / "results" / "tables"))
    args = ap.parse_args()
    parts, tables = Path(args.parts), Path(args.tables)
    design = normalize(read_parts(parts, "design-*.csv"))
    dual = read_parts(parts, "dualbounds-*.csv")
    design.to_csv(tables / "design-replicates.csv", index=False)
    three = three_arm_rows(design, tables)
    pop = q27(design)
    pop.to_csv(tables / "q27-free-choice-population.csv", index=False)
    q27_replicates(design).to_csv(tables / "q27-replicate-gains.csv", index=False)
    q28(design, three, pop).to_csv(tables / "q28-two-arm.csv", index=False)
    if not dual.empty:
        dual = normalize(dual)
        dual.to_csv(tables / "design-dualbounds-replicates.csv", index=False)
        q29(dual, design, three).to_csv(tables / "q29-dualbounds.csv", index=False)
    errors = int(has_error(design["error"]).sum())
    print(f"design rows {len(design)} (errors {errors}); dualbounds rows {len(dual)}")


if __name__ == "__main__":
    main()
