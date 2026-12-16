"""Check A11 of PROTOCOL.md (section 10): the dual bounds of the package ``dualbounds`` on
the respondents of the two forced-treatment arms of every analysis, item and direction.
The script runs in the environment of ``../method-validation/comparator/requirements.txt``.

Usage:
    python design_dualbounds.py data/analysis.csv
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from application import ANALYSES, DIRECTIONS, ITEMS, design, key_of, load
from dualbounds.generic import DualBounds

HERE = Path(__file__).resolve().parent


def pns(y0, y1, x):
    """The event of PNS for the coded outcome of the direction."""
    return ((y1 == 1) & (y0 == 0)).astype(float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="analysis file written by extract.R")
    ap.add_argument("--out", default=str(HERE.parents[0] / "results"))
    args = ap.parse_args()
    frame, features = load(args.data)
    rows = []
    for analysis in ANALYSES:
        for item in ITEMS:
            for direction in DIRECTIONS:
                data, _ = design(frame, features, analysis, item, direction)
                forced = data.subset(np.flatnonzero(data.arm < 2))
                key = key_of(analysis, item, direction)
                np.random.seed(int(np.random.SeedSequence(key + [9]).generate_state(1)[0]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = DualBounds(f=pns, outcome=forced.y.astype(float), treatment=forced.x,
                                     covariates=forced.features,
                                     propensities=np.full(forced.n, 0.5),
                                     outcome_model="ridge").fit(
                        nfolds=5, aipw=True, alpha=0.05, verbose=False).results()
                rows.append(dict(analysis=analysis, item=item, direction=direction,
                                 n=forced.n, estimator="dualbounds-forced",
                                 lower=float(res.loc["Estimate", "Lower"]),
                                 upper=float(res.loc["Estimate", "Upper"]),
                                 se_lower=float(res.loc["SE", "Lower"]),
                                 se_upper=float(res.loc["SE", "Upper"]),
                                 ci_lower=float(res.loc["Conf. Int.", "Lower"]),
                                 ci_upper=float(res.loc["Conf. Int.", "Upper"])))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "design-dualbounds.csv", index=False)


if __name__ == "__main__":
    main()
