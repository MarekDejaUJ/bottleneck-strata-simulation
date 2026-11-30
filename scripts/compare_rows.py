"""Compare replicate tables of two runs on the columns of the reference run.

Usage:
    python compare_rows.py <results folder> <reference folder>

Both folders hold ``tables/exp<N>-replicates.csv``. For every table of the reference
folder the rows are matched by cell, replicate and estimator, and the largest absolute
difference over the columns of the reference is printed, with the columns that differ.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["experiment", "purity", "decoy", "n", "k", "replicate", "estimator"]
SKIP = ["seconds", "traceback", "error"]


def main() -> None:
    new_root, ref_root = Path(sys.argv[1]), Path(sys.argv[2])
    worst_all = 0.0
    for ref_file in sorted((ref_root / "tables").glob("exp*-replicates.csv*")):
        new_file = new_root / "tables" / ref_file.name
        if not new_file.exists():
            other = ref_file.name[:-3] if ref_file.name.endswith(".gz") else ref_file.name + ".gz"
            new_file = new_root / "tables" / other
        if not new_file.exists():
            print(ref_file.name, "missing in", new_root)
            continue
        ref = pd.read_csv(ref_file, dtype={"error": str}, low_memory=False)
        new = pd.read_csv(new_file, dtype={"error": str}, low_memory=False)
        cols = [c for c in ref.columns if c not in KEYS + SKIP]
        both = new.merge(ref, on=KEYS, suffixes=("", "_ref"))
        worst, differ = 0.0, []
        for col in cols:
            a = pd.to_numeric(both[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(both[col + "_ref"], errors="coerce").to_numpy(dtype=float)
            diff = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
            diff = np.nan_to_num(diff, nan=np.inf)
            if diff.max() > 0:
                differ.append((col, float(diff.max()), int((diff > 0).sum())))
            worst = max(worst, float(diff.max()))
        worst_all = max(worst_all, worst)
        print(f"{ref_file.name}: {len(both)} of {len(ref)} reference rows matched, "
              f"{len(cols)} columns, largest difference {worst:.3g}")
        for col, size, count in sorted(differ, key=lambda d: -d[1])[:10]:
            print(f"    {col}: largest {size:.3g}, {count} rows")
    print("largest difference over all tables:", f"{worst_all:.3g}")


if __name__ == "__main__":
    main()
