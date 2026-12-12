#!/usr/bin/env python3
"""Combine data/raw/*.csv into data/processed/runs.csv (benchmarks) and data/processed/env.csv (peak/bandwidth).

    python -X utf8 scripts\\parse_results.py
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for path in sorted(glob.glob(os.path.join(RAW, "*.csv"))):
        stage = os.path.splitext(os.path.basename(path))[0]
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            print(f"skip empty {path}")
            continue
        df.insert(0, "stage", stage)
        frames.append(df)
    if not frames:
        raise SystemExit("no raw CSV files in data/raw - run scripts/run_experiments.py first")
    allrows = pd.concat(frames, ignore_index=True)

    env = allrows[allrows["stage"] == "env"].copy()
    runs = allrows[allrows["stage"] != "env"].copy()

    # derived columns
    runs["family"] = runs["kernel"].str.split("_").str[0]          # dense / csr
    runs["variant"] = runs["kernel"].str.replace(r"^(dense|csr)_", "", regex=True)
    runs["working_set_MB"] = runs["bytes_lo"] / 1e6
    runs["B_MB"] = 4.0 * runs["K"] * runs["N"] / 1e6
    runs["cv_pct"] = 100.0 * (runs["t_max_s"] - runs["t_min_s"]) / runs["t_med_s"]  # spread across reps

    bad = runs[runs["ok"] != 1]
    runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)
    env.to_csv(os.path.join(OUT, "env.csv"), index=False)

    # compact summary: one line per measured configuration
    cols = ["stage", "tag", "kernel", "M", "K", "N", "density_actual", "structure", "threads", "pin", "tile", "dtile",
            "blayout", "part", "t_med_s", "gflops_useful", "gflops_dense_equiv", "gbps_lo", "rel_err", "ok", "conv_s"]
    runs[cols].to_csv(os.path.join(OUT, "summary.csv"), index=False)

    print(f"{len(runs)} benchmark rows, {len(env)} env rows -> data/processed/")
    print(f"max relative error vs reference: {runs['rel_err'].max():.2e}")
    if len(bad):
        print(f"WARNING: {len(bad)} rows failed the correctness check (ok=0):")
        print(bad[["stage", "kernel", "M", "K", "N", "density_actual", "threads", "rel_err"]].to_string(index=False))
    else:
        print("all rows passed the correctness check (ok=1)")
    hi = runs[runs["cv_pct"] > 20]
    if len(hi):
        print(f"note: {len(hi)} rows have (max-min)/median > 20% across repetitions (noisy); see cv_pct in runs.csv")


if __name__ == "__main__":
    main()
