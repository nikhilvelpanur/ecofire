#!/usr/bin/env python3
"""
Rebuild Pipeline: ADD weekly NDVI/LSWI alongside existing monthly NDVI.

IMPORTANT: Does NOT replace ndvi_mean. Keeps it as the complete (0% NaN)
baseline. Weekly features are supplementary — the model uses them when
available and falls back to monthly when they're NaN.

Lesson learned: weekly NDVI has 53.5% NaN (cloud gaps). Replacing the
0% NaN monthly signal caused a cascade of NaN in all interaction terms
(ndvi_x_freq, dry_veg, fire_weather etc.) and dropped P@50 from 9% to 8.5%.

Keeps (from original data):
- ndvi_mean: monthly composite, 0% NaN (complete)
- ndvi_diff_4w: monthly-derived 4-week change, 0% NaN

Adds (from weekly Sentinel-2):
- ndvi_weekly: true weekly NDVI (53.5% NaN — gappy but temporally precise)
- ndvi_diff_1w: 1-week NDVI change (rapid drying signal)
- lswi: weekly land surface water index (fuel moisture proxy)
- lswi_diff_1w: 1-week moisture change
- lswi_diff_4w: 4-week moisture change
- ndvi_lswi_ratio: vegetation health vs moisture balance

Input:  cache/ndvi_weekly/ndvi_lswi_YYYY_WW.parquet
        data/{train,val,test}_pre_weekly_ndvi.parquet (original backups)
Output: data/{train,val,test}.parquet (original + weekly features)

Usage: python3 rebuild_weekly_ndvi.py [--dry-run]
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")
NDVI_WEEKLY_DIR = CACHE_DIR / "ndvi_weekly"

# NO columns dropped — we keep ndvi_mean and old ndvi_diff_4w intact

# New columns this script adds (supplementary, alongside monthly)
NEW_NDVI_COLS = [
    "ndvi_weekly",      # true weekly NDVI (supplements ndvi_mean)
    "ndvi_diff_1w",     # 1-week NDVI change (rapid drying signal)
    "lswi",             # raw weekly LSWI
    "lswi_diff_1w",     # 1-week LSWI change
    "lswi_diff_4w",     # 4-week LSWI change
    "ndvi_lswi_ratio",  # NDVI / LSWI ratio
]


def load_weekly_ndvi():
    """Load all weekly NDVI/LSWI parquets and compute derived features.

    Returns DataFrame with columns:
        cell_id, year, week, ndvi_weekly, ndvi_diff_1w, ndvi_diff_4w,
        lswi, lswi_diff_1w, lswi_diff_4w, ndvi_lswi_ratio
    """
    print("\n" + "=" * 60)
    print("LOADING WEEKLY NDVI/LSWI DATA")
    print("=" * 60)

    parquet_files = sorted(NDVI_WEEKLY_DIR.glob("ndvi_lswi_*.parquet"))
    n_files = len(parquet_files)

    if n_files == 0:
        print("  ERROR: No files found in", NDVI_WEEKLY_DIR)
        sys.exit(1)

    print(f"  Found {n_files} weekly parquet files")

    # Load all files with progress reporting
    chunks = []
    t0 = time.time()
    for i, f in enumerate(parquet_files):
        df = pd.read_parquet(f)
        chunks.append(df)
        if (i + 1) % 50 == 0 or (i + 1) == n_files:
            elapsed = time.time() - t0
            print(f"  Loaded {i+1}/{n_files} files ({elapsed:.1f}s)")

    print("  Concatenating...")
    raw = pd.concat(chunks, ignore_index=True)
    print(f"  Raw data: {len(raw):,} rows, columns: {raw.columns.tolist()}")

    # Validate expected columns
    expected_cols = {"cell_id", "ndvi", "lswi", "year", "week"}
    missing = expected_cols - set(raw.columns)
    if missing:
        print(f"  WARNING: Missing expected columns: {missing}")
        print(f"  Available columns: {raw.columns.tolist()}")
        # Try to adapt — maybe columns are named differently
        if "ndvi_mean" in raw.columns and "ndvi" not in raw.columns:
            raw = raw.rename(columns={"ndvi_mean": "ndvi"})
            print("  Renamed ndvi_mean → ndvi")

    # Rename ndvi → ndvi_weekly to distinguish from old monthly ndvi_mean
    raw = raw.rename(columns={"ndvi": "ndvi_weekly"})

    # Report coverage
    n_cells = raw["cell_id"].nunique()
    year_range = f"{raw['year'].min()}-{raw['year'].max()}"
    week_range = f"W{raw['week'].min():02d}-W{raw['week'].max():02d}"
    print(f"  Cells: {n_cells:,}, Years: {year_range}, Weeks: {week_range}")

    # Deduplicate: if same (cell_id, year, week) appears in multiple files
    # (e.g., boundary weeks), take mean
    before = len(raw)
    raw = raw.groupby(["cell_id", "year", "week"], as_index=False).agg({
        "ndvi_weekly": "mean",
        "lswi": "mean",
    })
    after = len(raw)
    if before != after:
        print(f"  Deduped: {before:,} → {after:,} rows ({before - after:,} duplicate cell-weeks)")

    # Sort for rolling computations
    print("  Computing derived features...")
    raw = raw.sort_values(["cell_id", "year", "week"]).reset_index(drop=True)

    # Compute diff features using groupby + shift (vectorized, memory-efficient)
    # Sort key: (cell_id, year, week) — already sorted
    # shift(1) = 1 week ago, shift(4) = 4 weeks ago
    grouped = raw.groupby("cell_id", sort=False)

    raw["ndvi_diff_1w"] = (raw["ndvi_weekly"] - grouped["ndvi_weekly"].shift(1)).astype(np.float32)
    raw["ndvi_diff_4w"] = (raw["ndvi_weekly"] - grouped["ndvi_weekly"].shift(4)).astype(np.float32)
    raw["lswi_diff_1w"] = (raw["lswi"] - grouped["lswi"].shift(1)).astype(np.float32)
    raw["lswi_diff_4w"] = (raw["lswi"] - grouped["lswi"].shift(4)).astype(np.float32)

    # NDVI/LSWI ratio: vegetation health vs moisture
    # Guard against division by zero (LSWI can be 0 or negative)
    raw["ndvi_lswi_ratio"] = np.where(
        np.abs(raw["lswi"]) > 0.01,
        (raw["ndvi_weekly"] / raw["lswi"]).astype(np.float32),
        np.float32(np.nan)
    )

    # Downcast to float32 for space efficiency
    for col in ["ndvi_weekly", "lswi"]:
        raw[col] = raw[col].astype(np.float32)

    # Drop ndvi_diff_4w — the backup already has a 0% NaN monthly version.
    # Keeping this weekly version (65% NaN) would cause a column collision.
    raw = raw.drop(columns=["ndvi_diff_4w"], errors="ignore")

    # Report NaN stats from shift operations (expected for first 1-4 weeks per cell)
    for col in ["ndvi_diff_1w", "lswi_diff_1w", "lswi_diff_4w", "ndvi_lswi_ratio"]:
        pct_nan = raw[col].isna().mean() * 100
        print(f"    {col}: {pct_nan:.1f}% NaN (from shift/division)")

    print(f"  Weekly NDVI features ready: {len(raw):,} cell-weeks, "
          f"{len(NEW_NDVI_COLS)} new columns")

    return raw


def rebuild(dry_run=False):
    """Add weekly NDVI/LSWI to original data (from backup). Keeps ndvi_mean."""
    print("\n" + "=" * 60)
    print("WEEKLY NDVI REBUILD PIPELINE (AUGMENT, NOT REPLACE)")
    if dry_run:
        print("*** DRY RUN — no files will be modified ***")
    print("=" * 60)

    # Step 1: Load and prepare weekly NDVI/LSWI features
    weekly_features = load_weekly_ndvi()
    merge_cols = [c for c in weekly_features.columns if c not in ("cell_id", "year", "week")]
    print(f"\n  Merge columns: {merge_cols}")

    # Step 2: Rebuild each split FROM BACKUP (original data with ndvi_mean intact)
    for split in ["train", "val", "test"]:
        backup_path = DATA_DIR / f"{split}_pre_weekly_ndvi.parquet"
        output_path = DATA_DIR / f"{split}.parquet"

        if not backup_path.exists():
            print(f"\n  {split}: backup not found at {backup_path}, skip")
            continue

        print(f"\n  {'─' * 50}")
        print(f"  REBUILDING {split.upper()} (from backup)")
        print(f"  {'─' * 50}")

        t0 = time.time()

        # Step 2a: Read keys from BACKUP to check coverage
        keys_df = pd.read_parquet(backup_path, columns=["cell_id", "year", "week"])
        n_rows = len(keys_df)
        print(f"  Rows: {n_rows:,}")

        schema = pq.read_schema(backup_path)
        all_cols = schema.names
        print(f"  Original columns: {len(all_cols)} (includes ndvi_mean)")

        # Step 2b: Compute coverage
        merged_keys = keys_df.merge(
            weekly_features[["cell_id", "year", "week"]].drop_duplicates(),
            on=["cell_id", "year", "week"],
            how="left",
            indicator=True
        )
        n_matched = (merged_keys["_merge"] == "both").sum()
        pct = 100 * n_matched / n_rows
        print(f"  Weekly coverage: {n_matched:,}/{n_rows:,} rows ({pct:.1f}%)")

        del keys_df, merged_keys

        if dry_run:
            print(f"  DRY RUN — skipping actual merge for {split}")
            continue

        # Step 2c: Load full BACKUP parquet (has ndvi_mean, no weekly features)
        print(f"  Loading {backup_path.name}...")
        df = pd.read_parquet(backup_path)
        load_time = time.time() - t0
        print(f"  Loaded in {load_time:.1f}s: {len(df):,} rows x {len(df.columns)} cols")

        # Verify ndvi_mean is present and complete
        if "ndvi_mean" in df.columns:
            nan_pct = df["ndvi_mean"].isna().mean() * 100
            print(f"  ndvi_mean: {nan_pct:.1f}% NaN (should be ~0%)")

        # Step 2d: LEFT JOIN weekly features (adds alongside, doesn't replace)
        t1 = time.time()
        df = df.merge(weekly_features, on=["cell_id", "year", "week"], how="left")
        merge_time = time.time() - t1
        print(f"  Merged in {merge_time:.1f}s: {len(df):,} rows x {len(df.columns)} cols")

        if len(df) != n_rows:
            print(f"  ERROR: Row count changed! {n_rows:,} → {len(df):,}")
            continue

        # Step 2e: Report feature stats
        print(f"  Weekly feature stats (supplementary — NaN expected):")
        for col in NEW_NDVI_COLS:
            if col in df.columns:
                valid = df[col].notna().sum()
                pct_v = 100 * valid / len(df)
                if valid > 0:
                    mn, mx = df[col].min(), df[col].max()
                    print(f"    {col:20s}: {pct_v:5.1f}% valid, range [{mn:.4f}, {mx:.4f}]")
                else:
                    print(f"    {col:20s}: {pct_v:5.1f}% valid (all NaN)")

        # Step 2f: Save
        t2 = time.time()
        df.to_parquet(output_path, index=False)
        save_time = time.time() - t2
        size_mb = output_path.stat().st_size / 1024 / 1024
        total_time = time.time() - t0
        print(f"  Saved: {output_path} ({size_mb:.1f} MB) in {save_time:.1f}s")
        print(f"  Total time for {split}: {total_time:.1f}s")

        del df

    # Final summary
    print(f"\n{'=' * 60}")
    print("REBUILD COMPLETE")
    print("=" * 60)

    if not dry_run:
        train_path = DATA_DIR / "train.parquet"
        if train_path.exists():
            schema = pq.read_schema(train_path)
            cols = schema.names
            print(f"\nFinal feature set ({len(cols)} columns):")
            for i, c in enumerate(cols):
                marker = " *** NEW (weekly)" if c in NEW_NDVI_COLS else ""
                marker = " *** KEPT (monthly)" if c in ("ndvi_mean", "ndvi_diff_4w") else marker
                print(f"  {i+1:3d}. {c}{marker}")

    print("\nMonthly features KEPT (0% NaN, complete):")
    print("  - ndvi_mean (monthly composite)")
    print("  - ndvi_diff_4w (monthly-derived)")
    print("\nWeekly features ADDED (supplementary, ~50% NaN):")
    for col in NEW_NDVI_COLS:
        print(f"  - {col}")


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    rebuild(dry_run=dry_run)
