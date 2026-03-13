#!/usr/bin/env python3
"""
Download weekly Sentinel-2 NDVI + LSWI via Google Earth Engine.

Weekly composites (not monthly) capture the 1-2 week vegetation drying
signal that precedes fire ignition — invisible in monthly averages.

NDVI = (B8 - B4) / (B8 + B4)       — vegetation greenness/health
LSWI = (B8A - B11) / (B8A + B11)   — leaf water content (fuel moisture)

Output: cache/ndvi_weekly/ndvi_lswi_YYYY_WW.parquet
Columns: cell_id, ndvi, lswi, year, week

Usage: python download_ndvi_weekly.py
"""

import os
import sys
import json
import time
import socket
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

# Global socket timeout — kills any GEE HTTP call that hangs > 90s
socket.setdefaulttimeout(90)

CACHE_DIR = Path("cache/ndvi_weekly")
GRID_DIR = Path("grid")
DATA_DIR = Path("data")
BBOX = (73.8, 11.3, 78.7, 18.6)  # Karnataka: west, south, east, north

# Period: Jan 2020 — Dec 2025 (matching training data)
YEAR_START = 2020
YEAR_END = 2025

# GEE batch size (stay under FeatureCollection limit)
BATCH_SIZE = 5000


def init_gee():
    """Initialize Google Earth Engine with service account."""
    import ee

    sa_key_path = os.environ.get("GEE_SERVICE_ACCOUNT_KEY")
    if not sa_key_path or not Path(sa_key_path).exists():
        print("ERROR: GEE_SERVICE_ACCOUNT_KEY not set or file not found.")
        return False

    with open(sa_key_path) as f:
        key_data = json.load(f)

    credentials = ee.ServiceAccountCredentials(key_data["client_email"], sa_key_path)
    ee.Initialize(credentials, project=key_data["project_id"])
    print("GEE initialized.")
    return True


def get_subsampled_cells():
    """Get the 40K cell IDs used in training data."""
    train_path = DATA_DIR / "train.parquet"
    if train_path.exists():
        train = pd.read_parquet(train_path, columns=["cell_id"])
        cell_ids = set(train["cell_id"].unique())
        print(f"Subsampled cells from training data: {len(cell_ids)}")
        return cell_ids
    return None


def iso_week_dates(year, week):
    """Return (start_date, end_date) for an ISO week as strings YYYY-MM-DD.
    start = Monday, end = following Monday (exclusive for GEE filterDate)."""
    monday = datetime.fromisocalendar(year, week, 1)
    next_monday = monday + timedelta(days=7)
    return monday.strftime("%Y-%m-%d"), next_monday.strftime("%Y-%m-%d")


def get_weeks_for_year(year):
    """Return list of valid ISO week numbers for a year."""
    # ISO 8601: most years have 52 weeks, some have 53
    dec_28 = datetime(year, 12, 28)
    max_week = dec_28.isocalendar()[1]
    return list(range(1, max_week + 1))


def _run_with_timeout(fn, timeout_sec):
    """Run fn() in a thread with a hard timeout. Returns result or raises FuturesTimeout."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        return future.result(timeout=timeout_sec)


def download_week(grid_df, roi, year, week):
    """Download NDVI + LSWI for one ISO week. Returns (ndvi_arr, lswi_arr, n_images)."""
    import ee

    start_str, end_str = iso_week_dates(year, week)

    # Sentinel-2 SR, cloud-filtered
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(roi)
          .filterDate(start_str, end_str)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

    # Size check with 90s timeout
    try:
        n_images = _run_with_timeout(lambda: s2.size().getInfo(), 90)
    except (FuturesTimeout, Exception) as e:
        print(f"size check timeout/error: {e}")
        return None, None, -1

    if n_images == 0:
        return None, None, 0

    # Compute NDVI and LSWI per image, then take weekly median
    def add_indices(img):
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        lswi = img.normalizedDifference(["B8A", "B11"]).rename("lswi")
        return img.addBands(ndvi).addBands(lswi)

    composite = s2.map(add_indices).select(["ndvi", "lswi"]).median().clip(roi)

    # Sample at grid centroids in batches
    n_cells = len(grid_df)
    ndvi_values = np.full(n_cells, np.nan)
    lswi_values = np.full(n_cells, np.nan)

    for batch_start in range(0, n_cells, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, n_cells)
        batch = grid_df.iloc[batch_start:batch_end]

        coords = list(zip(batch["lon"].values.tolist(), batch["lat"].values.tolist()))
        points = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point(c)) for c in coords
        ])

        def _sample():
            return composite.sampleRegions(
                collection=points, scale=1000, geometries=False
            ).getInfo()

        retries = 3
        for attempt in range(retries):
            try:
                sampled = _run_with_timeout(_sample, 120)

                features = sampled.get("features", [])
                for i, feat in enumerate(features):
                    props = feat.get("properties", {})
                    ndvi_val = props.get("ndvi")
                    lswi_val = props.get("lswi")
                    if ndvi_val is not None:
                        ndvi_values[batch_start + i] = ndvi_val
                    if lswi_val is not None:
                        lswi_values[batch_start + i] = lswi_val
                break  # success
            except FuturesTimeout:
                if attempt < retries - 1:
                    wait = 15 * (attempt + 1)
                    print(f"\n    Timeout, retry ({attempt+1}/{retries}). Wait {wait}s...", flush=True)
                    time.sleep(wait)
                else:
                    print(f"\n    Batch TIMED OUT after {retries} attempts, skipping", flush=True)
            except Exception as e:
                if attempt < retries - 1:
                    wait = 10 * (attempt + 1)
                    print(f"\n    Batch retry ({attempt+1}/{retries}): {e}. Wait {wait}s...", flush=True)
                    time.sleep(wait)
                else:
                    print(f"\n    Batch FAILED after {retries} attempts: {e}", flush=True)

    return ndvi_values, lswi_values, n_images


def download_all(year_start=None, year_end=None):
    """Download weekly NDVI + LSWI. Accepts optional year range for parallel runs."""
    import ee

    year_start = year_start or YEAR_START
    year_end = year_end or YEAR_END

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not init_gee():
        return

    # Load grid
    grid_df = pd.read_parquet(GRID_DIR / "karnataka_grid.parquet")
    print(f"Full grid: {len(grid_df)} cells")

    # Filter to subsampled cells
    sub_cells = get_subsampled_cells()
    if sub_cells:
        grid_df = grid_df[grid_df["cell_id"].isin(sub_cells)].reset_index(drop=True)
        print(f"Filtered to subsampled: {len(grid_df)} cells")

    west, south, east, north = BBOX
    roi = ee.Geometry.Rectangle([west, south, east, north])

    # Count total weeks and existing cache
    total_weeks = 0
    cached_weeks = 0
    for year in range(year_start, year_end + 1):
        for week in get_weeks_for_year(year):
            total_weeks += 1
            cache_file = CACHE_DIR / f"ndvi_lswi_{year}_W{week:02d}.parquet"
            if cache_file.exists():
                cached_weeks += 1

    print(f"\nYears: {year_start}-{year_end}, weeks: {total_weeks}, cached: {cached_weeks}, remaining: {total_weeks - cached_weeks}")
    print("=" * 60)

    downloaded = 0
    skipped = 0
    empty = 0

    for year in range(year_start, year_end + 1):
        weeks = get_weeks_for_year(year)
        print(f"\n--- {year} ({len(weeks)} weeks) ---")

        for week in weeks:
            cache_file = CACHE_DIR / f"ndvi_lswi_{year}_W{week:02d}.parquet"

            if cache_file.exists():
                skipped += 1
                continue

            start_str, end_str = iso_week_dates(year, week)
            print(f"  {year}-W{week:02d} ({start_str}): ", end="", flush=True)

            ndvi_arr, lswi_arr, n_images = download_week(grid_df, roi, year, week)

            if n_images == -1:
                print(f"TIMEOUT (skipped, will retry next run)")
                continue

            if n_images == 0:
                # Save empty file so we don't retry
                result = pd.DataFrame({
                    "cell_id": grid_df["cell_id"].values,
                    "ndvi": np.nan,
                    "lswi": np.nan,
                    "year": year,
                    "week": week,
                })
                result.to_parquet(cache_file, index=False)
                print(f"0 images (cloud/gap)")
                empty += 1
                continue

            ndvi_valid = (~np.isnan(ndvi_arr)).sum()
            lswi_valid = (~np.isnan(lswi_arr)).sum()

            result = pd.DataFrame({
                "cell_id": grid_df["cell_id"].values,
                "ndvi": ndvi_arr,
                "lswi": lswi_arr,
                "year": year,
                "week": week,
            })
            result.to_parquet(cache_file, index=False)
            downloaded += 1

            print(f"{n_images} imgs → NDVI {ndvi_valid}/{len(grid_df)}, LSWI {lswi_valid}/{len(grid_df)}")

            # Rate limit: be gentle with GEE
            time.sleep(1)

    print(f"\n{'=' * 60}")
    print(f"DONE. Downloaded: {downloaded}, Skipped (cached): {skipped}, Empty: {empty}")
    print(f"Output: {CACHE_DIR}/")


if __name__ == "__main__":
    print("=" * 60)
    print("WEEKLY NDVI + LSWI — SENTINEL-2 (GEE)")
    print("=" * 60)

    # Accept: python download_ndvi_weekly.py [year_start] [year_end]
    year_start = int(sys.argv[1]) if len(sys.argv) > 1 else None
    year_end = int(sys.argv[2]) if len(sys.argv) > 2 else year_start
    download_all(year_start, year_end)
