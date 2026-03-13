#!/usr/bin/env python3
"""
Download SMAP Enhanced L3 soil moisture via Google Earth Engine.

SMAP provides daily surface soil moisture at 9km resolution.
This is the #1 proxy for dead fuel moisture content — the primary
physical driver of fire ignition probability.

Collection: NASA/SMAP/SPL3SMP_E/006
Resolution: 9km (native), sampled at 1km grid centroids
Variables: soil_moisture_am (6AM ascending pass, better quality)

Usage: python download_smap.py
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import boto3
    S3_ENABLED = True
except ImportError:
    S3_ENABLED = False

CACHE_DIR = Path("cache/smap")
GRID_DIR = Path("grid")
DATA_DIR = Path("data")
S3_BUCKET = "en-geodata-lake-01"
S3_PREFIX = "fire/raw/smap"
BBOX = (73.8, 11.3, 78.7, 18.6)


def push_to_s3(local_path, s3_key):
    if not S3_ENABLED:
        return
    try:
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.upload_file(str(local_path), S3_BUCKET, s3_key)
        print(f"    → S3: {s3_key}")
    except Exception as e:
        print(f"    → S3 failed: {e}")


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


def download_smap():
    """Download monthly SMAP soil moisture aggregated from daily data."""
    import ee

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

    # SMAP Enhanced L3 — daily, 9km
    smap_collection = "NASA/SMAP/SPL3SMP_E/006"

    for year in range(2020, 2026):
        for month in range(1, 13):
            cache_file = CACHE_DIR / f"smap_{year}_{month:02d}.parquet"
            if cache_file.exists():
                df = pd.read_parquet(cache_file)
                valid = (~df["soil_moisture_mean"].isna()).sum()
                print(f"  {year}-{month:02d}: cached ({valid}/{len(df)} valid)")
                continue

            print(f"  {year}-{month:02d}: computing...", end=" ", flush=True)

            start = f"{year}-{month:02d}-01"
            if month == 12:
                end = f"{year + 1}-01-01"
            else:
                end = f"{year}-{month + 1:02d}-01"

            # Get SMAP collection for this month
            smap = (ee.ImageCollection(smap_collection)
                    .filterBounds(roi)
                    .filterDate(start, end)
                    .select("soil_moisture_am"))

            n_images = smap.size().getInfo()
            if n_images == 0:
                print("no images — skip")
                # Save empty file so we don't re-try
                result = pd.DataFrame({
                    "cell_id": grid_df["cell_id"].values,
                    "soil_moisture_mean": np.full(len(grid_df), np.nan),
                    "soil_moisture_min": np.full(len(grid_df), np.nan),
                    "year": year,
                    "month": month,
                })
                result.to_parquet(cache_file, index=False)
                continue

            # Monthly mean and min
            sm_mean = smap.mean().clip(roi)
            sm_min = smap.min().clip(roi)

            # Sample at grid centroids in batches
            batch_size = 5000
            sm_mean_vals = np.full(len(grid_df), np.nan)
            sm_min_vals = np.full(len(grid_df), np.nan)

            # Stack mean and min into a single image for one API call
            stacked = sm_mean.rename("sm_mean").addBands(sm_min.rename("sm_min"))

            for batch_start in range(0, len(grid_df), batch_size):
                batch_end = min(batch_start + batch_size, len(grid_df))
                batch = grid_df.iloc[batch_start:batch_end]

                coords = list(zip(batch["lon"].values.tolist(), batch["lat"].values.tolist()))
                points = ee.FeatureCollection([
                    ee.Feature(ee.Geometry.Point(c)) for c in coords
                ])

                try:
                    sampled = stacked.sampleRegions(
                        collection=points,
                        scale=9000,  # 9km native SMAP resolution
                        geometries=False
                    ).getInfo()

                    features = sampled.get("features", [])
                    for i, feat in enumerate(features):
                        props = feat.get("properties", {})
                        mean_val = props.get("sm_mean")
                        min_val = props.get("sm_min")
                        if mean_val is not None:
                            sm_mean_vals[batch_start + i] = mean_val
                        if min_val is not None:
                            sm_min_vals[batch_start + i] = min_val
                except Exception as e:
                    print(f"\n    Batch failed: {e}")

            # Save
            result = pd.DataFrame({
                "cell_id": grid_df["cell_id"].values,
                "soil_moisture_mean": sm_mean_vals,
                "soil_moisture_min": sm_min_vals,
                "year": year,
                "month": month,
            })
            result.to_parquet(cache_file, index=False)
            valid = (~np.isnan(sm_mean_vals)).sum()
            print(f"{n_images} images → {valid}/{len(grid_df)} cells")
            push_to_s3(cache_file, f"{S3_PREFIX}/{cache_file.name}")

    print("\nSMAP download complete.")


if __name__ == "__main__":
    print("=" * 60)
    print("SMAP SOIL MOISTURE FOR KARNATAKA (GEE)")
    print("=" * 60)
    print(f"Collection: NASA/SMAP/SPL3SMP_E/006")
    print(f"Resolution: 9km native, sampled at grid centroids")
    print(f"Variable: soil_moisture_am (ascending pass)")
    print(f"Period: 2020-2025")
    print("=" * 60)
    download_smap()
