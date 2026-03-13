#!/usr/bin/env python3
"""
Download Sentinel-2 NDVI via Google Earth Engine for fire prediction grid.

Computes monthly median NDVI composites at grid cell centroids.
Only processes the 40K subsampled cells used in training.

Usage: python download_ndvi.py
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

CACHE_DIR = Path("cache/ndvi")
S3_BUCKET = "en-geodata-lake-01"
S3_PREFIX = "fire/raw/ndvi"


def push_to_s3(local_path, s3_key):
    """Upload file to S3 data lake if boto3 is available."""
    if not S3_ENABLED:
        return
    try:
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.head_object(Bucket=S3_BUCKET, Key=s3_key)
    except Exception:
        try:
            s3 = boto3.client("s3", region_name="us-east-1")
            s3.upload_file(str(local_path), S3_BUCKET, s3_key)
            print(f"    → S3: {s3_key}")
        except Exception as e:
            print(f"    → S3 upload failed: {e}")
GRID_DIR = Path("grid")
DATA_DIR = Path("data")
BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north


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


def download_ndvi():
    """Download monthly NDVI for grid cells."""
    import ee

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not init_gee():
        return

    # Load grid
    grid_df = pd.read_parquet(GRID_DIR / "karnataka_grid.parquet")
    print(f"Full grid: {len(grid_df)} cells")

    # Filter to subsampled cells if available
    sub_cells = get_subsampled_cells()
    if sub_cells:
        grid_df = grid_df[grid_df["cell_id"].isin(sub_cells)].reset_index(drop=True)
        print(f"Filtered to subsampled: {len(grid_df)} cells")

    west, south, east, north = BBOX
    roi = ee.Geometry.Rectangle([west, south, east, north])

    # Process month by month
    for year in range(2020, 2026):
        for month in range(1, 13):
            cache_file = CACHE_DIR / f"ndvi_{year}_{month:02d}.parquet"
            if cache_file.exists():
                df = pd.read_parquet(cache_file)
                valid = (~df["ndvi_mean"].isna()).sum()
                print(f"  {year}-{month:02d}: cached ({valid}/{len(df)} valid)")
                continue

            print(f"  {year}-{month:02d}: computing...", end=" ", flush=True)

            start = f"{year}-{month:02d}-01"
            if month == 12:
                end = f"{year + 1}-01-01"
            else:
                end = f"{year}-{month + 1:02d}-01"

            # Sentinel-2 SR composite
            s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(roi)
                  .filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

            n_images = s2.size().getInfo()
            if n_images == 0:
                print("no images — skip")
                continue

            # NDVI = (B8 - B4) / (B8 + B4)
            def add_ndvi(img):
                ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
                return img.addBands(ndvi)

            ndvi_composite = s2.map(add_ndvi).select("ndvi").median().clip(roi)

            # Sample at grid centroids in batches
            batch_size = 5000
            ndvi_values = np.full(len(grid_df), np.nan)
            n_batches = (len(grid_df) + batch_size - 1) // batch_size

            for batch_idx, batch_start in enumerate(range(0, len(grid_df), batch_size)):
                batch_end = min(batch_start + batch_size, len(grid_df))
                batch = grid_df.iloc[batch_start:batch_end]

                # Build point features using coordinates list (faster than iterrows)
                coords = list(zip(batch["lon"].values.tolist(), batch["lat"].values.tolist()))
                points = ee.FeatureCollection([
                    ee.Feature(ee.Geometry.Point(c)) for c in coords
                ])

                try:
                    sampled = ndvi_composite.sampleRegions(
                        collection=points,
                        scale=1000,
                        geometries=False
                    ).getInfo()

                    features = sampled.get("features", [])
                    for i, feat in enumerate(features):
                        val = feat.get("properties", {}).get("ndvi")
                        if val is not None:
                            ndvi_values[batch_start + i] = val
                except Exception as e:
                    print(f"\n    Batch {batch_idx+1}/{n_batches} failed: {e}")

            # Save
            result = pd.DataFrame({
                "cell_id": grid_df["cell_id"].values,
                "ndvi_mean": ndvi_values,
                "year": year,
                "month": month,
            })
            result.to_parquet(cache_file, index=False)
            valid = (~np.isnan(ndvi_values)).sum()
            print(f"{n_images} images → {valid}/{len(grid_df)} cells")
            push_to_s3(cache_file, f"{S3_PREFIX}/{cache_file.name}")

    print("\nNDVI download complete.")


if __name__ == "__main__":
    print("=" * 60)
    print("SENTINEL-2 NDVI FOR KARNATAKA (GEE)")
    print("=" * 60)
    download_ndvi()
