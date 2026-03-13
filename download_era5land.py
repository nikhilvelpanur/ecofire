#!/usr/bin/env python3
"""
Download ERA5-Land (9km) weather data for Karnataka via CDS API.

Replaces ERA5 (~30km) with ERA5-Land (~9km) — 3x spatial resolution.
Same variables as existing ERA5 pipeline PLUS soil moisture (4 layers),
soil temperature, and leaf area index.

Usage: python download_era5land.py
"""

import os
import zipfile
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import boto3
    S3_ENABLED = True
except ImportError:
    S3_ENABLED = False

CACHE_DIR = Path("cache/era5land")
S3_BUCKET = "en-geodata-lake-01"
S3_PREFIX = "fire/raw/era5land"
BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north


def push_to_s3(local_path, s3_key):
    if not S3_ENABLED:
        return
    try:
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.upload_file(str(local_path), S3_BUCKET, s3_key)
        print(f"    → S3: {s3_key}")
    except Exception as e:
        print(f"    → S3 failed: {e}")


def download_era5land():
    """Download ERA5-Land monthly files via CDS API."""
    import cdsapi

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        client = cdsapi.Client()
    except Exception as e:
        print(f"ERROR: CDS API not configured. {e}")
        print("Register at https://cds.climate.copernicus.eu/")
        return

    west, south, east, north = BBOX
    area = [north, west, south, east]  # CDS format: N, W, S, E

    # Same variables as ERA5 + new ones from ERA5-Land
    variables = [
        # Original ERA5 variables (same names work for ERA5-Land)
        "2m_temperature",
        "2m_dewpoint_temperature",
        "total_precipitation",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        # NEW: Soil moisture at 4 depths (7cm, 28cm, 100cm, 289cm)
        "volumetric_soil_water_layer_1",
        "volumetric_soil_water_layer_2",
        "volumetric_soil_water_layer_3",
        "volumetric_soil_water_layer_4",
        # NEW: Soil temperature
        "soil_temperature_level_1",
        # NEW: Leaf area index
        "leaf_area_index_high_vegetation",
        "leaf_area_index_low_vegetation",
    ]

    for year in range(2020, 2026):
        for month in range(1, 13):
            # Skip future months
            if year == 2025 and month > 12:
                continue

            extract_dir = CACHE_DIR / f"era5land_{year}_{month:02d}"
            zip_file = CACHE_DIR / f"era5land_{year}_{month:02d}.zip"

            # Already extracted?
            if extract_dir.exists() and any(extract_dir.glob("*.nc")):
                print(f"  {year}-{month:02d}: cached")
                continue

            # Zip exists but not extracted?
            if zip_file.exists():
                print(f"  {year}-{month:02d}: extracting zip...")
                extract_dir.mkdir(exist_ok=True)
                with zipfile.ZipFile(zip_file) as zf:
                    zf.extractall(extract_dir)
                continue

            download_path = CACHE_DIR / f"era5land_{year}_{month:02d}_download"
            print(f"  {year}-{month:02d}: requesting...", end=" ", flush=True)

            days = [f"{d:02d}" for d in range(1, 32)]
            # 6-hourly like ERA5 (ERA5-Land supports hourly but 6h is enough)
            hours = ["00:00", "06:00", "12:00", "18:00"]

            try:
                client.retrieve(
                    "reanalysis-era5-land",
                    {
                        "variable": variables,
                        "year": str(year),
                        "month": f"{month:02d}",
                        "day": days,
                        "time": hours,
                        "area": area,
                        "data_format": "netcdf",
                    },
                    str(download_path),
                )

                # CDS v2 may return zip
                if zipfile.is_zipfile(download_path):
                    extract_dir.mkdir(exist_ok=True)
                    with zipfile.ZipFile(download_path) as zf:
                        zf.extractall(extract_dir)
                    os.rename(download_path, zip_file)
                    size_mb = zip_file.stat().st_size / 1024 / 1024
                    print(f"done ({size_mb:.1f} MB)")
                    push_to_s3(zip_file, f"{S3_PREFIX}/{zip_file.name}")
                else:
                    extract_dir.mkdir(exist_ok=True)
                    os.rename(download_path, extract_dir / "data.nc")
                    size_mb = (extract_dir / "data.nc").stat().st_size / 1024 / 1024
                    print(f"done ({size_mb:.1f} MB)")

            except Exception as e:
                print(f"failed: {e}")
                if download_path.exists():
                    download_path.unlink()


if __name__ == "__main__":
    print("=" * 60)
    print("ERA5-LAND (9km) DOWNLOAD FOR KARNATAKA")
    print("=" * 60)
    print(f"Dataset: reanalysis-era5-land")
    print(f"Resolution: ~9km (vs ERA5 ~30km)")
    print(f"BBOX: {BBOX}")
    print(f"Period: 2020-2025 (72 months)")
    print(f"Variables: weather + soil moisture (4 layers) + LAI")
    print("=" * 60)
    download_era5land()
    print("\nDone.")
