#!/usr/bin/env python3
"""
Download Copernicus CEMS Fire Danger Indices for Karnataka.

The Canadian FWI system provides expert-designed fire danger features:
- FFMC (Fine Fuel Moisture Code) — moisture of litter/fine fuels, updates daily
- DMC (Duff Moisture Code) — moderate organic layer drying, ~12 day lag
- DC (Drought Code) — deep duff/soil drought, ~52 day lag
- ISI (Initial Spread Index) — wind + FFMC → fire spread rate
- BUI (Build Up Index) — DMC + DC → fuel available for combustion
- FWI (Fire Weather Index) — overall fire danger rating

These encode decades of fire science into composite features.

Dataset: cems-fire-historical-v1
Resolution: ~8km
API: CEMS Early Warning Data Store (EWDS) — https://ewds.climate.copernicus.eu/api
Note: Migrated from old CDS (Sep 2024). Requires ECMWF account + EWDS token.

Usage: python download_fwi.py
"""

import os
import zipfile
import numpy as np
from pathlib import Path

try:
    import boto3
    S3_ENABLED = True
except ImportError:
    S3_ENABLED = False

CACHE_DIR = Path("cache/fwi")
S3_BUCKET = "en-geodata-lake-01"
S3_PREFIX = "fire/raw/fwi"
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


def download_fwi():
    """Download CEMS fire danger indices via CDS API."""
    import cdsapi

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # CEMS fire datasets moved to EWDS (Sep 2024). Old CDS URL returns 404.
    # Requires ECMWF account + EWDS personal access token.
    # Set in ~/.cdsapirc:
    #   url: https://ewds.climate.copernicus.eu/api
    #   key: <YOUR-EWDS-TOKEN>
    # Or pass CDSAPI_URL / CDSAPI_KEY env vars.
    ewds_url = os.environ.get("CDSAPI_URL", "https://ewds.climate.copernicus.eu/api")
    ewds_key = os.environ.get("CDSAPI_KEY", None)

    try:
        kwargs = {"url": ewds_url}
        if ewds_key:
            kwargs["key"] = ewds_key
        client = cdsapi.Client(**kwargs)
    except Exception as e:
        print(f"ERROR: EWDS API not configured. {e}")
        print("  Register at https://ewds.climate.copernicus.eu/ and update ~/.cdsapirc")
        return

    west, south, east, north = BBOX
    area = [north, west, south, east]  # CDS: N, W, S, E

    variables = [
        "fire_weather_index",
        "fine_fuel_moisture_code",
        "duff_moisture_code",
        "drought_code",
        "initial_fire_spread_index",
        "build_up_index",
    ]

    for year in range(2020, 2026):
        for month in range(1, 13):
            extract_dir = CACHE_DIR / f"fwi_{year}_{month:02d}"
            zip_file = CACHE_DIR / f"fwi_{year}_{month:02d}.zip"

            # Already extracted?
            if extract_dir.exists() and (any(extract_dir.glob("*.nc")) or any(extract_dir.glob("*.grib"))):
                print(f"  {year}-{month:02d}: cached")
                continue

            # Zip exists?
            if zip_file.exists():
                print(f"  {year}-{month:02d}: extracting zip...")
                extract_dir.mkdir(exist_ok=True)
                with zipfile.ZipFile(zip_file) as zf:
                    zf.extractall(extract_dir)
                continue

            download_path = CACHE_DIR / f"fwi_{year}_{month:02d}_download"
            print(f"  {year}-{month:02d}: requesting...", end=" ", flush=True)

            days = [f"{d:02d}" for d in range(1, 32)]

            try:
                # MARS backend doesn't support area subsetting for this dataset.
                # Download global, crop to Karnataka in processing step.
                client.retrieve(
                    "cems-fire-historical-v1",
                    {
                        "product_type": "reanalysis",
                        "system_version": "4_1",
                        "dataset_type": "consolidated_dataset",
                        "variable": variables,
                        "year": str(year),
                        "month": f"{month:02d}",
                        "day": days,
                        "grid": "0.25/0.25",
                        "area_group": "global",
                        "data_format": "grib",
                    },
                    str(download_path),
                )

                size_mb = download_path.stat().st_size / 1024 / 1024
                extract_dir.mkdir(exist_ok=True)
                if zipfile.is_zipfile(download_path):
                    with zipfile.ZipFile(download_path) as zf:
                        zf.extractall(extract_dir)
                    os.rename(download_path, zip_file)
                    push_to_s3(zip_file, f"{S3_PREFIX}/{zip_file.name}")
                else:
                    # GRIB or NC file
                    ext = "grib" if size_mb < 50 else "nc"
                    os.rename(download_path, extract_dir / f"data.{ext}")
                print(f"done ({size_mb:.1f} MB)")

            except Exception as e:
                print(f"failed: {e}")
                if download_path.exists():
                    download_path.unlink()


if __name__ == "__main__":
    print("=" * 60)
    print("COPERNICUS CEMS FIRE DANGER INDICES (FWI)")
    print("=" * 60)
    print(f"Dataset: cems-fire-historical-v1")
    print(f"Resolution: ~8km")
    print(f"Variables: FWI, FFMC, DMC, DC, ISI, BUI")
    print(f"Period: 2020-2025 (72 months)")
    print("=" * 60)
    download_fwi()
    print("\nDone.")
