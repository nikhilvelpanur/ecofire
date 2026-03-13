#!/usr/bin/env python3
"""
Batch download FIRMS fire data in 5-day chunks.
FIRMS API: /api/area/csv/{KEY}/{SOURCE}/{AREA}/{DAYS}/{DATE}

Usage:
    python download_firms_batch.py                  # Download 2020-2026
    python download_firms_batch.py --year 2024      # Single year
    python download_firms_batch.py --recent          # Last 5 days NRT
"""

import os
import sys
import time
import argparse
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

try:
    import boto3
    S3_ENABLED = True
except ImportError:
    S3_ENABLED = False

MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "923f42b824dd3bed03d33c29d440d07c")
AREA = "73.8,11.3,78.7,18.6"  # Karnataka bbox (west,south,east,north)
CACHE_DIR = Path("cache/firms")
BATCH_DAYS = 5  # FIRMS API max
SOURCE = "VIIRS_SNPP_SP"  # Standard Product for historical data

# S3 data lake
S3_BUCKET = "en-geodata-lake-01"
S3_PREFIX = "fire/raw/firms"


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


def download_batch(start_date, days, source=SOURCE):
    """Download one 5-day batch from FIRMS API."""
    date_str = start_date.strftime("%Y-%m-%d")
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/{source}/{AREA}/{days}/{date_str}"

    resp = requests.get(url, timeout=120)
    if resp.status_code == 200 and "latitude" in resp.text[:100]:
        df = pd.read_csv(StringIO(resp.text))
        return df
    elif resp.status_code == 200:
        return pd.DataFrame()  # empty
    else:
        raise Exception(f"HTTP {resp.status_code}: {resp.text[:200]}")


def download_year(year):
    """Download a full year in 5-day batches."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Check if year already fully downloaded
    year_file = CACHE_DIR / f"viirs_karnataka_{year}.csv"
    if year_file.exists() and year_file.stat().st_size > 100:
        df = pd.read_csv(year_file)
        print(f"  {year}: cached ({len(df):,} fires)")
        return df

    start = datetime(year, 1, 1)
    end = datetime(year + 1, 1, 1) if year < 2026 else datetime(2026, 3, 11)

    all_data = []
    total = 0
    current = start
    batches = 0
    errors = 0

    print(f"  {year}: downloading in 5-day batches...", flush=True)

    while current < end:
        days = min(BATCH_DAYS, (end - current).days)
        if days <= 0:
            break

        # Per-batch cache
        batch_file = CACHE_DIR / f"batch_{current.strftime('%Y%m%d')}_{days}d.csv"
        if batch_file.exists() and batch_file.stat().st_size > 0:
            df = pd.read_csv(batch_file)
            if len(df) > 0:
                all_data.append(df)
                total += len(df)
            current += timedelta(days=days)
            batches += 1
            continue

        try:
            df = download_batch(current, days)
            if len(df) > 0:
                df.to_csv(batch_file, index=False)
                all_data.append(df)
                total += len(df)
            else:
                # Save empty marker
                batch_file.touch()

            if batches % 10 == 0 and batches > 0:
                print(f"    {current.date()}: {total:,} fires so far ({batches} batches)")

        except Exception as e:
            print(f"    {current.date()}: ERROR {e}")
            errors += 1
            if errors > 5:
                print(f"    Too many errors, stopping year {year}")
                break

        batches += 1
        current += timedelta(days=days)
        time.sleep(0.5)  # rate limiting

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined.to_csv(year_file, index=False)
        print(f"  {year}: {len(combined):,} fires ({batches} batches, {errors} errors)")
        push_to_s3(year_file, f"{S3_PREFIX}/{year_file.name}")
        return combined
    else:
        print(f"  {year}: 0 fires ({batches} batches, {errors} errors)")
        return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Download FIRMS fire data")
    parser.add_argument("--year", type=int, help="Download specific year")
    parser.add_argument("--recent", action="store_true", help="Last 5 days NRT")
    args = parser.parse_args()

    if args.recent:
        print("Downloading last 5 days NRT...")
        df = download_batch(datetime.now(), 5, source="VIIRS_SNPP_NRT")
        if len(df) > 0:
            out = CACHE_DIR / "viirs_karnataka_recent.csv"
            df.to_csv(out, index=False)
            print(f"  {len(df):,} fires saved to {out}")
            push_to_s3(out, f"{S3_PREFIX}/viirs_karnataka_recent.csv")
        return

    years = [args.year] if args.year else list(range(2020, 2027))
    all_fires = []

    print(f"Downloading FIRMS data for years: {years}")
    print(f"API: {SOURCE}, Area: Karnataka ({AREA})")
    print()

    for year in years:
        df = download_year(year)
        if len(df) > 0:
            all_fires.append(df)

    if all_fires:
        combined = pd.concat(all_fires, ignore_index=True)
        combined_file = CACHE_DIR / "viirs_karnataka_all.csv"
        combined.to_csv(combined_file, index=False)
        push_to_s3(combined_file, f"{S3_PREFIX}/viirs_karnataka_all.csv")

        combined["acq_date"] = pd.to_datetime(combined["acq_date"])
        yearly = combined.groupby(combined["acq_date"].dt.year).size()

        print(f"\n{'='*60}")
        print(f"TOTAL: {len(combined):,} fires")
        print(f"Date range: {combined['acq_date'].min().date()} to {combined['acq_date'].max().date()}")
        print(f"\nFires per year:")
        for yr, count in yearly.items():
            print(f"  {yr}: {count:,}")
    else:
        print("\nNo data downloaded.")


if __name__ == "__main__":
    main()
