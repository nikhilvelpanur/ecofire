#!/usr/bin/env python3
"""
Ecological Fire Prediction — Data Pipeline & Evaluation
========================================================
Fixed infrastructure for the autoresearch pattern.
Downloads, joins, and serves geospatial training data.
Defines the evaluation function. NEVER edited by the agent.

Usage:
    python prepare.py                    # Full pipeline
    python prepare.py --step grid        # Build grid only
    python prepare.py --step download    # Download all sources
    python prepare.py --step firms       # Download FIRMS only
    python prepare.py --step era5        # Download ERA5 only
    python prepare.py --step ndvi        # Download NDVI via GEE
    python prepare.py --step join        # Join into training table
    python prepare.py --step baselines   # Run baselines
    python prepare.py --step stats       # Show dataset stats
"""

import os
import sys
import time
import json
import math
import hashlib
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# CONSTANTS — Fixed, never modified
# =============================================================================

# Pilot region: Karnataka, India
PILOT_NAME = "Karnataka"
# Bounding box (west, south, east, north) with small buffer
BBOX = (73.8, 11.3, 78.7, 18.6)

# Grid resolution: ~1km at Karnataka's latitude (~12-16°N)
# 1km ≈ 0.009 degrees latitude, ~0.0095 degrees longitude at 14°N
GRID_RES_LAT = 0.009
GRID_RES_LON = 0.0095

# Temporal settings
TRAIN_START = "2020-01-01"
TRAIN_END = "2024-12-31"
VAL_START = "2025-01-01"
VAL_END = "2025-06-30"
TEST_START = "2025-07-01"
TEST_END = "2025-12-31"
TEMPORAL_RES = "W"  # Weekly

# Evaluation
K = 50  # Precision@K, Recall@K
TIME_BUDGET = 300  # 5 minutes training (autoresearch standard)

# Paths
BASE_DIR = Path(__file__).parent
CACHE_DIR = Path(os.environ.get("ECOFIRE_CACHE", str(BASE_DIR / "cache")))
GRID_DIR = BASE_DIR / "grid"
DATA_DIR = BASE_DIR / "data"
BASELINES_DIR = BASE_DIR / "baselines"

# Minimum forest fraction to include a cell
MIN_FOREST_FRACTION = 0.2

# =============================================================================
# FEATURE SCHEMA — What the model sees
# =============================================================================

# Static features (from grid construction)
STATIC_FEATURES = [
    "lat", "lon",
    "elevation_m", "slope_deg",
    "forest_fraction",
    "dist_to_settlement_km",
]

# Dynamic features (per cell-week)
DYNAMIC_FEATURES = [
    # NDVI
    "ndvi_mean",
    "ndvi_diff_4w",       # 4-week NDVI change (drying rate)
    # Weather (ERA5)
    "temp_max_c",
    "temp_mean_c",
    "rh_mean",            # relative humidity %
    "precip_sum_mm",
    "wind_speed_mean",
    "vpd_mean",           # vapor pressure deficit
    "days_no_rain",       # consecutive dry days in this week
    "precip_cumul_30d",   # rolling 30-day precipitation
]

# Temporal features (derived)
TEMPORAL_FEATURES = [
    "week_sin", "week_cos",  # cyclical week-of-year encoding
    "fire_history_1yr",      # fire count in same cell, past 52 weeks
]

FEATURE_NAMES = STATIC_FEATURES + DYNAMIC_FEATURES + TEMPORAL_FEATURES
NUM_FEATURES = len(FEATURE_NAMES)


# =============================================================================
# GRID CONSTRUCTION
# =============================================================================

def build_grid():
    """Build 1km x 1km grid over Karnataka forest areas."""
    print("=" * 60)
    print("BUILDING GRID")
    print("=" * 60)

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    grid_path = GRID_DIR / "karnataka_grid.parquet"

    if grid_path.exists():
        print(f"Grid already exists: {grid_path}")
        df = pd.read_parquet(grid_path)
        print(f"  {len(df)} cells")
        return df

    west, south, east, north = BBOX

    # Generate grid centroids
    lats = np.arange(south + GRID_RES_LAT / 2, north, GRID_RES_LAT)
    lons = np.arange(west + GRID_RES_LON / 2, east, GRID_RES_LON)
    print(f"Grid dimensions: {len(lats)} rows x {len(lons)} cols = {len(lats)*len(lons)} cells")

    # Create all cell centroids
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    cells = pd.DataFrame({
        "lat": lat_grid.ravel(),
        "lon": lon_grid.ravel(),
    })
    cells["cell_id"] = np.arange(len(cells))

    # For now, create grid with placeholder static features
    # These get populated when SRTM/WorldCover/Census data is downloaded
    cells["elevation_m"] = 600.0  # Karnataka average, placeholder
    cells["slope_deg"] = 5.0      # placeholder
    cells["forest_fraction"] = 0.5  # placeholder — will filter after WorldCover
    cells["dist_to_settlement_km"] = 5.0  # placeholder

    # Try to load WorldCover for forest masking
    lulc_path = CACHE_DIR / "lulc" / "karnataka_forest_mask.npy"
    if lulc_path.exists():
        print("Loading forest mask from WorldCover...")
        forest_mask = np.load(lulc_path)
        if len(forest_mask) == len(cells):
            cells["forest_fraction"] = forest_mask
            cells = cells[cells["forest_fraction"] >= MIN_FOREST_FRACTION].reset_index(drop=True)
            cells["cell_id"] = np.arange(len(cells))
            print(f"  After forest filter: {len(cells)} cells")

    # Try to load SRTM elevation
    srtm_path = CACHE_DIR / "srtm" / "karnataka_elevation.npy"
    if srtm_path.exists():
        print("Loading elevation from SRTM...")
        elev_data = np.load(srtm_path, allow_pickle=True).item()
        if "elevation" in elev_data and len(elev_data["elevation"]) == len(cells):
            cells["elevation_m"] = elev_data["elevation"]
            cells["slope_deg"] = elev_data["slope"]

    print(f"Final grid: {len(cells)} cells")
    cells.to_parquet(grid_path, index=False)
    print(f"Saved to {grid_path}")
    return cells


# =============================================================================
# FIRMS DOWNLOAD (Labels)
# =============================================================================

def download_firms():
    """Download FIRMS VIIRS fire data for Karnataka."""
    import requests

    print("=" * 60)
    print("DOWNLOADING FIRMS DATA")
    print("=" * 60)

    firms_dir = CACHE_DIR / "firms"
    firms_dir.mkdir(parents=True, exist_ok=True)

    map_key = os.environ.get("FIRMS_MAP_KEY")
    if not map_key:
        print("ERROR: FIRMS_MAP_KEY not set. Register at https://firms.modaps.eosdis.nasa.gov/api/")
        print("Then: export FIRMS_MAP_KEY=your_key_here")
        return None

    west, south, east, north = BBOX
    all_fires = []

    # FIRMS API: area query, max 10 days per request for VIIRS
    # For historical data, use the archive CSV download
    # For recent data (last 60 days), use the API

    # Strategy: try archive first (yearly CSVs), then API for recent
    base_url = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

    # Download year by year using the archive endpoint
    for year in range(2020, 2027):
        cache_file = firms_dir / f"viirs_karnataka_{year}.csv"
        if cache_file.exists():
            print(f"  {year}: cached ({cache_file.stat().st_size / 1024:.0f} KB)")
            df = pd.read_csv(cache_file)
            all_fires.append(df)
            continue

        print(f"  {year}: downloading...", end=" ", flush=True)

        # Use FIRMS API — area query
        # API supports max 10 days per request, so we batch by month
        year_fires = []
        for month in range(1, 13):
            if year == 2026 and month > 3:  # future months
                break

            # Date range for this month
            start_date = f"{year}-{month:02d}-01"
            if month == 12:
                end_date = f"{year}-12-31"
            else:
                end_date = f"{year}-{month+1:02d}-01"
                # Subtract one day
                end_dt = datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=1)
                end_date = end_dt.strftime("%Y-%m-%d")

            # FIRMS area API: /api/area/csv/{MAP_KEY}/{source}/{area}/{days_or_range}
            # area format: west,south,east,north
            area = f"{west},{south},{east},{north}"
            date_range = f"{start_date}/{end_date}"

            url = f"{base_url}/{map_key}/VIIRS_SNPP_NRT/{area}/{date_range}"
            try:
                resp = requests.get(url, timeout=60)
                if resp.status_code == 200 and len(resp.text) > 100:
                    from io import StringIO
                    month_df = pd.read_csv(StringIO(resp.text))
                    if len(month_df) > 0:
                        year_fires.append(month_df)
                elif resp.status_code == 200:
                    pass  # empty response, no fires this period
                else:
                    print(f"\n    Warning: {month}/{year} returned {resp.status_code}")
            except Exception as e:
                print(f"\n    Warning: {month}/{year} failed: {e}")

            time.sleep(0.5)  # rate limiting

        if year_fires:
            df = pd.concat(year_fires, ignore_index=True)
            df.to_csv(cache_file, index=False)
            all_fires.append(df)
            print(f"{len(df)} fire detections")
        else:
            print("no data")

    if not all_fires:
        print("ERROR: No FIRMS data downloaded.")
        return None

    combined = pd.concat(all_fires, ignore_index=True)
    print(f"\nTotal FIRMS records: {len(combined)}")
    return combined


def process_firms(firms_df, grid_df):
    """Assign fire detections to grid cells and aggregate weekly."""
    print("Processing FIRMS → cell-week labels...")

    if firms_df is None or len(firms_df) == 0:
        print("  No FIRMS data to process")
        return pd.DataFrame()

    # Filter to high-confidence vegetation fires
    if "confidence" in firms_df.columns:
        firms_df = firms_df[firms_df["confidence"].isin(["nominal", "high", "n", "h"])].copy()
    if "type" in firms_df.columns:
        firms_df = firms_df[firms_df["type"] == 0].copy()

    # Parse dates
    firms_df["date"] = pd.to_datetime(firms_df["acq_date"])
    firms_df["year"] = firms_df["date"].dt.isocalendar().year.astype(int)
    firms_df["week"] = firms_df["date"].dt.isocalendar().week.astype(int)

    # Assign to nearest grid cell using integer indexing (O(1) per point)
    west, south, _, _ = BBOX
    firms_df["row"] = ((firms_df["latitude"] - south) / GRID_RES_LAT).astype(int)
    firms_df["col"] = ((firms_df["longitude"] - west) / GRID_RES_LON).astype(int)

    # Build a lookup from (row, col) → cell_id
    grid_df = grid_df.copy()
    grid_df["row"] = ((grid_df["lat"] - south) / GRID_RES_LAT).astype(int)
    grid_df["col"] = ((grid_df["lon"] - west) / GRID_RES_LON).astype(int)
    rc_to_cell = dict(zip(zip(grid_df["row"], grid_df["col"]), grid_df["cell_id"]))

    firms_df["cell_id"] = firms_df.apply(
        lambda r: rc_to_cell.get((r["row"], r["col"]), -1), axis=1
    )
    firms_df = firms_df[firms_df["cell_id"] >= 0]

    # Aggregate weekly per cell
    weekly = firms_df.groupby(["cell_id", "year", "week"]).agg(
        fire_count=("latitude", "count"),
        max_frp=("frp", "max") if "frp" in firms_df.columns else ("latitude", "count"),
    ).reset_index()

    weekly["fire_binary"] = 1
    print(f"  {len(weekly)} cell-weeks with fire (of {len(grid_df)} cells)")
    return weekly


# =============================================================================
# ERA5 DOWNLOAD (Weather Features)
# =============================================================================

def download_era5():
    """Download ERA5 weather data for Karnataka via CDS API."""
    import cdsapi

    print("=" * 60)
    print("DOWNLOADING ERA5 DATA")
    print("=" * 60)

    era5_dir = CACHE_DIR / "era5"
    era5_dir.mkdir(parents=True, exist_ok=True)

    try:
        client = cdsapi.Client()
    except Exception as e:
        print(f"ERROR: CDS API not configured. {e}")
        print("Register at https://cds.climate.copernicus.eu/")
        print("Create ~/.cdsapirc with your url and key")
        return

    west, south, east, north = BBOX
    area = [north, west, south, east]  # CDS format: N, W, S, E

    variables = [
        "2m_temperature",
        "2m_dewpoint_temperature",
        "total_precipitation",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
    ]

    import zipfile

    for year in range(2020, 2026):
        for month in range(1, 13):
            extract_dir = era5_dir / f"era5_{year}_{month:02d}"
            zip_file = era5_dir / f"era5_{year}_{month:02d}.zip"

            # Check if already extracted
            if extract_dir.exists() and any(extract_dir.glob("*.nc")):
                print(f"  {year}-{month:02d}: cached")
                continue

            # Check if zip exists but not extracted
            if zip_file.exists():
                print(f"  {year}-{month:02d}: extracting zip...")
                extract_dir.mkdir(exist_ok=True)
                with zipfile.ZipFile(zip_file) as zf:
                    zf.extractall(extract_dir)
                continue

            # Download (CDS v2 returns zip even when format=netcdf)
            download_path = era5_dir / f"era5_{year}_{month:02d}_download"
            print(f"  {year}-{month:02d}: requesting...", end=" ", flush=True)

            days = [f"{d:02d}" for d in range(1, 32)]
            hours = ["00:00", "06:00", "12:00", "18:00"]

            try:
                client.retrieve(
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": "reanalysis",
                        "variable": variables,
                        "year": str(year),
                        "month": f"{month:02d}",
                        "day": days,
                        "time": hours,
                        "area": area,
                        "format": "netcdf",
                    },
                    str(download_path),
                )

                # CDS v2 returns zip files — extract them
                if zipfile.is_zipfile(download_path):
                    extract_dir.mkdir(exist_ok=True)
                    with zipfile.ZipFile(download_path) as zf:
                        zf.extractall(extract_dir)
                    os.rename(download_path, zip_file)
                    print(f"done ({zip_file.stat().st_size / 1024 / 1024:.1f} MB)")
                else:
                    # Already a NetCDF file
                    extract_dir.mkdir(exist_ok=True)
                    os.rename(download_path, extract_dir / "data.nc")
                    print(f"done ({(extract_dir / 'data.nc').stat().st_size / 1024 / 1024:.1f} MB)")
            except Exception as e:
                print(f"failed: {e}")
                if download_path.exists():
                    download_path.unlink()

    print("ERA5 download complete.")


def process_era5(grid_df):
    """Process ERA5 NetCDF files into cell-week weather features.

    Handles CDS v2 format: each month is a directory with two NC files:
    - data_stream-oper_stepType-instant.nc (t2m, d2m, u10, v10)
    - data_stream-oper_stepType-accum.nc (tp)

    Vectorized for speed — no nested Python loops.
    """
    import netCDF4 as nc
    from scipy.interpolate import RegularGridInterpolator

    print("Processing ERA5 → cell-week weather features...")

    era5_dir = CACHE_DIR / "era5"

    # Find extracted month directories
    month_dirs = sorted([d for d in era5_dir.iterdir()
                        if d.is_dir() and d.name.startswith("era5_")])

    if not month_dirs:
        print("  No ERA5 files found. Run --step era5 first.")
        return pd.DataFrame()

    cell_lats = grid_df["lat"].values
    cell_lons = grid_df["lon"].values
    cell_ids = grid_df["cell_id"].values
    n_cells = len(cell_ids)
    pts = np.column_stack([cell_lats, cell_lons])

    all_monthly = []  # Per-month weekly aggregations
    total_timesteps = 0

    for month_dir in month_dirs:
        # Find instant and accum files
        instant_file = month_dir / "data_stream-oper_stepType-instant.nc"
        accum_file = month_dir / "data_stream-oper_stepType-accum.nc"

        # Also handle single-file case
        if not instant_file.exists():
            nc_files = list(month_dir.glob("*.nc"))
            if len(nc_files) == 1:
                instant_file = nc_files[0]
                accum_file = None
            elif not nc_files:
                print(f"  {month_dir.name}: no NC files, skipping")
                continue

        try:
            ds_inst = nc.Dataset(str(instant_file))
        except Exception as e:
            print(f"  {month_dir.name}: error reading instant file: {e}")
            continue

        era5_lats = ds_inst.variables["latitude"][:]
        era5_lons = ds_inst.variables["longitude"][:]

        # CDS v2 uses "valid_time", older versions use "time"
        time_var = "valid_time" if "valid_time" in ds_inst.variables else "time"
        times = nc.num2date(ds_inst.variables[time_var][:],
                           ds_inst.variables[time_var].units)

        # Sort lats ascending
        lat_order = np.argsort(era5_lats)
        era5_lats = era5_lats[lat_order]

        # Read instant variables
        t2m = ds_inst.variables["t2m"][:, lat_order, :] - 273.15
        d2m = ds_inst.variables["d2m"][:, lat_order, :] - 273.15
        u10 = ds_inst.variables["u10"][:, lat_order, :]
        v10 = ds_inst.variables["v10"][:, lat_order, :]
        ds_inst.close()

        # Read accumulated precipitation
        if accum_file and accum_file.exists():
            try:
                ds_accum = nc.Dataset(str(accum_file))
                tp_raw = ds_accum.variables["tp"][:, lat_order, :] * 1000  # m → mm
                ds_accum.close()
                # Align precip times with instant times (may differ)
                tp = tp_raw[:len(times)]
            except Exception as e:
                print(f"  {month_dir.name}: no precip file, using zeros")
                tp = np.zeros_like(t2m)
        elif "tp" in ds_inst.variables:
            tp = ds_inst.variables["tp"][:, lat_order, :] * 1000
        else:
            tp = np.zeros_like(t2m)

        # Derived: wind speed, RH, VPD
        ws = np.sqrt(u10**2 + v10**2)
        rh = 100 * np.exp(17.625 * d2m / (243.04 + d2m)) / np.exp(17.625 * t2m / (243.04 + t2m))
        rh = np.clip(rh, 0, 100)
        es = 0.6108 * np.exp(17.27 * t2m / (t2m + 237.3))
        ea = 0.6108 * np.exp(17.27 * d2m / (d2m + 237.3))
        vpd = np.clip(es - ea, 0, None)

        print(f"  {month_dir.name}: {len(times)} timesteps, interpolating to {n_cells} cells...")

        # Per-month accumulators
        month_years, month_weeks = [], []
        month_temp, month_rh, month_ws, month_tp, month_vpd = [], [], [], [], []

        # Interpolate each timestep to grid cells (vectorized per timestep)
        for t_idx in range(len(times)):
            t = times[t_idx]
            dt = datetime(t.year, t.month, t.day, t.hour)
            iso = dt.isocalendar()

            interp_t = RegularGridInterpolator(
                (era5_lats, era5_lons), t2m[t_idx],
                method="linear", bounds_error=False, fill_value=None
            )
            interp_rh = RegularGridInterpolator(
                (era5_lats, era5_lons), rh[t_idx],
                method="linear", bounds_error=False, fill_value=None
            )
            interp_ws = RegularGridInterpolator(
                (era5_lats, era5_lons), ws[t_idx],
                method="linear", bounds_error=False, fill_value=None
            )
            interp_tp = RegularGridInterpolator(
                (era5_lats, era5_lons), tp[min(t_idx, len(tp)-1)],
                method="linear", bounds_error=False, fill_value=None
            )
            interp_vpd = RegularGridInterpolator(
                (era5_lats, era5_lons), vpd[t_idx],
                method="linear", bounds_error=False, fill_value=None
            )

            month_years.append(np.full(n_cells, iso.year, dtype=np.int16))
            month_weeks.append(np.full(n_cells, iso.week, dtype=np.int8))
            month_temp.append(interp_t(pts).astype(np.float32))
            month_rh.append(interp_rh(pts).astype(np.float32))
            month_ws.append(interp_ws(pts).astype(np.float32))
            month_tp.append(interp_tp(pts).astype(np.float32))
            month_vpd.append(interp_vpd(pts).astype(np.float32))

        # Aggregate THIS month's data to weekly (memory-efficient)
        if month_temp:
            n_ts = len(month_temp)
            month_df = pd.DataFrame({
                "cell_id": np.tile(cell_ids, n_ts),
                "year": np.concatenate(month_years),
                "week": np.concatenate(month_weeks),
                "temp_c": np.concatenate(month_temp),
                "rh": np.concatenate(month_rh),
                "wind_speed": np.concatenate(month_ws),
                "precip_mm": np.concatenate(month_tp),
                "vpd": np.concatenate(month_vpd),
            })

            month_weekly = month_df.groupby(["cell_id", "year", "week"]).agg(
                temp_max_c=("temp_c", "max"),
                temp_sum_c=("temp_c", "sum"),
                temp_count=("temp_c", "count"),
                rh_sum=("rh", "sum"),
                precip_sum_mm=("precip_mm", "sum"),
                ws_sum=("wind_speed", "sum"),
                vpd_sum=("vpd", "sum"),
                dry_count=("precip_mm", lambda x: (x < 0.1).sum()),
            ).reset_index()

            all_monthly.append(month_weekly)
            total_timesteps += n_ts

    if not all_monthly:
        return pd.DataFrame()

    print(f"  Combining {len(all_monthly)} months ({total_timesteps} timesteps)...")

    # Combine monthly aggregations, then finalize weekly stats
    combined = pd.concat(all_monthly, ignore_index=True)

    # Some weeks span two months — re-aggregate
    weekly = combined.groupby(["cell_id", "year", "week"]).agg(
        temp_max_c=("temp_max_c", "max"),
        temp_sum_c=("temp_sum_c", "sum"),
        temp_count=("temp_count", "sum"),
        rh_sum=("rh_sum", "sum"),
        precip_sum_mm=("precip_sum_mm", "sum"),
        ws_sum=("ws_sum", "sum"),
        vpd_sum=("vpd_sum", "sum"),
        dry_count=("dry_count", "sum"),
    ).reset_index()

    # Compute means from sums/counts
    weekly["temp_mean_c"] = weekly["temp_sum_c"] / weekly["temp_count"]
    weekly["rh_mean"] = weekly["rh_sum"] / weekly["temp_count"]
    weekly["wind_speed_mean"] = weekly["ws_sum"] / weekly["temp_count"]
    weekly["vpd_mean"] = weekly["vpd_sum"] / weekly["temp_count"]
    weekly["days_no_rain"] = weekly["dry_count"] / weekly["temp_count"] * 7

    weekly = weekly.drop(columns=["temp_sum_c", "temp_count", "rh_sum", "ws_sum", "vpd_sum", "dry_count"])

    # Rolling 30-day precipitation (4-week rolling sum)
    weekly = weekly.sort_values(["cell_id", "year", "week"])
    weekly["precip_cumul_30d"] = weekly.groupby("cell_id")["precip_sum_mm"].transform(
        lambda x: x.rolling(4, min_periods=1).sum()
    )

    print(f"  Weather features: {len(weekly)} cell-weeks")
    return weekly


# =============================================================================
# NDVI (Sentinel-2 via Google Earth Engine)
# =============================================================================

def download_ndvi_gee():
    """Download NDVI via Google Earth Engine."""
    import ee

    print("=" * 60)
    print("DOWNLOADING NDVI VIA GEE")
    print("=" * 60)

    ndvi_dir = CACHE_DIR / "ndvi"
    ndvi_dir.mkdir(parents=True, exist_ok=True)

    # Try to authenticate
    try:
        sa_key = os.environ.get("GEE_SERVICE_ACCOUNT_KEY")
        if sa_key and Path(sa_key).exists():
            credentials = ee.ServiceAccountCredentials(None, sa_key)
            ee.Initialize(credentials)
        else:
            ee.Authenticate()
            ee.Initialize()
    except Exception as e:
        print(f"ERROR: GEE authentication failed: {e}")
        print("Run: earthengine authenticate")
        return

    west, south, east, north = BBOX
    roi = ee.Geometry.Rectangle([west, south, east, north])

    # Load grid for sampling points
    grid_path = GRID_DIR / "karnataka_grid.parquet"
    if not grid_path.exists():
        print("ERROR: Grid not built yet. Run --step grid first.")
        return

    grid_df = pd.read_parquet(grid_path)

    # Create a FeatureCollection of grid cell centroids
    # (GEE has limits on FC size, so we sample at centroids)
    print(f"Creating {len(grid_df)} sample points...")

    # Process month by month to stay within GEE limits
    for year in range(2020, 2026):
        for month in range(1, 13):
            cache_file = ndvi_dir / f"ndvi_{year}_{month:02d}.parquet"
            if cache_file.exists():
                print(f"  {year}-{month:02d}: cached")
                continue

            print(f"  {year}-{month:02d}: computing...", end=" ", flush=True)

            start = f"{year}-{month:02d}-01"
            if month == 12:
                end = f"{year + 1}-01-01"
            else:
                end = f"{year}-{month + 1:02d}-01"

            # Sentinel-2 SR median composite for the month
            s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(roi)
                  .filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

            if s2.size().getInfo() == 0:
                print("no images")
                continue

            # Compute NDVI
            def add_ndvi(img):
                ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
                return img.addBands(ndvi)

            ndvi_composite = s2.map(add_ndvi).select("ndvi").median().clip(roi)

            # Sample at grid cell centroids (batch to avoid GEE limits)
            batch_size = 5000
            ndvi_values = np.full(len(grid_df), np.nan)

            for batch_start in range(0, len(grid_df), batch_size):
                batch_end = min(batch_start + batch_size, len(grid_df))
                batch = grid_df.iloc[batch_start:batch_end]

                # Create point features
                points = ee.FeatureCollection([
                    ee.Feature(ee.Geometry.Point([row.lon, row.lat]))
                    for _, row in batch.iterrows()
                ])

                try:
                    sampled = ndvi_composite.sampleRegions(
                        collection=points,
                        scale=1000,  # 1km to match grid
                        geometries=False
                    ).getInfo()

                    for i, feat in enumerate(sampled.get("features", [])):
                        val = feat.get("properties", {}).get("ndvi")
                        if val is not None:
                            ndvi_values[batch_start + i] = val
                except Exception as e:
                    print(f"\n    Batch {batch_start} failed: {e}")

            result = pd.DataFrame({
                "cell_id": grid_df["cell_id"].values,
                "ndvi_mean": ndvi_values,
                "year": year,
                "month": month,
            })
            result.to_parquet(cache_file, index=False)
            valid = (~np.isnan(ndvi_values)).sum()
            print(f"{valid}/{len(grid_df)} cells")

    print("NDVI download complete.")


def process_ndvi():
    """Process monthly NDVI parquets into weekly cell features."""
    print("Processing NDVI → cell-week features...")

    ndvi_dir = CACHE_DIR / "ndvi"
    ndvi_files = sorted(ndvi_dir.glob("ndvi_*.parquet"))

    if not ndvi_files:
        print("  No NDVI files found. Run --step ndvi first.")
        return pd.DataFrame()

    all_ndvi = []
    for f in ndvi_files:
        df = pd.read_parquet(f)
        all_ndvi.append(df)

    monthly = pd.concat(all_ndvi, ignore_index=True)

    # Expand monthly → weekly (same value for all weeks in that month)
    weekly_records = []
    for _, row in monthly.iterrows():
        year, month = int(row["year"]), int(row["month"])
        # Get ISO weeks for this month
        first_day = datetime(year, month, 1)
        if month == 12:
            last_day = datetime(year, 12, 31)
        else:
            last_day = datetime(year, month + 1, 1) - timedelta(days=1)

        weeks_seen = set()
        d = first_day
        while d <= last_day:
            iso = d.isocalendar()
            wk = (iso.year, iso.week)
            if wk not in weeks_seen:
                weeks_seen.add(wk)
                weekly_records.append({
                    "cell_id": row["cell_id"],
                    "year": iso.year,
                    "week": iso.week,
                    "ndvi_mean": row["ndvi_mean"],
                })
            d += timedelta(days=1)

    weekly = pd.DataFrame(weekly_records)

    # Compute 4-week NDVI change
    weekly = weekly.sort_values(["cell_id", "year", "week"])
    weekly["ndvi_diff_4w"] = weekly.groupby("cell_id")["ndvi_mean"].transform(
        lambda x: x - x.shift(4)
    )
    weekly["ndvi_diff_4w"] = weekly["ndvi_diff_4w"].fillna(0)

    print(f"  NDVI features: {len(weekly)} cell-weeks")
    return weekly


# =============================================================================
# SYNTHETIC FEATURES (for bootstrapping before all data arrives)
# =============================================================================

def generate_synthetic_features(grid_df):
    """
    Generate realistic synthetic weather and NDVI features for development.
    Uses known Karnataka climate patterns. Replace with real data when available.
    Vectorized with NumPy for speed.
    """
    print("Generating synthetic features for development...")

    cell_ids = grid_df["cell_id"].values
    n_cells = len(cell_ids)
    elevs = grid_df["elevation_m"].values
    lats = grid_df["lat"].values

    # Build year-week grid
    years = np.arange(2020, 2026)
    weeks = np.arange(1, 53)
    n_weeks = len(years) * len(weeks)  # 312

    # Create meshgrid: (n_weeks, n_cells)
    year_arr = np.repeat(np.repeat(years, len(weeks)), n_cells)
    week_arr = np.tile(np.tile(weeks, len(years)), n_cells)
    cell_arr = np.tile(cell_ids, n_weeks)
    n_total = len(cell_arr)

    print(f"  Generating {n_total:,} rows ({n_cells} cells × {n_weeks} weeks)...")

    # Per-cell factors tiled across weeks
    elev_factor = np.tile((elevs - 600) / 500, n_weeks)

    # Per-week bases tiled across cells
    week_vals = np.repeat(np.tile(weeks, len(years)), n_cells)
    temp_base = 28 + 7 * np.sin(2 * np.pi * (week_vals - 14) / 52)
    rain_base = np.maximum(0, 40 * np.sin(2 * np.pi * (week_vals - 26) / 52))
    ndvi_base = 0.4 + 0.2 * np.sin(2 * np.pi * (week_vals - 35) / 52)
    rh_base = 50 + 30 * np.sin(2 * np.pi * (week_vals - 30) / 52)

    # Compute features vectorized
    temp = temp_base - 3 * elev_factor + np.random.normal(0, 1.5, n_total)
    rain = np.maximum(0, rain_base * (1 + 0.3 * elev_factor) + np.random.exponential(5, n_total))
    ndvi = np.clip(ndvi_base + 0.05 * elev_factor + np.random.normal(0, 0.05, n_total), 0, 1)
    rh = np.clip(rh_base + 10 * elev_factor + np.random.normal(0, 5, n_total), 10, 100)

    es = 0.6108 * np.exp(17.27 * temp / (temp + 237.3))
    vpd = np.maximum(0, es * (1 - rh / 100))

    records = {
        "cell_id": cell_arr,
        "year": year_arr,
        "week": week_arr,
        "ndvi_mean": ndvi,
        "ndvi_diff_4w": np.random.normal(0, 0.03, n_total),
        "temp_max_c": temp + np.random.uniform(2, 5, n_total),
        "temp_mean_c": temp,
        "rh_mean": rh,
        "precip_sum_mm": rain,
        "wind_speed_mean": 2 + np.random.exponential(1.5, n_total),
        "vpd_mean": vpd,
        "days_no_rain": np.maximum(0, 7 - (rain / 10).astype(int)),
        "precip_cumul_30d": rain * 4 + np.random.normal(0, 20, n_total),
    }

    print(f"  Building DataFrame...")
    return pd.DataFrame(records)


def generate_synthetic_fires(grid_df, features_df):
    """
    Generate synthetic fire labels based on realistic fire-weather relationships.
    Fire probability increases with: high temp, low rain, low NDVI, low RH.
    """
    print("Generating synthetic fire labels...")

    # Fire probability model (logistic)
    df = features_df.copy()

    # Normalize features for fire probability
    fire_score = (
        0.3 * (df["temp_max_c"] - 30) / 10 +     # hotter = more fire
        -0.3 * df["ndvi_mean"] +                    # drier vegetation = more fire
        -0.2 * df["precip_sum_mm"] / 50 +           # less rain = more fire
        -0.1 * df["rh_mean"] / 100 +                # lower humidity = more fire
        0.1 * df["vpd_mean"] +                       # higher VPD = more fire
        0.05 * df["days_no_rain"] / 7 +              # consecutive dry days
        np.random.normal(0, 0.3, len(df))            # noise
    )

    # Convert to probability via sigmoid
    fire_prob = 1 / (1 + np.exp(-fire_score))

    # Fire is rare: scale down to ~3% base rate
    fire_prob = fire_prob * 0.06

    # Add spatial clustering (fires tend to cluster)
    # and seasonal pattern (peak Feb-May in Karnataka)
    week = df["week"].values
    seasonal_boost = np.maximum(0, np.sin(2 * np.pi * (week - 10) / 52))
    fire_prob = fire_prob * (0.5 + seasonal_boost)

    df["fire_binary"] = (np.random.random(len(df)) < fire_prob).astype(int)
    df["fire_count"] = df["fire_binary"]

    fire_rate = df["fire_binary"].mean()
    print(f"  Synthetic fire rate: {fire_rate:.3%}")

    return df[["cell_id", "year", "week", "fire_binary", "fire_count"]]


# =============================================================================
# JOIN — Build Training Table
# =============================================================================

MAX_GRID_CELLS = 40000  # Subsample grid for training speed

def build_training_table(use_synthetic=False):
    """Join all data sources into the training table."""
    print("=" * 60)
    print("BUILDING TRAINING TABLE")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load grid
    grid_path = GRID_DIR / "karnataka_grid.parquet"
    if not grid_path.exists():
        print("ERROR: Grid not built. Run --step grid first.")
        return
    grid_df = pd.read_parquet(grid_path)
    print(f"Grid: {len(grid_df)} cells")

    # Subsample grid if too large: process FIRMS first to identify fire cells,
    # then keep all fire cells + random non-fire cells
    if len(grid_df) > MAX_GRID_CELLS and not use_synthetic:
        # Process FIRMS on full grid to find fire cells
        fires_path = CACHE_DIR / "firms" / "fires_weekly.parquet"
        if fires_path.exists():
            fires_pre = pd.read_parquet(fires_path)
        else:
            firms_raw = download_firms()
            if firms_raw is not None:
                fires_pre = process_firms(firms_raw, grid_df)
                fires_pre.to_parquet(fires_path, index=False)
            else:
                fires_pre = pd.DataFrame()

        if len(fires_pre) > 0:
            fire_cell_ids = set(fires_pre["cell_id"].unique())
        else:
            fire_cell_ids = set()

        fire_mask = grid_df["cell_id"].isin(fire_cell_ids)
        fire_cells = grid_df[fire_mask]
        nofire_cells = grid_df[~fire_mask]

        n_nofire_needed = max(0, MAX_GRID_CELLS - len(fire_cells))
        if n_nofire_needed < len(nofire_cells):
            nofire_sample = nofire_cells.sample(n=n_nofire_needed, random_state=42)
        else:
            nofire_sample = nofire_cells

        # Keep original cell IDs (don't re-index — fires_weekly uses them)
        grid_df = pd.concat([fire_cells, nofire_sample]).sort_values("cell_id").reset_index(drop=True)
        print(f"  Subsampled: {len(fire_cells)} fire + {len(nofire_sample)} non-fire = {len(grid_df)} cells")

    if use_synthetic:
        # Generate synthetic data for development/testing
        features_df = generate_synthetic_features(grid_df)
        fires_df = generate_synthetic_fires(grid_df, features_df)
    else:
        # Load real data
        # FIRMS labels
        fires_path = CACHE_DIR / "firms" / "fires_weekly.parquet"
        if fires_path.exists():
            fires_df = pd.read_parquet(fires_path)
        else:
            firms_raw = download_firms()
            if firms_raw is not None:
                fires_df = process_firms(firms_raw, grid_df)
                fires_df.to_parquet(fires_path, index=False)
            else:
                fires_df = pd.DataFrame()

        # ERA5 weather
        weather_path = CACHE_DIR / "era5" / "weather_weekly.parquet"
        if weather_path.exists():
            weather_df = pd.read_parquet(weather_path)
        else:
            weather_df = process_era5(grid_df)
            if len(weather_df) > 0:
                weather_df.to_parquet(weather_path, index=False)

        # NDVI
        ndvi_path = CACHE_DIR / "ndvi" / "ndvi_weekly.parquet"
        if ndvi_path.exists():
            ndvi_df = pd.read_parquet(ndvi_path)
        else:
            ndvi_df = process_ndvi()
            if len(ndvi_df) > 0:
                ndvi_df.to_parquet(ndvi_path, index=False)

        # Merge features
        if len(weather_df) > 0 and len(ndvi_df) > 0:
            features_df = weather_df.merge(
                ndvi_df[["cell_id", "year", "week", "ndvi_mean", "ndvi_diff_4w"]],
                on=["cell_id", "year", "week"], how="outer"
            )
        elif len(weather_df) > 0:
            features_df = weather_df
            features_df["ndvi_mean"] = 0.4
            features_df["ndvi_diff_4w"] = 0.0
        elif len(ndvi_df) > 0:
            features_df = ndvi_df
            for col in ["temp_max_c", "temp_mean_c", "rh_mean", "precip_sum_mm",
                         "wind_speed_mean", "vpd_mean", "days_no_rain", "precip_cumul_30d"]:
                features_df[col] = 0.0
        else:
            print("  No ERA5/NDVI data. Using synthetic features with real FIRMS labels.")
            features_df = generate_synthetic_features(grid_df)

        # Fill gaps: if ERA5 only covers partial years, fill remaining with synthetic
        if len(features_df) > 0:
            existing_yw = features_df.groupby(["year", "week"]).size().reset_index()[["year", "week"]]
            existing_set = set(zip(existing_yw["year"], existing_yw["week"]))
            all_keys = {(y, w) for y in range(2020, 2026) for w in range(1, 53)}
            missing_keys = all_keys - existing_set
            if missing_keys:
                print(f"  Filling {len(missing_keys)} missing year-weeks with synthetic features...")
                synth_full = generate_synthetic_features(grid_df)
                # Efficient filter: create (year, week) column for merge
                synth_full["_yw"] = synth_full["year"].astype(int) * 100 + synth_full["week"].astype(int)
                missing_yw = {y * 100 + w for y, w in missing_keys}
                synth_fill = synth_full[synth_full["_yw"].isin(missing_yw)].drop(columns=["_yw"])
                features_df = pd.concat([features_df, synth_fill], ignore_index=True)
                print(f"  Total features: {len(features_df)} rows ({len(existing_set)} real + {len(missing_keys)} synthetic year-weeks)")

    # Join grid static features
    table = features_df.merge(
        grid_df[["cell_id"] + STATIC_FEATURES],
        on="cell_id", how="left"
    )

    # Join fire labels
    if len(fires_df) > 0:
        table = table.merge(
            fires_df[["cell_id", "year", "week", "fire_binary"]],
            on=["cell_id", "year", "week"], how="left"
        )
    table["fire_binary"] = table.get("fire_binary", 0).fillna(0).astype(int)

    # Add temporal features
    table["week_sin"] = np.sin(2 * np.pi * table["week"] / 52)
    table["week_cos"] = np.cos(2 * np.pi * table["week"] / 52)

    # Fire history: count fires in same cell in past 52 weeks
    table = table.sort_values(["cell_id", "year", "week"])
    table["fire_history_1yr"] = table.groupby("cell_id")["fire_binary"].transform(
        lambda x: x.rolling(52, min_periods=1).sum().shift(1)
    ).fillna(0)

    # Fill NaN features
    for col in FEATURE_NAMES:
        if col in table.columns:
            table[col] = table[col].fillna(table[col].median())

    # Ensure all feature columns exist
    for col in FEATURE_NAMES:
        if col not in table.columns:
            table[col] = 0.0

    print(f"Full table: {len(table)} rows, {len(FEATURE_NAMES)} features")
    print(f"Fire rate: {table['fire_binary'].mean():.3%}")

    # Split by time
    train = table[(table["year"] >= 2020) & (table["year"] <= 2024)]
    val = table[(table["year"] == 2025) & (table["week"] <= 26)]
    test = table[(table["year"] == 2025) & (table["week"] > 26)]

    # If no 2025 data, split 2024 as val/test
    if len(val) == 0:
        print("  No 2025 data — using 2024 H2 as val, 2024 H1 as extended train")
        train = table[~((table["year"] == 2024) & (table["week"] > 26))]
        val = table[(table["year"] == 2024) & (table["week"] > 26)]
        test = val  # same for now

    print(f"Train: {len(train)} rows ({train['fire_binary'].mean():.3%} fire)")
    print(f"Val:   {len(val)} rows ({val['fire_binary'].mean():.3%} fire)")
    print(f"Test:  {len(test)} rows ({test['fire_binary'].mean():.3%} fire)")

    train.to_parquet(DATA_DIR / "train.parquet", index=False)
    val.to_parquet(DATA_DIR / "val.parquet", index=False)
    test.to_parquet(DATA_DIR / "test.parquet", index=False)

    # Save feature stats for normalization
    stats = {}
    for col in FEATURE_NAMES:
        stats[col] = {
            "mean": float(train[col].mean()),
            "std": float(train[col].std()),
            "min": float(train[col].min()),
            "max": float(train[col].max()),
        }
    with open(DATA_DIR / "feature_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Training table built successfully.")


# =============================================================================
# DATALOADER
# =============================================================================

def load_feature_stats():
    """Load feature normalization stats."""
    stats_path = DATA_DIR / "feature_stats.json"
    if not stats_path.exists():
        return None
    with open(stats_path) as f:
        return json.load(f)


def make_dataloader(split="train", batch_size=4096, shuffle=True):
    """
    Returns an iterator yielding (X, y, meta) batches.
    X: torch.FloatTensor (batch_size, NUM_FEATURES)
    y: torch.FloatTensor (batch_size,)
    meta: dict with cell_id, year, week arrays
    """
    import torch

    path = DATA_DIR / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}. Run: python prepare.py --step join")

    df = pd.read_parquet(path)

    # Normalize features
    stats = load_feature_stats()
    X = np.zeros((len(df), NUM_FEATURES), dtype=np.float32)
    for i, col in enumerate(FEATURE_NAMES):
        vals = df[col].values.astype(np.float32)
        if stats and col in stats:
            s = stats[col]
            std = s["std"] if s["std"] > 1e-8 else 1.0
            vals = (vals - s["mean"]) / std
        X[:, i] = vals

    y = df["fire_binary"].values.astype(np.float32)
    cell_ids = df["cell_id"].values
    years = df["year"].values
    weeks = df["week"].values

    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)

    n = len(X_tensor)
    indices = np.arange(n)

    def iterator():
        nonlocal indices
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]
            meta = {
                "cell_id": cell_ids[idx],
                "year": years[idx],
                "week": weeks[idx],
            }
            yield X_tensor[idx], y_tensor[idx], meta

    # Return a restartable iterator
    class DataLoader:
        def __iter__(self):
            return iterator()

        def __len__(self):
            return math.ceil(n / batch_size)

    return DataLoader()


# =============================================================================
# EVALUATION — Fixed. Never modified by agent.
# =============================================================================

def evaluate(model, split="val", batch_size=4096, device=None):
    """
    Fixed evaluation metric. DO NOT MODIFY.

    For each week in the split:
      1. Score all cells with model
      2. Take top K cells by predicted probability
      3. Compute precision = (# actually burned in top K) / K
      4. Compute recall = (# actually burned in top K) / (total burned that week)

    Returns dict with precision_at_50, recall_at_50, weeks_evaluated.
    """
    import torch

    if device is None:
        device = next(model.parameters()).device

    model.eval()
    loader = make_dataloader(split, batch_size, shuffle=False)

    # Collect all predictions
    all_scores = []
    all_labels = []
    all_years = []
    all_weeks = []
    all_cells = []

    with torch.no_grad():
        for X, y, meta in loader:
            X = X.to(device)
            logits = model(X)
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.append(scores)
            all_labels.append(y.numpy())
            all_years.append(meta["year"])
            all_weeks.append(meta["week"])
            all_cells.append(meta["cell_id"])

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    years = np.concatenate(all_years)
    weeks = np.concatenate(all_weeks)
    cells = np.concatenate(all_cells)

    # Group by (year, week) and compute Precision@K, Recall@K
    year_weeks = list(set(zip(years, weeks)))
    precisions = []
    recalls = []

    for yr, wk in year_weeks:
        mask = (years == yr) & (weeks == wk)
        wk_scores = scores[mask]
        wk_labels = labels[mask]

        if len(wk_scores) < K:
            continue

        total_fires = wk_labels.sum()
        if total_fires == 0:
            continue  # skip weeks with no fires (can't compute meaningful metrics)

        # Top K predictions
        top_k_idx = np.argsort(wk_scores)[-K:]
        top_k_labels = wk_labels[top_k_idx]

        precision = top_k_labels.sum() / K
        recall = top_k_labels.sum() / total_fires

        precisions.append(precision)
        recalls.append(recall)

    results = {
        "precision_at_50": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_50": float(np.mean(recalls)) if recalls else 0.0,
        "weeks_evaluated": len(precisions),
    }

    return results


# =============================================================================
# BASELINES
# =============================================================================

def run_baselines(split="val"):
    """Compute baseline Precision@K for comparison."""
    print("=" * 60)
    print("RUNNING BASELINES")
    print("=" * 60)

    BASELINES_DIR.mkdir(parents=True, exist_ok=True)

    path = DATA_DIR / f"{split}.parquet"
    if not path.exists():
        print("ERROR: Data not found. Run --step join first.")
        return

    df = pd.read_parquet(path)

    years = df["year"].values
    weeks = df["week"].values
    labels = df["fire_binary"].values

    year_weeks = list(set(zip(years, weeks)))
    results = {}

    def eval_baseline(name, scores):
        precisions = []
        recalls = []
        for yr, wk in year_weeks:
            mask = (years == yr) & (weeks == wk)
            wk_scores = scores[mask]
            wk_labels = labels[mask]
            if len(wk_scores) < K or wk_labels.sum() == 0:
                continue
            top_k_idx = np.argsort(wk_scores)[-K:]
            top_k_labels = wk_labels[top_k_idx]
            precisions.append(top_k_labels.sum() / K)
            recalls.append(top_k_labels.sum() / wk_labels.sum())
        p = float(np.mean(precisions)) if precisions else 0.0
        r = float(np.mean(recalls)) if recalls else 0.0
        print(f"  {name:30s}  Precision@{K}: {p:.4f}  Recall@{K}: {r:.4f}")
        return {"precision_at_50": p, "recall_at_50": r, "weeks": len(precisions)}

    # Baseline 1: NDVI threshold (lower NDVI = higher fire risk)
    ndvi_scores = -df["ndvi_mean"].fillna(0).values  # negate: lower NDVI = higher score
    results["ndvi_threshold"] = eval_baseline("NDVI threshold", ndvi_scores)

    # Baseline 2: Temperature only (higher temp = higher risk)
    temp_scores = df["temp_max_c"].fillna(0).values
    results["temperature"] = eval_baseline("Temperature only", temp_scores)

    # Baseline 3: VPD only (higher VPD = higher risk)
    vpd_scores = df["vpd_mean"].fillna(0).values
    results["vpd"] = eval_baseline("VPD only", vpd_scores)

    # Baseline 4: Historical climatology
    # Fire probability = historical fire rate for this cell and week_of_year
    train_path = DATA_DIR / "train.parquet"
    if train_path.exists():
        train_df = pd.read_parquet(train_path)
        hist_rate = train_df.groupby(["cell_id", "week"])["fire_binary"].mean().reset_index()
        hist_rate.columns = ["cell_id", "week", "hist_fire_rate"]
        df_with_hist = df.merge(hist_rate, on=["cell_id", "week"], how="left")
        hist_scores = df_with_hist["hist_fire_rate"].fillna(0).values
        results["climatology"] = eval_baseline("Historical climatology", hist_scores)

    # Baseline 5: Simple composite (temp + VPD - rain - NDVI)
    composite = (
        df["temp_max_c"].fillna(30).values / 40 +
        df["vpd_mean"].fillna(1).values / 3 -
        df["precip_sum_mm"].fillna(10).values / 100 -
        df["ndvi_mean"].fillna(0.4).values
    )
    results["composite_rule"] = eval_baseline("Composite rule", composite)

    # Baseline 6: XGBoost (the ML baseline to beat)
    try:
        import xgboost as xgb
        from sklearn.metrics import f1_score

        train_df = pd.read_parquet(train_path)
        X_train = train_df[FEATURE_NAMES].fillna(0).values
        y_train = train_df["fire_binary"].values
        X_val = df[FEATURE_NAMES].fillna(0).values

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val)

        params = {
            "objective": "binary:logistic",
            "max_depth": 6,
            "eta": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": (1 - y_train.mean()) / max(y_train.mean(), 1e-8),
            "eval_metric": "logloss",
            "tree_method": "hist",
            "verbosity": 0,
        }
        xgb_model = xgb.train(params, dtrain, num_boost_round=200)
        xgb_scores = xgb_model.predict(dval)
        results["xgboost"] = eval_baseline("XGBoost (default)", xgb_scores)
    except Exception as e:
        print(f"  XGBoost baseline failed: {e}")

    # Save results
    with open(BASELINES_DIR / "baselines.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBaseline results saved to {BASELINES_DIR / 'baselines.json'}")
    return results


# =============================================================================
# STATS
# =============================================================================

def show_stats():
    """Show dataset statistics."""
    print("=" * 60)
    print("DATASET STATS")
    print("=" * 60)

    grid_path = GRID_DIR / "karnataka_grid.parquet"
    if grid_path.exists():
        grid = pd.read_parquet(grid_path)
        print(f"Grid cells: {len(grid)}")
        print(f"  Lat range: {grid['lat'].min():.2f} - {grid['lat'].max():.2f}")
        print(f"  Lon range: {grid['lon'].min():.2f} - {grid['lon'].max():.2f}")

    for split in ["train", "val", "test"]:
        path = DATA_DIR / f"{split}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            fire_rate = df["fire_binary"].mean()
            fire_weeks = df.groupby(["year", "week"])["fire_binary"].sum()
            print(f"\n{split.upper()}: {len(df)} rows")
            print(f"  Fire rate: {fire_rate:.3%}")
            print(f"  Year range: {df['year'].min()}-{df['year'].max()}")
            print(f"  Weeks with fire: {(fire_weeks > 0).sum()}/{len(fire_weeks)}")
            print(f"  Avg fires/week: {fire_weeks.mean():.1f}")
            print(f"  Features: {NUM_FEATURES}")

    baselines_path = BASELINES_DIR / "baselines.json"
    if baselines_path.exists():
        with open(baselines_path) as f:
            baselines = json.load(f)
        print(f"\nBASELINES (Precision@{K}):")
        for name, vals in sorted(baselines.items(), key=lambda x: -x[1].get("precision_at_50", 0)):
            print(f"  {name:30s} {vals['precision_at_50']:.4f}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="EcoFire data pipeline")
    parser.add_argument("--step", type=str, default="all",
                        choices=["all", "grid", "download", "firms", "era5", "ndvi",
                                 "join", "join-synthetic", "baselines", "stats"],
                        help="Pipeline step to run")
    args = parser.parse_args()

    if args.step == "stats":
        show_stats()
        return

    if args.step in ["all", "grid"]:
        build_grid()

    if args.step in ["all", "download", "firms"]:
        download_firms()

    if args.step in ["all", "download", "era5"]:
        download_era5()

    if args.step in ["all", "download", "ndvi"]:
        download_ndvi_gee()

    if args.step in ["all", "join"]:
        build_training_table(use_synthetic=False)

    if args.step == "join-synthetic":
        build_training_table(use_synthetic=True)

    if args.step in ["all", "baselines"]:
        run_baselines()


if __name__ == "__main__":
    main()
