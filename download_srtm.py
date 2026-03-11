#!/usr/bin/env python3
"""
Download SRTM 1-arc-second elevation tiles for Karnataka.
Processes them into elevation + slope arrays matching the grid.

Usage: python download_srtm.py
"""

import os
import zipfile
import numpy as np
import rasterio
from pathlib import Path

BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north
CACHE_DIR = Path("cache/srtm")
GRID_DIR = Path("grid")

# SRTM tiles covering Karnataka (1-degree tiles)
# Lat 11-18, Lon 73-78
TILES = []
for lat in range(11, 19):  # 11 through 18
    for lon in range(73, 79):  # 73 through 78
        TILES.append(f"N{lat:02d}E{lon:03d}")


def download_tiles():
    """Download SRTM tiles from USGS via Earthdata."""
    import requests

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("EARTHDATA_TOKEN")
    if not token:
        print("ERROR: EARTHDATA_TOKEN not set in environment.")
        print("Get token at: https://urs.earthdata.nasa.gov/")
        return False

    headers = {"Authorization": f"Bearer {token}"}

    for tile in TILES:
        hgt_file = CACHE_DIR / f"{tile}.hgt"
        if hgt_file.exists():
            print(f"  {tile}: cached")
            continue

        zip_file = CACHE_DIR / f"{tile}.SRTMGL1.hgt.zip"
        if not zip_file.exists():
            # SRTM GL1 — NASA Earthdata Cloud (old Data Pool retired Dec 2025)
            url = f"https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/{tile}.SRTMGL1.hgt/{tile}.SRTMGL1.hgt.zip"
            print(f"  {tile}: downloading...", end=" ", flush=True)

            resp = requests.get(url, headers=headers, timeout=120, allow_redirects=True)
            if resp.status_code == 200:
                zip_file.write_bytes(resp.content)
                print(f"{len(resp.content) / 1024 / 1024:.1f} MB")
            else:
                print(f"HTTP {resp.status_code} — skipping (may be ocean tile)")
                continue

        # Extract
        try:
            with zipfile.ZipFile(zip_file) as zf:
                zf.extractall(CACHE_DIR)
            print(f"  {tile}: extracted")
        except zipfile.BadZipFile:
            print(f"  {tile}: bad zip, removing")
            zip_file.unlink()

    return True


def process_for_grid():
    """Extract elevation and compute slope for grid cells."""
    import pandas as pd

    grid_path = GRID_DIR / "karnataka_grid.parquet"
    if not grid_path.exists():
        print("ERROR: Grid not built. Run: python prepare.py --step grid")
        return

    grid_df = pd.read_parquet(grid_path)
    lats = grid_df["lat"].values
    lons = grid_df["lon"].values

    print(f"Processing elevation for {len(grid_df)} grid cells...")

    elevations = np.full(len(grid_df), np.nan)
    slopes = np.full(len(grid_df), np.nan)

    # Load all available tiles into a dict
    tile_data = {}
    for tile in TILES:
        hgt_file = CACHE_DIR / f"{tile}.hgt"
        if hgt_file.exists():
            # SRTM HGT: 3601x3601 signed 16-bit big-endian
            data = np.fromfile(hgt_file, dtype=">i2").reshape(3601, 3601)
            data = data.astype(np.float32)
            data[data == -32768] = np.nan  # void fill
            # Parse tile name for bounds
            lat_base = int(tile[1:3])
            lon_base = int(tile[4:7])
            tile_data[(lat_base, lon_base)] = data

    print(f"  Loaded {len(tile_data)} SRTM tiles")

    if not tile_data:
        print("  No tiles available. Run download first.")
        return

    # Sample elevation at each grid cell
    for i in range(len(grid_df)):
        lat, lon = lats[i], lons[i]
        lat_base = int(np.floor(lat))
        lon_base = int(np.floor(lon))

        key = (lat_base, lon_base)
        if key not in tile_data:
            continue

        tile = tile_data[key]
        # Row/col within tile (SRTM: row 0 = north edge of tile)
        row = int((lat_base + 1 - lat) * 3600)
        col = int((lon - lon_base) * 3600)
        row = max(0, min(3600, row))
        col = max(0, min(3600, col))

        elevations[i] = tile[row, col]

        # Compute slope from neighbors (simple gradient)
        if 1 <= row <= 3599 and 1 <= col <= 3599:
            dz_dy = (tile[row - 1, col] - tile[row + 1, col]) / (2 * 30)  # 30m/pixel
            dz_dx = (tile[row, col + 1] - tile[row, col - 1]) / (2 * 30)
            slopes[i] = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

    # Fill NaNs with median
    valid_elev = ~np.isnan(elevations)
    valid_slope = ~np.isnan(slopes)
    print(f"  Valid elevation: {valid_elev.sum()}/{len(grid_df)}")
    print(f"  Valid slope: {valid_slope.sum()}/{len(grid_df)}")

    if valid_elev.sum() > 0:
        elevations[~valid_elev] = np.nanmedian(elevations)
    if valid_slope.sum() > 0:
        slopes[~valid_slope] = np.nanmedian(slopes)

    # Save
    output = {
        "elevation": elevations,
        "slope": slopes,
    }
    out_path = CACHE_DIR / "karnataka_elevation.npy"
    np.save(out_path, output)
    print(f"  Saved to {out_path}")
    print(f"  Elevation range: {np.nanmin(elevations):.0f} — {np.nanmax(elevations):.0f} m")
    print(f"  Slope range: {np.nanmin(slopes):.1f} — {np.nanmax(slopes):.1f} deg")


if __name__ == "__main__":
    print("=" * 60)
    print("SRTM ELEVATION DATA FOR KARNATAKA")
    print("=" * 60)

    if download_tiles():
        process_for_grid()
