#!/usr/bin/env python3
"""
Download ESA WorldCover 2021 tiles for Karnataka and compute forest fraction per grid cell.

WorldCover 2021 is freely available at 10m resolution.
Class 10 = Tree cover. We compute fraction of tree cover within each 1km grid cell.

Usage: python download_worldcover.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north
CACHE_DIR = Path("cache/lulc")
GRID_DIR = Path("grid")

# WorldCover 2021 tiles are 3x3 degree
# Karnataka spans lat 11-19, lon 73-79
# Tiles needed: S3 bucket keys
# Format: ESA_WorldCover_10m_2021_v200_{N|S}{lat}_{E|W}{lon}_Map.tif
# Tile origins are at multiples of 3
TILE_LATS = [9, 12, 15, 18]   # tiles at N09, N12, N15, N18 cover our bbox
TILE_LONS = [72, 75, 78]       # tiles at E072, E075, E078


def download_tiles():
    """Download WorldCover tiles from ESA S3 bucket."""
    import requests

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    base_url = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"

    for lat in TILE_LATS:
        for lon in TILE_LONS:
            tile_name = f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif"
            tile_path = CACHE_DIR / tile_name

            if tile_path.exists():
                print(f"  {tile_name}: cached ({tile_path.stat().st_size / 1024 / 1024:.0f} MB)")
                continue

            url = f"{base_url}/{tile_name}"
            print(f"  {tile_name}: downloading...", end=" ", flush=True)

            try:
                resp = requests.get(url, timeout=300, stream=True)
                if resp.status_code == 200:
                    with open(tile_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                    print(f"{tile_path.stat().st_size / 1024 / 1024:.0f} MB")
                else:
                    print(f"HTTP {resp.status_code}")
            except Exception as e:
                print(f"failed: {e}")

    return True


def compute_forest_fraction():
    """Compute forest fraction for each grid cell from WorldCover tiles."""
    import rasterio
    from rasterio.windows import from_bounds

    grid_path = GRID_DIR / "karnataka_grid.parquet"
    if not grid_path.exists():
        print("ERROR: Grid not built. Run: python prepare.py --step grid")
        return

    grid_df = pd.read_parquet(grid_path)
    print(f"Computing forest fraction for {len(grid_df)} grid cells...")

    # Grid resolution in degrees (~1km)
    half_lat = 0.009 / 2
    half_lon = 0.0095 / 2

    # Load all tiles
    tiles = []
    for f in CACHE_DIR.glob("ESA_WorldCover_*.tif"):
        tiles.append(rasterio.open(f))

    if not tiles:
        print("  No WorldCover tiles found. Run download first.")
        return

    print(f"  Loaded {len(tiles)} WorldCover tiles")

    forest_fractions = np.full(len(grid_df), np.nan)
    lats = grid_df["lat"].values
    lons = grid_df["lon"].values

    batch_size = 1000
    for start in range(0, len(grid_df), batch_size):
        end = min(start + batch_size, len(grid_df))
        if start % 10000 == 0:
            print(f"  Processing cells {start}-{end}...")

        for i in range(start, end):
            lat, lon = lats[i], lons[i]
            cell_west = lon - half_lon
            cell_east = lon + half_lon
            cell_south = lat - half_lat
            cell_north = lat + half_lat

            for tile in tiles:
                if (cell_west >= tile.bounds.left and cell_east <= tile.bounds.right and
                    cell_south >= tile.bounds.bottom and cell_north <= tile.bounds.top):
                    try:
                        window = from_bounds(cell_west, cell_south, cell_east, cell_north,
                                           tile.transform)
                        data = tile.read(1, window=window)
                        if data.size > 0:
                            # Class 10 = Tree cover
                            forest_fractions[i] = (data == 10).sum() / max(data.size, 1)
                    except Exception:
                        pass
                    break

    # Close tiles
    for t in tiles:
        t.close()

    # Fill NaNs
    valid = ~np.isnan(forest_fractions)
    print(f"  Valid cells: {valid.sum()}/{len(grid_df)}")
    forest_fractions[~valid] = 0.0

    # Stats
    print(f"  Forest fraction: mean={np.mean(forest_fractions):.3f}, "
          f"median={np.median(forest_fractions):.3f}")
    print(f"  Cells with >20% forest: {(forest_fractions > 0.2).sum()}")
    print(f"  Cells with >50% forest: {(forest_fractions > 0.5).sum()}")

    # Save
    out_path = CACHE_DIR / "karnataka_forest_mask.npy"
    np.save(out_path, forest_fractions)
    print(f"  Saved to {out_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("ESA WORLDCOVER — FOREST FRACTION FOR KARNATAKA")
    print("=" * 60)

    if download_tiles():
        compute_forest_fraction()
