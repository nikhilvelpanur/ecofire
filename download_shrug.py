#!/usr/bin/env python3
"""
Download and process SHRUG data for fire prediction.

Downloads settlement polygons, population census, night lights from
the SHRUG platform (devdatalab.org). Computes settlement distance,
population density, and nightlight intensity for each grid cell.

Usage: python download_shrug.py
"""

import os
import json
import zipfile
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from scipy.spatial import cKDTree

CACHE_DIR = Path("cache/shrug")
GRID_DIR = Path("grid")
BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north (Karnataka)
KARNATAKA_STATE_CODE = "29"


def fetch_download_urls():
    """Get pre-signed download URLs from SHRUG API."""
    print("Fetching SHRUG download URLs...")
    resp = requests.get("https://devdatalab.org/shrug_download/data", timeout=30)
    resp.raise_for_status()
    datasets = resp.json()

    urls = {}
    for item in datasets:
        label = item["table_short_label"]
        urls[label] = {
            "primary": item["primary_download"],
            "secondary": item["secondary_download"],
            "primary_type": item["primary_filetype"],
            "secondary_type": item["secondary_filetype"],
        }
    return urls


def download_file(url, dest_path, label=""):
    """Download a file with progress."""
    if dest_path.exists():
        print(f"  {label}: already downloaded ({dest_path.stat().st_size / 1024 / 1024:.1f} MB)")
        return True

    print(f"  {label}: downloading...", end=" ", flush=True)
    try:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))

        with open(dest_path, "wb") as f:
            downloaded = 0
            for chunk in resp.iter_content(chunk_size=8192 * 16):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r  {label}: {downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB ({pct:.0f}%)", end="", flush=True)

        print(f"\r  {label}: done ({dest_path.stat().st_size / 1024 / 1024:.1f} MB)")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def extract_zip(zip_path, extract_dir):
    """Extract zip file."""
    if not zip_path.exists():
        return False
    print(f"  Extracting {zip_path.name}...", end=" ", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print("done")
    return True


def download_shrug_datasets():
    """Download the SHRUG datasets we need."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    urls = fetch_download_urls()

    # Datasets to download
    targets = [
        ("Shrug Location Names and Additional Keys", "shrug-shrid-keys", "secondary"),  # CSV with spatial stats
        ("Population Census keys", "shrug-pc-keys", "secondary"),  # CSV: shrid → PC11 codes
        ("2011 Population Census Abstract", "shrug-pca11", "secondary"),  # CSV: population data
        ("VIIRS Night Lights (2012 - 2021)", "shrug-viirs", "secondary"),  # CSV: nightlights
        ("Shrid Polygons", "shrug-shrid-poly", "primary"),  # GPKG: polygon geometries
    ]

    for label, prefix, url_key in targets:
        if label not in urls:
            print(f"  WARNING: '{label}' not found in SHRUG API")
            continue

        url = urls[label][url_key]
        ext = "gpkg" if "gpkg" in url else "csv"
        zip_name = f"{prefix}-{ext}.zip"
        zip_path = CACHE_DIR / zip_name

        download_file(url, zip_path, label)
        extract_zip(zip_path, CACHE_DIR / prefix)


def load_shrid_keys():
    """Load SHRUG location keys with spatial stats (centroids)."""
    keys_dir = CACHE_DIR / "shrug-shrid-keys"
    if not keys_dir.exists():
        return None

    # Find the spatial stats / names CSV
    csv_files = list(keys_dir.rglob("*.csv"))
    print(f"  SHRID keys: found {len(csv_files)} CSV files")
    for f in csv_files:
        print(f"    {f.name} ({f.stat().st_size / 1024:.0f} KB)")

    # Load the main keys file (has lat/lon or spatial stats)
    for f in csv_files:
        if "spatial" in f.name.lower() or "names" in f.name.lower() or "key" in f.name.lower():
            df = pd.read_csv(f, low_memory=False)
            print(f"  Loaded {f.name}: {len(df)} rows, columns: {list(df.columns)[:15]}")
            return df

    # If no specific match, load all and concatenate
    if csv_files:
        df = pd.read_csv(csv_files[0], low_memory=False)
        print(f"  Loaded {csv_files[0].name}: {len(df)} rows, columns: {list(df.columns)[:15]}")
        return df

    return None


def load_pc_keys():
    """Load Population Census keys (shrid → state/district codes)."""
    keys_dir = CACHE_DIR / "shrug-pc-keys"
    if not keys_dir.exists():
        return None

    csv_files = list(keys_dir.rglob("*.csv"))
    print(f"  PC keys: found {len(csv_files)} CSV files")

    for f in csv_files:
        # Look for the PC11 village-level key
        if "pc11" in f.name.lower() and ("village" in f.name.lower() or "vd" in f.name.lower() or "town" not in f.name.lower()):
            df = pd.read_csv(f, low_memory=False)
            print(f"  Loaded {f.name}: {len(df)} rows")
            return df

    # Fallback: load first file
    if csv_files:
        df = pd.read_csv(csv_files[0], low_memory=False)
        print(f"  Loaded {csv_files[0].name}: {len(df)} rows, columns: {list(df.columns)[:15]}")
        return df

    return None


def load_population():
    """Load 2011 Population Census Abstract."""
    pca_dir = CACHE_DIR / "shrug-pca11"
    if not pca_dir.exists():
        return None

    csv_files = list(pca_dir.rglob("*.csv"))
    print(f"  PCA11: found {len(csv_files)} CSV files")
    for f in csv_files:
        print(f"    {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")

    if csv_files:
        df = pd.read_csv(csv_files[0], low_memory=False)
        print(f"  Loaded {csv_files[0].name}: {len(df)} rows, columns: {list(df.columns)[:15]}")
        return df
    return None


def load_nightlights():
    """Load VIIRS nightlights data."""
    viirs_dir = CACHE_DIR / "shrug-viirs"
    if not viirs_dir.exists():
        return None

    csv_files = list(viirs_dir.rglob("*.csv"))
    print(f"  VIIRS: found {len(csv_files)} CSV files")

    if csv_files:
        df = pd.read_csv(csv_files[0], low_memory=False)
        print(f"  Loaded {csv_files[0].name}: {len(df)} rows, columns: {list(df.columns)[:15]}")
        return df
    return None


def load_shrid_polygons():
    """Load SHRUG shrid polygon geometries."""
    poly_dir = CACHE_DIR / "shrug-shrid-poly"
    if not poly_dir.exists():
        return None

    # Look for GPKG first, then shapefile
    gpkg_files = list(poly_dir.rglob("*.gpkg"))
    shp_files = list(poly_dir.rglob("*.shp"))

    if gpkg_files:
        print(f"  Loading GPKG: {gpkg_files[0].name}...", end=" ", flush=True)
        gdf = gpd.read_file(gpkg_files[0], bbox=BBOX)
        print(f"{len(gdf)} features in Karnataka bbox")
        return gdf
    elif shp_files:
        print(f"  Loading SHP: {shp_files[0].name}...", end=" ", flush=True)
        gdf = gpd.read_file(shp_files[0], bbox=BBOX)
        print(f"{len(gdf)} features in Karnataka bbox")
        return gdf

    print("  WARNING: No polygon files found")
    return None


def compute_settlement_features(grid_df, settlement_coords, settlement_pops=None):
    """Compute distance to nearest settlement and population density for grid cells.

    Uses KD-tree for fast nearest-neighbor queries.
    """
    print("Computing settlement features...")

    grid_coords = np.column_stack([grid_df["lon"].values, grid_df["lat"].values])

    # Build KD-tree from settlement coordinates
    tree = cKDTree(settlement_coords)

    # Distance to nearest settlement (in degrees → km)
    # At Karnataka's latitude (~14°N), 1° lat ≈ 111km, 1° lon ≈ 108km
    distances, indices = tree.query(grid_coords, k=1)
    dist_km = distances * 110.0  # rough degree-to-km conversion

    print(f"  dist_to_settlement: min={dist_km.min():.2f}, max={dist_km.max():.2f}, "
          f"mean={dist_km.mean():.2f} km")

    result = {"dist_to_settlement_km": dist_km}

    # Distance to nearest town (population > 5000) if we have population data
    if settlement_pops is not None:
        town_mask = settlement_pops >= 5000
        if town_mask.sum() > 0:
            town_coords = settlement_coords[town_mask]
            town_tree = cKDTree(town_coords)
            town_dist, _ = town_tree.query(grid_coords, k=1)
            result["dist_to_town_km"] = town_dist * 110.0
            print(f"  dist_to_town: min={result['dist_to_town_km'].min():.2f}, "
                  f"max={result['dist_to_town_km'].max():.2f}, "
                  f"mean={result['dist_to_town_km'].mean():.2f} km")

    # Population within 5km radius
    if settlement_pops is not None:
        radius_deg = 5.0 / 110.0  # 5km in degrees
        pop_5km = np.zeros(len(grid_df))
        neighbors_list = tree.query_ball_point(grid_coords, r=radius_deg)
        for i, neighbors in enumerate(neighbors_list):
            if neighbors:
                pop_5km[i] = settlement_pops[neighbors].sum()
        result["pop_within_5km"] = pop_5km
        print(f"  pop_within_5km: min={pop_5km.min():.0f}, max={pop_5km.max():.0f}, "
              f"mean={pop_5km.mean():.0f}")

    # Number of settlements within 5km
    n_settlements_5km = np.array([len(n) for n in neighbors_list]) if settlement_pops is not None else None
    if n_settlements_5km is not None:
        result["n_settlements_5km"] = n_settlements_5km
        print(f"  n_settlements_5km: min={n_settlements_5km.min()}, max={n_settlements_5km.max()}, "
              f"mean={n_settlements_5km.mean():.1f}")

    return result


def compute_nightlight_features(grid_df, settlement_coords, nightlight_values):
    """Compute nightlight intensity near each grid cell using KD-tree interpolation."""
    print("Computing nightlight features...")

    grid_coords = np.column_stack([grid_df["lon"].values, grid_df["lat"].values])
    tree = cKDTree(settlement_coords)

    # Average nightlight of settlements within 3km
    radius_deg = 3.0 / 110.0
    nightlight_3km = np.zeros(len(grid_df))
    neighbors_list = tree.query_ball_point(grid_coords, r=radius_deg)

    for i, neighbors in enumerate(neighbors_list):
        if neighbors:
            vals = nightlight_values[neighbors]
            valid = vals[~np.isnan(vals)]
            if len(valid) > 0:
                nightlight_3km[i] = valid.mean()

    print(f"  nightlight_3km: min={nightlight_3km.min():.2f}, max={nightlight_3km.max():.2f}, "
          f"mean={nightlight_3km.mean():.2f}")

    return nightlight_3km


def process_shrug():
    """Main processing: load SHRUG data, compute features, update grid."""

    print("\n" + "=" * 60)
    print("PROCESSING SHRUG DATA")
    print("=" * 60)

    # Load grid
    grid_df = pd.read_parquet(GRID_DIR / "karnataka_grid.parquet")
    print(f"\nGrid: {len(grid_df)} cells")

    # --- Load polygon geometries (settlement boundaries) ---
    print("\n--- Loading SHRUG polygon geometries ---")
    polygons = load_shrid_polygons()
    if polygons is None or len(polygons) == 0:
        print("ERROR: Could not load polygon geometries.")
        return

    # Compute centroids
    centroids = polygons.geometry.centroid
    settlement_coords = np.column_stack([centroids.x.values, centroids.y.values])

    # Filter to Karnataka bbox
    west, south, east, north = BBOX
    valid = (
        (settlement_coords[:, 0] >= west) & (settlement_coords[:, 0] <= east) &
        (settlement_coords[:, 1] >= south) & (settlement_coords[:, 1] <= north)
    )
    settlement_coords = settlement_coords[valid]
    polygons_ka = polygons[valid].reset_index(drop=True)
    print(f"  Settlements in Karnataka bbox: {len(polygons_ka)}")

    # --- Link population via shrid2 ---
    print("\n--- Linking population data ---")
    pop_df = pd.read_csv(
        CACHE_DIR / "shrug-pca11" / "pc11_pca_clean_shrid.csv",
        usecols=["shrid2", "pc11_pca_tot_p"],
        low_memory=False,
    )
    print(f"  Population records: {len(pop_df)}")

    pop_merged = polygons_ka[["shrid2"]].merge(pop_df, on="shrid2", how="left")
    settlement_pops = pop_merged["pc11_pca_tot_p"].fillna(0).values
    linked = (settlement_pops > 0).sum()
    print(f"  Population linked: {linked}/{len(polygons_ka)} ({linked/len(polygons_ka)*100:.1f}%)")
    print(f"  Pop range: {settlement_pops[settlement_pops > 0].min():.0f} — {settlement_pops.max():.0f}")

    # --- Link VIIRS nightlights via shrid2 ---
    print("\n--- Linking nightlight data ---")
    viirs_shrid_path = CACHE_DIR / "shrug-viirs" / "viirs_annual_shrid.csv"
    if viirs_shrid_path.exists():
        viirs_df = pd.read_csv(viirs_shrid_path, low_memory=False)
        print(f"  VIIRS records: {len(viirs_df)}, columns: {list(viirs_df.columns)[:8]}")

        # Use most recent year
        if "year" in viirs_df.columns:
            latest_year = viirs_df["year"].max()
            viirs_latest = viirs_df[viirs_df["year"] == latest_year][["shrid2", "viirs_annual_mean"]].copy()
            print(f"  Using year {latest_year}: {len(viirs_latest)} records")
        else:
            viirs_latest = viirs_df[["shrid2", "viirs_annual_mean"]].copy()

        nl_merged = polygons_ka[["shrid2"]].merge(viirs_latest, on="shrid2", how="left")
        nightlight_values = nl_merged["viirs_annual_mean"].fillna(0).values.astype(np.float64)
        nl_linked = (nightlight_values > 0).sum()
        print(f"  Nightlights linked: {nl_linked}/{len(polygons_ka)} ({nl_linked/len(polygons_ka)*100:.1f}%)")
    else:
        print("  WARNING: viirs_annual_shrid.csv not found")
        nightlight_values = None

    # --- Compute features ---
    features = compute_settlement_features(grid_df, settlement_coords, settlement_pops)

    # Nightlights
    if nightlight_values is not None:
        features["nightlight_mean"] = compute_nightlight_features(
            grid_df, settlement_coords, nightlight_values
        )

    # --- Update grid ---
    print("\n--- Updating grid ---")
    for feat_name, feat_values in features.items():
        grid_df[feat_name] = feat_values
        print(f"  Added {feat_name}: mean={feat_values.mean():.3f}, std={feat_values.std():.3f}")

    # Save updated grid
    out_path = GRID_DIR / "karnataka_grid.parquet"
    grid_df.to_parquet(out_path, index=False)
    print(f"\nSaved updated grid: {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"Grid columns: {list(grid_df.columns)}")

    # Print summary
    print("\n" + "=" * 60)
    print("SHRUG INTEGRATION SUMMARY")
    print("=" * 60)
    print(f"Settlements loaded: {len(settlement_coords)}")
    print(f"Grid cells updated: {len(grid_df)}")
    print(f"New features: {list(features.keys())}")

    if "dist_to_settlement_km" in features:
        d = features["dist_to_settlement_km"]
        print(f"\nSettlement distance distribution:")
        for pct in [10, 25, 50, 75, 90]:
            print(f"  {pct}th percentile: {np.percentile(d, pct):.2f} km")


if __name__ == "__main__":
    print("=" * 60)
    print("SHRUG DATA DOWNLOAD & PROCESSING")
    print("=" * 60)

    print("\n--- Step 1: Download SHRUG datasets ---")
    download_shrug_datasets()

    print("\n--- Step 2: Process and compute features ---")
    process_shrug()
