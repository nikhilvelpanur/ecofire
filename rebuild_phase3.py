#!/usr/bin/env python3
"""
Phase 3 Rebuild Pipeline: Integrate ERA5-Land, SMAP, and CEMS FWI.

Replaces ERA5 (30km) weather with ERA5-Land (9km) and adds:
- Soil moisture at 4 depths (swvl1-4) from ERA5-Land
- Soil temperature (stl1) from ERA5-Land
- Leaf area index (lai_hv, lai_lv) from ERA5-Land
- Surface soil moisture (SMAP) — mean + min per month
- Fire danger indices (FWI, FFMC, DMC, DC, ISI, BUI) from CEMS

Input:  cache/era5land/, cache/smap/, cache/fwi/, data/{train,val,test}.parquet
Output: data/{train,val,test}.parquet (overwritten with ~40 features)

Usage: python3 rebuild_phase3.py
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator

CACHE_DIR = Path("cache")
DATA_DIR = Path("data")
GRID_DIR = Path("grid")
BBOX = (73.8, 11.3, 78.7, 18.6)  # west, south, east, north

# Old ERA5 weather columns to drop (replaced by ERA5-Land)
OLD_ERA5_COLS = [
    "temp_max_c", "temp_mean_c", "rh_mean", "wind_speed_mean",
    "vpd_mean", "days_no_rain", "precip_sum_mm", "precip_cumul_30d",
]


def load_grid():
    """Load the 40K cell grid."""
    grid_df = pd.read_parquet(GRID_DIR / "karnataka_grid.parquet")
    # Filter to cells in training data
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=["cell_id"])
    val = pd.read_parquet(DATA_DIR / "val.parquet", columns=["cell_id"])
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=["cell_id"])
    all_cells = set(train["cell_id"].unique()) | set(val["cell_id"].unique()) | set(test["cell_id"].unique())
    grid_df = grid_df[grid_df["cell_id"].isin(all_cells)].reset_index(drop=True)
    print(f"Grid: {len(grid_df)} cells")
    return grid_df


# =============================================================================
# ERA5-Land Processing (replaces ERA5 + adds soil/LAI)
# =============================================================================

def process_era5land(grid_df):
    """Process ERA5-Land NetCDF → cell-week weather + soil + LAI features.

    Same interpolation pattern as existing ERA5 in prepare.py but at 9km
    resolution and with additional variables.
    """
    print("\n" + "=" * 60)
    print("PROCESSING ERA5-LAND (9km)")
    print("=" * 60)

    era5_dir = CACHE_DIR / "era5land"
    month_dirs = sorted([d for d in era5_dir.iterdir()
                         if d.is_dir() and d.name.startswith("era5land_")])

    if not month_dirs:
        print("  No ERA5-Land files found.")
        return pd.DataFrame()

    cell_lats = grid_df["lat"].values
    cell_lons = grid_df["lon"].values
    cell_ids = grid_df["cell_id"].values
    n_cells = len(cell_ids)
    pts = np.column_stack([cell_lats, cell_lons])

    all_monthly = []

    for month_dir in month_dirs:
        nc_files = sorted(month_dir.glob("*.nc"))
        if not nc_files:
            print(f"  {month_dir.name}: no NC files, skip")
            continue

        # ERA5-Land from CDS v2: single file (data_0.nc) or split files
        # Try single file first, fall back to split
        try:
            ds = nc.Dataset(str(nc_files[0]))
        except Exception as e:
            print(f"  {month_dir.name}: error: {e}")
            continue

        era5_lats = ds.variables["latitude"][:]
        era5_lons = ds.variables["longitude"][:]

        time_var = "valid_time" if "valid_time" in ds.variables else "time"
        times = nc.num2date(ds.variables[time_var][:],
                           ds.variables[time_var].units)

        # Sort lats ascending for RegularGridInterpolator
        lat_order = np.argsort(era5_lats)
        era5_lats_sorted = era5_lats[lat_order]

        # Read all variables — shape: (time, lat, lon)
        def read_var(name, ds_obj=ds, convert_k=False, scale=1.0):
            if name not in ds_obj.variables:
                return None
            data = ds_obj.variables[name][:, lat_order, :]
            if convert_k:
                data = data - 273.15
            return data * scale

        t2m = read_var("t2m", convert_k=True)
        d2m = read_var("d2m", convert_k=True)
        u10 = read_var("u10")
        v10 = read_var("v10")
        tp = read_var("tp", scale=1000)  # m → mm

        # New ERA5-Land variables
        swvl1 = read_var("swvl1")  # soil moisture layer 1 (0-7cm)
        swvl2 = read_var("swvl2")  # layer 2 (7-28cm)
        swvl3 = read_var("swvl3")  # layer 3 (28-100cm)
        swvl4 = read_var("swvl4")  # layer 4 (100-289cm)
        stl1 = read_var("stl1", convert_k=True)  # soil temp level 1
        lai_hv = read_var("lai_hv")  # leaf area index high veg
        lai_lv = read_var("lai_lv")  # leaf area index low veg

        ds.close()

        # Handle split files (accum file for precip)
        if tp is None and len(nc_files) > 1:
            for f in nc_files[1:]:
                try:
                    ds2 = nc.Dataset(str(f))
                    if "tp" in ds2.variables:
                        tp = ds2.variables["tp"][:, lat_order, :] * 1000
                    ds2.close()
                except:
                    pass
        if tp is None:
            tp = np.zeros_like(t2m)

        # Derived variables (same as existing ERA5 pipeline)
        ws = np.sqrt(u10**2 + v10**2)
        rh = 100 * np.exp(17.625 * d2m / (243.04 + d2m)) / np.exp(17.625 * t2m / (243.04 + t2m))
        rh = np.clip(rh, 0, 100)
        es = 0.6108 * np.exp(17.27 * t2m / (t2m + 237.3))
        ea = 0.6108 * np.exp(17.27 * d2m / (d2m + 237.3))
        vpd = np.clip(es - ea, 0, None)

        n_ts = len(times)
        print(f"  {month_dir.name}: {n_ts} timesteps → {n_cells} cells...", end=" ", flush=True)

        # Interpolate all variables to grid cells per timestep
        years_arr = np.empty(n_ts * n_cells, dtype=np.int16)
        weeks_arr = np.empty(n_ts * n_cells, dtype=np.int8)
        vals = {name: np.empty(n_ts * n_cells, dtype=np.float32)
                for name in ["temp", "rh", "ws", "tp", "vpd",
                             "swvl1", "swvl2", "swvl3", "swvl4",
                             "stl1", "lai_hv", "lai_lv"]}

        var_data = {
            "temp": t2m, "rh": rh, "ws": ws, "tp": tp, "vpd": vpd,
            "swvl1": swvl1, "swvl2": swvl2, "swvl3": swvl3, "swvl4": swvl4,
            "stl1": stl1, "lai_hv": lai_hv, "lai_lv": lai_lv,
        }

        for t_idx in range(n_ts):
            t = times[t_idx]
            dt = datetime(t.year, t.month, t.day, t.hour)
            iso = dt.isocalendar()

            sl = slice(t_idx * n_cells, (t_idx + 1) * n_cells)
            years_arr[sl] = iso.year
            weeks_arr[sl] = iso.week

            for name, data in var_data.items():
                if data is not None:
                    interp = RegularGridInterpolator(
                        (era5_lats_sorted, era5_lons), data[t_idx],
                        method="linear", bounds_error=False, fill_value=None
                    )
                    vals[name][sl] = interp(pts).astype(np.float32)
                else:
                    vals[name][sl] = np.nan

        # Build monthly dataframe
        month_df = pd.DataFrame({
            "cell_id": np.tile(cell_ids, n_ts),
            "year": years_arr,
            "week": weeks_arr,
            **{k: v for k, v in vals.items()},
        })

        # Aggregate to weekly
        agg_dict = {
            "temp": [("temp_max_c", "max"), ("temp_sum", "sum"), ("temp_count", "count")],
            "rh": [("rh_sum", "sum")],
            "ws": [("ws_sum", "sum")],
            "tp": [("tp_sum", "sum"), ("tp_dry", lambda x: (x < 0.1).sum())],
            "vpd": [("vpd_sum", "sum")],
            "swvl1": [("swvl1_sum", "sum")],
            "swvl2": [("swvl2_sum", "sum")],
            "swvl3": [("swvl3_sum", "sum")],
            "swvl4": [("swvl4_sum", "sum")],
            "stl1": [("stl1_sum", "sum")],
            "lai_hv": [("lai_hv_sum", "sum")],
            "lai_lv": [("lai_lv_sum", "sum")],
        }

        agg_flat = {}
        for col, aggs in agg_dict.items():
            for out_name, func in aggs:
                agg_flat[out_name] = (col, func)

        month_weekly = month_df.groupby(["cell_id", "year", "week"]).agg(**agg_flat).reset_index()
        all_monthly.append(month_weekly)
        print("done")

    if not all_monthly:
        return pd.DataFrame()

    print(f"  Combining {len(all_monthly)} months...")
    combined = pd.concat(all_monthly, ignore_index=True)

    # Re-aggregate weeks that span months
    re_agg = {
        "temp_max_c": ("temp_max_c", "max"),
        "temp_sum": ("temp_sum", "sum"),
        "temp_count": ("temp_count", "sum"),
        "rh_sum": ("rh_sum", "sum"),
        "ws_sum": ("ws_sum", "sum"),
        "tp_sum": ("tp_sum", "sum"),
        "tp_dry": ("tp_dry", "sum"),
        "vpd_sum": ("vpd_sum", "sum"),
        "swvl1_sum": ("swvl1_sum", "sum"),
        "swvl2_sum": ("swvl2_sum", "sum"),
        "swvl3_sum": ("swvl3_sum", "sum"),
        "swvl4_sum": ("swvl4_sum", "sum"),
        "stl1_sum": ("stl1_sum", "sum"),
        "lai_hv_sum": ("lai_hv_sum", "sum"),
        "lai_lv_sum": ("lai_lv_sum", "sum"),
    }
    weekly = combined.groupby(["cell_id", "year", "week"]).agg(**re_agg).reset_index()

    # Compute means from sums/counts
    cnt = weekly["temp_count"]
    weekly["temp_mean_c"] = weekly["temp_sum"] / cnt
    weekly["rh_mean"] = weekly["rh_sum"] / cnt
    weekly["wind_speed_mean"] = weekly["ws_sum"] / cnt
    weekly["vpd_mean"] = weekly["vpd_sum"] / cnt
    weekly["precip_sum_mm"] = weekly["tp_sum"]
    weekly["days_no_rain"] = weekly["tp_dry"] / cnt * 7
    weekly["swvl1"] = weekly["swvl1_sum"] / cnt
    weekly["swvl2"] = weekly["swvl2_sum"] / cnt
    weekly["swvl3"] = weekly["swvl3_sum"] / cnt
    weekly["swvl4"] = weekly["swvl4_sum"] / cnt
    weekly["stl1"] = weekly["stl1_sum"] / cnt
    weekly["lai_hv"] = weekly["lai_hv_sum"] / cnt
    weekly["lai_lv"] = weekly["lai_lv_sum"] / cnt

    # Drop intermediate columns
    weekly = weekly.drop(columns=[
        "temp_sum", "temp_count", "rh_sum", "ws_sum", "tp_sum",
        "tp_dry", "vpd_sum", "swvl1_sum", "swvl2_sum", "swvl3_sum",
        "swvl4_sum", "stl1_sum", "lai_hv_sum", "lai_lv_sum",
    ])

    # Rolling 30-day precipitation (4-week rolling sum)
    weekly = weekly.sort_values(["cell_id", "year", "week"])
    weekly["precip_cumul_30d"] = weekly.groupby("cell_id")["precip_sum_mm"].transform(
        lambda x: x.rolling(4, min_periods=1).sum()
    )

    print(f"  ERA5-Land features: {len(weekly)} cell-weeks, "
          f"{len([c for c in weekly.columns if c not in ('cell_id', 'year', 'week')])} variables")
    return weekly


# =============================================================================
# SMAP Soil Moisture
# =============================================================================

def process_smap(grid_df):
    """Process SMAP monthly parquets → cell-week soil moisture."""
    print("\n" + "=" * 60)
    print("PROCESSING SMAP SOIL MOISTURE")
    print("=" * 60)

    smap_dir = CACHE_DIR / "smap"
    smap_files = sorted(smap_dir.glob("smap_*.parquet"))

    if not smap_files:
        print("  No SMAP files found.")
        return pd.DataFrame()

    all_months = []
    for f in smap_files:
        df = pd.read_parquet(f)
        all_months.append(df)

    smap_monthly = pd.concat(all_months, ignore_index=True)
    print(f"  Loaded {len(smap_files)} months, {len(smap_monthly)} rows")

    valid = (~smap_monthly["soil_moisture_mean"].isna()).sum()
    print(f"  Valid values: {valid}/{len(smap_monthly)} ({100*valid/len(smap_monthly):.1f}%)")

    # Rename for clarity
    smap_monthly = smap_monthly.rename(columns={
        "soil_moisture_mean": "smap_sm_mean",
        "soil_moisture_min": "smap_sm_min",
    })

    # SMAP is monthly — we'll merge by (cell_id, year, month) then forward-fill
    # First, add month to weekly data during merge step
    print(f"  SMAP features ready: smap_sm_mean, smap_sm_min")
    return smap_monthly[["cell_id", "year", "month", "smap_sm_mean", "smap_sm_min"]]


# =============================================================================
# CEMS FWI Fire Danger Indices
# =============================================================================

def process_fwi(grid_df):
    """Process CEMS FWI GRIB files → cell-week fire danger indices."""
    import cfgrib

    print("\n" + "=" * 60)
    print("PROCESSING CEMS FWI (Fire Danger Indices)")
    print("=" * 60)

    fwi_dir = CACHE_DIR / "fwi"
    month_dirs = sorted([d for d in fwi_dir.iterdir()
                         if d.is_dir() and d.name.startswith("fwi_")])

    if not month_dirs:
        print("  No FWI files found.")
        return pd.DataFrame()

    cell_lats = grid_df["lat"].values
    cell_lons = grid_df["lon"].values
    cell_ids = grid_df["cell_id"].values
    n_cells = len(cell_ids)
    pts = np.column_stack([cell_lats, cell_lons])

    # FWI variable mapping: GRIB name → output name
    var_map = {
        "fwinx": "fwi",
        "ffmcode": "ffmc",
        "dufmcode": "dmc",
        "drtcode": "dc",
        "infsinx": "isi",
        "fbupinx": "bui",
    }

    all_monthly = []

    for month_dir in month_dirs:
        # Find GRIB file (saved as .nc or .grib)
        grib_files = list(month_dir.glob("data.*"))
        if not grib_files:
            grib_files = list(month_dir.glob("*.grib")) + list(month_dir.glob("*.nc"))
        if not grib_files:
            print(f"  {month_dir.name}: no data files, skip")
            continue

        grib_path = str(grib_files[0])
        print(f"  {month_dir.name}: reading...", end=" ", flush=True)

        try:
            datasets = cfgrib.open_datasets(grib_path)
            if not datasets:
                print("empty")
                continue
            ds = datasets[0]
        except Exception as e:
            print(f"error: {e}")
            continue

        # Crop to Karnataka bbox (with margin)
        west, south, east, north = BBOX
        fwi_lats = ds.latitude.values
        fwi_lons = ds.longitude.values

        # FWI global grid: lats descending (90 to -90), lons 0 to 359.75
        # Crop: lat slice descending, lon slice ascending
        lat_mask = (fwi_lats >= south - 0.5) & (fwi_lats <= north + 0.5)
        lon_mask = (fwi_lons >= west - 0.5) & (fwi_lons <= east + 0.5)

        crop_lats = fwi_lats[lat_mask]
        crop_lons = fwi_lons[lon_mask]

        # Sort lats ascending for interpolator
        lat_sort = np.argsort(crop_lats)
        crop_lats_sorted = crop_lats[lat_sort]

        times = ds.time.values  # daily timestamps
        n_days = len(times)

        # Interpolate each day to grid cells
        day_results = {name: np.empty(n_days * n_cells, dtype=np.float32)
                       for name in var_map.values()}
        years_arr = np.empty(n_days * n_cells, dtype=np.int16)
        weeks_arr = np.empty(n_days * n_cells, dtype=np.int8)

        for d_idx in range(n_days):
            t = pd.Timestamp(times[d_idx])
            iso = t.isocalendar()

            sl = slice(d_idx * n_cells, (d_idx + 1) * n_cells)
            years_arr[sl] = iso.year
            weeks_arr[sl] = iso.week

            for grib_name, out_name in var_map.items():
                if grib_name in ds.data_vars:
                    # Extract cropped data for this day
                    data_2d = ds[grib_name].values[d_idx]
                    cropped = data_2d[np.ix_(lat_mask, lon_mask)]
                    cropped_sorted = cropped[lat_sort, :]

                    interp = RegularGridInterpolator(
                        (crop_lats_sorted, crop_lons), cropped_sorted,
                        method="linear", bounds_error=False, fill_value=None
                    )
                    day_results[out_name][sl] = interp(pts).astype(np.float32)
                else:
                    day_results[out_name][sl] = np.nan

        ds.close()

        # Build daily dataframe, aggregate to weekly
        day_df = pd.DataFrame({
            "cell_id": np.tile(cell_ids, n_days),
            "year": years_arr,
            "week": weeks_arr,
            **day_results,
        })

        # Weekly aggregation: mean for indices, max for FWI (worst-case danger)
        week_agg = day_df.groupby(["cell_id", "year", "week"]).agg(
            fwi_mean=("fwi", "mean"),
            fwi_max=("fwi", "max"),
            ffmc_mean=("ffmc", "mean"),
            dmc_mean=("dmc", "mean"),
            dc_mean=("dc", "mean"),
            isi_mean=("isi", "mean"),
            bui_mean=("bui", "mean"),
        ).reset_index()

        all_monthly.append(week_agg)
        print(f"{n_days} days → {len(week_agg)} cell-weeks")

    if not all_monthly:
        return pd.DataFrame()

    print(f"  Combining {len(all_monthly)} months...")
    combined = pd.concat(all_monthly, ignore_index=True)

    # Re-aggregate weeks spanning months (weighted by count not needed — just mean of means)
    # For max, take max. For means, take mean (approximately correct for equal-day months).
    weekly = combined.groupby(["cell_id", "year", "week"]).agg(
        fwi_mean=("fwi_mean", "mean"),
        fwi_max=("fwi_max", "max"),
        ffmc_mean=("ffmc_mean", "mean"),
        dmc_mean=("dmc_mean", "mean"),
        dc_mean=("dc_mean", "mean"),
        isi_mean=("isi_mean", "mean"),
        bui_mean=("bui_mean", "mean"),
    ).reset_index()

    print(f"  FWI features: {len(weekly)} cell-weeks, 7 variables")
    return weekly


# =============================================================================
# Rebuild Train/Val/Test
# =============================================================================

def add_month_from_week(df):
    """Vectorized: compute month from ISO year+week for SMAP merge."""
    # Build lookup table for all (year, week) combos in data
    yw = df[["year", "week"]].drop_duplicates()
    months = []
    for _, row in yw.iterrows():
        try:
            dt = datetime.strptime(f"{int(row['year'])}-W{int(row['week']):02d}-1", "%G-W%V-%u")
            months.append(dt.month)
        except:
            months.append(1)
    yw["_month"] = months
    return df.merge(yw, on=["year", "week"], how="left")


def rebuild():
    """Main rebuild: merge new features into existing parquets."""
    print("\n" + "=" * 60)
    print("PHASE 3 REBUILD — ERA5-Land + SMAP + FWI")
    print("=" * 60)

    grid_df = load_grid()

    # Process all three data sources
    era5land_weekly = process_era5land(grid_df)
    smap_monthly = process_smap(grid_df)
    fwi_weekly = process_fwi(grid_df)

    # Rebuild each split
    for split in ["train", "val", "test"]:
        path = DATA_DIR / f"{split}.parquet"
        if not path.exists():
            print(f"  {split}: not found, skip")
            continue

        print(f"\n  Rebuilding {split}...")
        df = pd.read_parquet(path)
        n_before = len(df.columns)
        print(f"    Loaded: {len(df)} rows, {n_before} cols")

        # 1. Drop old ERA5 weather columns
        cols_to_drop = [c for c in OLD_ERA5_COLS if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        print(f"    Dropped {len(cols_to_drop)} old ERA5 columns")

        # 2. Merge ERA5-Land weather + soil + LAI
        if len(era5land_weekly) > 0:
            merge_cols = [c for c in era5land_weekly.columns if c not in ("cell_id", "year", "week")]
            df = df.merge(
                era5land_weekly[["cell_id", "year", "week"] + merge_cols],
                on=["cell_id", "year", "week"],
                how="left"
            )
            filled = df[merge_cols[0]].notna().sum()
            print(f"    ERA5-Land merged: {filled}/{len(df)} rows matched ({100*filled/len(df):.1f}%)")

        # 3. Merge SMAP (monthly → join via month)
        if len(smap_monthly) > 0:
            df = add_month_from_week(df)
            df = df.merge(
                smap_monthly.rename(columns={"month": "_month"}),
                on=["cell_id", "year", "_month"],
                how="left"
            )
            df = df.drop(columns=["_month"])
            filled = df["smap_sm_mean"].notna().sum()
            print(f"    SMAP merged: {filled}/{len(df)} rows matched ({100*filled/len(df):.1f}%)")

        # 4. Merge FWI
        if len(fwi_weekly) > 0:
            fwi_cols = [c for c in fwi_weekly.columns if c not in ("cell_id", "year", "week")]
            df = df.merge(
                fwi_weekly[["cell_id", "year", "week"] + fwi_cols],
                on=["cell_id", "year", "week"],
                how="left"
            )
            filled = df["fwi_mean"].notna().sum()
            print(f"    FWI merged: {filled}/{len(df)} rows matched ({100*filled/len(df):.1f}%)")

        n_after = len(df.columns)
        print(f"    Final: {len(df)} rows, {n_after} cols ({n_after - n_before + len(cols_to_drop)} new)")

        # Save backup first
        backup_path = DATA_DIR / f"{split}_pre_phase3.parquet"
        if not backup_path.exists():
            os.rename(path, backup_path)
            print(f"    Backup: {backup_path.name}")

        df.to_parquet(path, index=False)
        size_mb = path.stat().st_size / 1024 / 1024
        print(f"    Saved: {path} ({size_mb:.1f} MB)")

    # Print final feature list
    final = pd.read_parquet(DATA_DIR / "train.parquet", columns=None).columns.tolist()
    print(f"\n  FINAL FEATURES ({len(final)}):")
    for i, c in enumerate(final):
        print(f"    {i+1:2d}. {c}")


if __name__ == "__main__":
    rebuild()
