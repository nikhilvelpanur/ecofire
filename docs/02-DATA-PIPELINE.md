# 02 — Data Pipeline

## Overview

Five independent data sources are downloaded, cached, and joined into a single training dataset at the (cell_id, year, week) grain. The pipeline is implemented in `prepare.py` (53KB, ~1200 lines) and several download scripts.

```
NASA FIRMS ──┐
ERA5/CDS ────┤
SRTM GL1 ────┼──→ prepare.py ──→ train.parquet (444MB, 10.44M rows)
WorldCover ──┤                   val.parquet   (46MB, 1.04M rows)
Sentinel-2 ──┘                   test.parquet  (43MB, 1.04M rows)
```

## Data Source 1: NASA FIRMS (Ground Truth)

**What:** Satellite fire detections — thermal anomalies detected by MODIS and VIIRS instruments.

**Source:** NASA Fire Information for Resource Management System (FIRMS)

**Script:** `download_firms_batch.py`

**Details:**
- 293,000 fire detections in Karnataka, 2020-2026
- Each detection is a point (lat, lon, datetime, confidence, satellite)
- Mapped to 1km grid cells using spatial join
- Binary label: `fire_binary = 1` if any FIRMS detection falls within the cell that week

**Cache:** `cache/firms/` — 449 CSV files

**Key consideration:** FIRMS detects fires after ignition (thermal signature). Cloud cover can obscure fires, creating false negatives. Confidence filtering (>= nominal) reduces false positives.

## Data Source 2: ERA5 Reanalysis (Weather)

**What:** Gridded weather reanalysis — temperature, humidity, precipitation, wind, vapor pressure deficit.

**Source:** Copernicus Climate Data Store (CDS), ERA5 single-level hourly dataset

**Script:** Handled within `prepare.py` via `cdsapi`

**Variables downloaded:**
| Variable | ERA5 parameter | Derived feature |
|----------|---------------|-----------------|
| 2m temperature | `2m_temperature` | `temp_max_c`, `temp_mean_c` |
| 2m dewpoint | `2m_dewpoint_temperature` | Used for VPD calculation |
| Precipitation | `total_precipitation` | `precip_sum_mm`, `precip_cumul_30d`, `days_no_rain` |
| 10m u-wind | `10m_u_component_of_wind` | `wind_speed_mean` |
| 10m v-wind | `10m_v_component_of_wind` | `wind_speed_mean` |
| Relative humidity | Derived from temp + dewpoint | `rh_mean` |
| VPD | Derived from temp + dewpoint | `vpd_mean` |

**Resolution:** ~30km spatial, 6-hourly temporal → aggregated to weekly per grid cell

**Coverage:** 72 months (Jan 2020 — Dec 2025)

**Cache:** `cache/era5/` — 145 NetCDF files (monthly, split by instant/accumulated variables)

**Critical finding:** ERA5's 30km resolution means all 1km cells within a 30km ERA5 pixel get identical weather values. This is the fundamental reason weather features hurt flat models — they can't spatially distinguish which cell will burn.

**CDS v2 API quirks:**
- Returns ZIP files containing 2 NetCDF files (instant + accumulated), even when requesting NetCDF format
- Variable name is `valid_time` (not `time` as in CDS v1)

## Data Source 3: SRTM GL1 (Terrain)

**What:** Shuttle Radar Topography Mission — global elevation data.

**Source:** NASA LP DAAC (data.lpdaac.earthdatacloud.nasa.gov) — note: old `e4ftl01.cr.usgs.gov` was retired Dec 2025

**Script:** `download_srtm.py`

**Derived features:**
| Feature | How computed | Range in Karnataka |
|---------|-------------|-------------------|
| `elevation_m` | Raw SRTM value at cell centroid | -5 to 2,540m (mean: 607m) |
| `slope_deg` | Computed from elevation gradient (np.gradient) | 0 to 71.6° (mean: 7.7°) |

**Resolution:** 30m (~1 arc-second)

**Cache:** `cache/srtm/` — 89 HGT tiles

**Processing:** Downloaded 44 tiles covering Karnataka bounding box. Each tile covers 1°×1°. Raw elevation sampled at grid cell centroids, slope computed as gradient magnitude in degrees. Integrated into `grid/karnataka_grid.parquet`.

**Issue encountered:** Initial SRTM processing used the old 418K-cell grid. Had to reprocess for the current 40K subsampled grid.

## Data Source 4: ESA WorldCover 2021 (Land Use)

**What:** Global land use/land cover classification at 10m resolution.

**Source:** ESA WorldCover 2021

**Script:** `download_worldcover.py`

**Derived feature:**
| Feature | How computed | Range |
|---------|-------------|-------|
| `forest_fraction` | Fraction of 10m pixels within each 1km cell classified as tree cover | 0.20 to 1.00 (mean: 0.61) |

**Resolution:** 10m

**Cache:** `cache/lulc/` — 13 GeoTIFF tiles

**Note:** Only cells with ≥20% forest fraction are included in the grid (113K forested cells from ~200K total Karnataka cells). The 40K subsampled cells were selected by stratified sampling on fire frequency.

## Data Source 5: Sentinel-2 NDVI (Vegetation Dryness)

**What:** Normalized Difference Vegetation Index — a proxy for vegetation greenness/dryness computed from red and near-infrared satellite imagery.

**Source:** Google Earth Engine, `COPERNICUS/S2_SR_HARMONIZED` collection

**Script:** `download_ndvi.py`

**Derived features:**
| Feature | How computed | Range |
|---------|-------------|-------|
| `ndvi_mean` | Monthly median NDVI at cell centroid, forward-filled to weekly | -1.0 to 1.0 (mean: 0.54) |
| `ndvi_diff_4w` | NDVI change over 4 weeks (current - 4 weeks ago) | -1.8 to 1.3 (mean: -0.006) |

**Resolution:** 10m pixels, composited to monthly medians, expanded to weekly

**Coverage:** 72 months (Jan 2020 — Dec 2025), 40K subsampled cells

**Cache:** `cache/ndvi/` — 73 monthly parquet files + `ndvi_weekly.parquet` (67MB, 12.56M rows)

**GEE setup (required for download):**
- Service account: `ecofire-gee@karnatakafire.iam.gserviceaccount.com`
- Key file: `~/.config/gee-service-account.json` (pointed to by `GEE_SERVICE_ACCOUNT_KEY` env var)
- GCP project: `karnatakafire` (registered at code.earthengine.google.com)
- Required IAM roles: Service Usage Consumer + Earth Engine Resource Admin
- Authentication pattern:
  ```python
  credentials = ee.ServiceAccountCredentials(key_data["client_email"], sa_key_path)
  ee.Initialize(credentials, project=key_data["project_id"])
  ```

**GEE authentication was resolved after 3 rounds:**
1. Added `serviceUsageConsumer` role → still 403
2. Registered project at code.earthengine.google.com → still 403
3. Added `Earth Engine Resource Admin` role → success

**Coverage gaps:** Monsoon months (Jun-Sep) have low Sentinel-2 coverage due to cloud cover. Overall 76% valid NDVI values (9.59M of 12.56M rows).

**Processing optimization:** `prepare.py`'s `process_ndvi()` uses iterrows() over 2.88M rows (would take hours). Bypassed by pre-computing `ndvi_weekly.parquet` using vectorized pandas operations:
```python
# Expand monthly NDVI to weekly via month → week mapping
# Forward-fill missing months
# Compute 4-week diff
```

## Grid Construction

The prediction grid is constructed in `prepare.py`:

1. **Bounding box:** (73.8°E, 11.3°N) to (78.7°E, 18.6°N) — Karnataka state
2. **Cell size:** 0.009° ≈ 1km at Karnataka's latitude
3. **Initial grid:** ~200K cells covering the bounding box
4. **Forest filter:** Keep only cells with ≥20% forest fraction → 113K cells
5. **Subsampling:** Stratified sample → 40K cells (23K with fire history + 17K without)
6. **Grid file:** `grid/karnataka_grid.parquet` (1.3MB)
   - Columns: `cell_id`, `lat`, `lon`, `elevation_m`, `slope_deg`, `forest_fraction`

## Train/Val/Test Split

Temporal split (no data leakage between splits):

| Split | Period | Rows | Fire rate | Character |
|-------|--------|------|-----------|-----------|
| Train | 2020-2024 (261 weeks) | 10,440,000 | 0.306% | 5 full years |
| Val | 2025 weeks 1-26 (Jan-Jun) | 1,040,000 | 0.599% | Dry/fire season |
| Test | 2025 weeks 27-52 (Jul-Dec) | 1,040,000 | 0.067% | Monsoon (low fire) |

**Note:** Val has 2× the fire rate of train (dry season concentration), while test has 10× lower fire rate (monsoon). This is realistic — the model must work across seasons.

## Feature Schema

19 features used in the base model (from `prepare.py`):

**Static features (don't change over time):**
| Feature | Source | Description |
|---------|--------|-------------|
| `lat` | Grid | Latitude of cell centroid |
| `lon` | Grid | Longitude of cell centroid |
| `elevation_m` | SRTM | Elevation in meters |
| `slope_deg` | SRTM | Terrain slope in degrees |
| `forest_fraction` | WorldCover | Fraction of cell that is forest |
| `dist_to_settlement_km` | Census | Distance to nearest settlement (currently constant 5.0km — placeholder) |

**Dynamic features (vary by week):**
| Feature | Source | Description |
|---------|--------|-------------|
| `ndvi_mean` | Sentinel-2/GEE | Monthly median NDVI, expanded to weekly |
| `ndvi_diff_4w` | Sentinel-2/GEE | 4-week NDVI change (drying indicator) |
| `temp_max_c` | ERA5 | Weekly maximum temperature (°C) |
| `temp_mean_c` | ERA5 | Weekly mean temperature (°C) |
| `rh_mean` | ERA5 | Weekly mean relative humidity (%) |
| `precip_sum_mm` | ERA5 | Weekly total precipitation (mm) |
| `wind_speed_mean` | ERA5 | Weekly mean wind speed (m/s) |
| `vpd_mean` | ERA5 | Weekly mean vapor pressure deficit (kPa) |
| `days_no_rain` | ERA5 | Consecutive rainless days in the week (0-7) |
| `precip_cumul_30d` | ERA5 | Cumulative precipitation over past 30 days (mm) |

**Temporal features:**
| Feature | Source | Description |
|---------|--------|-------------|
| `week_sin` | Derived | sin(2π × week/52) — seasonal encoding |
| `week_cos` | Derived | cos(2π × week/52) — seasonal encoding |

**Historical features (computed from training data):**
| Feature | Source | Description |
|---------|--------|-------------|
| `fire_history_1yr` | FIRMS | Fire count in same cell in previous year |
| `fire_freq` | FIRMS | Overall fire frequency for cell (computed in train.py) |

## Data Quality Notes

1. **`dist_to_settlement_km` is constant (5.0)** — placeholder value. Real settlement distances from Census data not yet integrated. This feature provides no signal.
2. **NDVI coverage gaps in monsoon** — 24% of cell-months have no valid NDVI due to cloud cover. Forward-filled from last available month.
3. **ERA5 negative precipitation** — some weeks show small negative values (numerical artifacts from accumulation differences). Clipped to 0 in downstream features.
4. **Fire rate varies 10× between val and test** — by design (temporal split), but means test set performance is naturally lower.
