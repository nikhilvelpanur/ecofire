# 06 — Improvement Plan: 9% → SOTA

## Current State

- **Precision@50 = 9.00%** (val), 5.31% (test)
- ~4.5 of 50 flagged cells actually burn per week
- +21.9% over naive baseline, but not operationally useful
- **Target: 25-30%** for deployment to Karnataka Forest Department

## Diagnosis: Why We're Stuck at 9%

Three bottlenecks, in order of impact:

1. **No human geography** — `dist_to_settlement_km` is a constant 5.0 placeholder. Most Indian forest fires are anthropogenic (slash-and-burn, NTFP collection, encroachment). Settlement proximity, road access, and population pressure are primary ignition predictors.

2. **No spatial fire contagion** — fires cluster and propagate. The model has no feature for "did a nearby cell burn recently?" This is arguably the strongest short-term predictor.

3. **ERA5 too coarse** — 30km weather can't discriminate between 1km cells. All cells in a 30km pixel get identical weather scores.

## The Plan (5 Phases)

### Phase 1: SHRUG Integration (Human Geography Layer)

**Source:** [SHRUG — Socioeconomic High-resolution Rural-Urban Geographic Platform](https://devdatalab.org/shrug_download/)

SHRUG provides India's most comprehensive village/town-level geographic data: 500,000+ villages with polygon boundaries, population census, road networks, and economic census — all linkable via consistent `shrid` identifiers.

**What to download from SHRUG:**

| Dataset | What it gives us | New features |
|---------|-----------------|--------------|
| **Village/town shapefiles** (2011 Census polygons) | Centroid coordinates for every settlement in Karnataka | `dist_to_settlement_km` (real), `dist_to_town_km` |
| **Population Census 2011** | Village/town population | `pop_density_5km` (population within 5km radius) |
| **PMGSY roads** | Road network geometry | `dist_to_road_km` |
| **Economic Census 2013** | Economic activity by village | `economic_activity_5km` (proxy for human pressure) |
| **Night lights (VIIRS 2012-2021)** | Luminosity at village level | `nightlight_mean` (proxy for urbanization/activity) |

**Implementation:**

```python
# download_shrug.py (new script)

# 1. Download Karnataka village/town shapefiles from SHRUG
# 2. Extract centroids (lat, lon) for all settlements
# 3. For each 1km grid cell, compute:
#    - dist_to_nearest_settlement (replacing constant 5.0)
#    - dist_to_nearest_town (population > 5000)
#    - dist_to_nearest_road (from PMGSY network)
#    - population_within_5km (sum of village populations within radius)
#    - nightlight_intensity (mean VIIRS value at cell)

# 4. Merge into grid/karnataka_grid.parquet
```

**Expected impact:** +3-6% precision. Settlement distance alone replaces a zero-information feature with the strongest spatial predictor of anthropogenic ignition.

**Effort:** 1-2 days. Download SHRUG data, spatial joins, integrate into prepare.py feature schema.

---

### Phase 2: Neighborhood Fire Features (Spatial Contagion)

**Source:** Existing FIRMS data (no new download needed)

**New features:**

| Feature | Computation | Rationale |
|---------|-------------|-----------|
| `fire_neighbor_1w` | Any fire in 8 adjacent cells in past 1 week | Fire propagation |
| `fire_neighbor_2w` | Any fire in 8 adjacent cells in past 2 weeks | Lingering risk |
| `fire_radius_5km_1w` | Count of fires within 5km in past 1 week | Regional fire activity |
| `fire_radius_10km_2w` | Count of fires within 10km in past 2 weeks | Broader fire context |
| `fire_streak` | Consecutive weeks with fire in this cell | Persistent burn areas |

**Implementation:**

```python
# In prepare.py or as a preprocessing step:

# Build cell adjacency graph (8-connected grid)
# For each (cell, week), look up fire status of neighbors in prior weeks
# Vectorized: pivot fire data to (cell × week) matrix, shift and aggregate

# Key: these features use ONLY past data (no leakage)
# For week W, look at weeks W-1 and W-2 only
```

**Expected impact:** +3-5% precision. Spatial fire contagion is one of the strongest short-term predictors in fire science literature. Fires don't appear randomly — they cluster and spread.

**Effort:** 0.5-1 day. Pure feature engineering on existing data.

---

### Phase 3: Weekly NDVI + Fuel Moisture (LSWI)

**Source:** Google Earth Engine (Sentinel-2), existing GEE setup

**Improvements over current NDVI pipeline:**

| Current | Improved |
|---------|----------|
| Monthly median NDVI | Weekly median NDVI (5-day Sentinel-2 revisit) |
| Forward-filled for missing months | Interpolated with Kalman/linear for gaps |
| NDVI only | NDVI + LSWI (fuel moisture) |

**New features:**

| Feature | Source | Rationale |
|---------|--------|-----------|
| `ndvi_weekly` | Sentinel-2 weekly composite | Captures rapid pre-fire drying |
| `ndvi_diff_1w` | 1-week NDVI change | Immediate drying signal |
| `lswi_mean` | (B8A - B11)/(B8A + B11) | Direct fuel moisture proxy |
| `lswi_diff_4w` | 4-week LSWI change | Drying trend in fuel moisture |
| `ndvi_min_4w` | Minimum NDVI in past 4 weeks | Worst-case vegetation stress |

**Implementation:**

```python
# Modify download_ndvi.py:
# 1. Change from monthly to weekly composites
# 2. Add LSWI computation: img.normalizedDifference(["B8A", "B11"])
# 3. Handle increased cloud gaps with interpolation
# 4. ~52 composites/year × 6 years = 312 downloads (vs current 72)

# GEE quotas: Community Tier allows ~10K compute seconds/day
# At ~2 min/composite, this needs ~10 hours spread over 2-3 days
```

**Expected impact:** +2-4% precision. Weekly NDVI captures the 1-2 week drying period before fire that monthly composites miss entirely. LSWI is more directly linked to fire risk than NDVI.

**Effort:** 2-3 days (mostly GEE download time, limited by quotas).

---

### Phase 4: ERA5-Land (9km Weather)

**Source:** Copernicus CDS, ERA5-Land dataset

**Change:** Replace ERA5 (~30km) with ERA5-Land (~9km resolution). Same variables, 3× finer spatial resolution.

| ERA5 | ERA5-Land |
|------|-----------|
| ~30km grid | ~9km grid |
| 1 ERA5 pixel ≈ 900 cells | 1 ERA5-Land pixel ≈ 81 cells |
| All cells in 30km get same weather | 9km groups — 3× more spatial discrimination |

**Same variables:** temperature, dewpoint, precipitation, wind, derived VPD/RH

**Implementation:**

```python
# Modify ERA5 download section in prepare.py:
# CDS API call changes dataset from "reanalysis-era5-single-levels"
# to "reanalysis-era5-land"
# Variable names are identical
# Resolution: 0.1° instead of 0.25°

# Download: 72 months × slightly larger files (9km grid)
# ~4 hours download time (CDS queue + transfer)
```

**Expected impact:** +2-4% precision. More spatial discrimination within candidate pools. A 600-cell candidate pool currently spans ~20 ERA5 pixels but would span ~180 ERA5-Land pixels — much more weather variation for the model to exploit.

**Effort:** 1 day (modify download, re-run prepare.py, retrain).

---

### Phase 5: Model Architecture Improvements

After features are upgraded, revisit the model:

**5a. LambdaRank / Learning-to-Rank**

The problem is fundamentally ranking, not classification. XGBoost supports `rank:pairwise` and `rank:ndcg` objectives that directly optimize for top-K ranking.

```python
# In train.py:
params["objective"] = "rank:pairwise"
# Group by (year, week) — rank cells within each week
# DMatrix needs group information
dtrain.set_group(group_sizes)
```

**5b. Temporal sequence model**

Feed 4-week feature sequences per cell instead of single-week snapshots. A small 1D-CNN or GRU could capture drying trajectories.

```python
# Reshape: (cell, week) → (cell, [week-3, week-2, week-1, week], features)
# Model: Conv1D(4 timesteps, features) → Dense → score
# Or: XGBoost on flattened 4-week features (simpler)
```

**5c. Spatial graph features**

Encode each cell's spatial context using features from its k-nearest neighbors:

```python
# For each cell, aggregate features of 8 adjacent cells:
# neighbor_mean_ndvi, neighbor_max_fire_freq, neighbor_fire_count_1w
# Gives XGBoost spatial context without a GNN
```

**Expected impact:** +1-3% precision per improvement.

---

## Projected Improvement Stack

| Phase | New Precision@50 (est.) | Cumulative |
|-------|------------------------|------------|
| Current | 9.0% | 9.0% |
| Phase 1: SHRUG (settlements, roads, population) | +4% | 13% |
| Phase 2: Neighborhood fire features | +4% | 17% |
| Phase 3: Weekly NDVI + LSWI | +3% | 20% |
| Phase 4: ERA5-Land (9km) | +3% | 23% |
| Phase 5: Ranking objective + sequences | +2% | 25% |

These are conservative estimates. Feature interactions could compound — settlement distance × fire contagion × vegetation dryness could be stronger than the sum of parts.

## Execution Order

```
Week 1:
  Day 1-2: Phase 1 (SHRUG download + integration)
  Day 2-3: Phase 2 (neighborhood fire features)
  Day 3:   Overnight sweep on Modal with Phase 1+2 features

Week 2:
  Day 1-3: Phase 3 (weekly NDVI + LSWI via GEE — download time)
  Day 3:   Phase 4 (ERA5-Land download + integration)
  Day 4:   Overnight sweep with all new features

Week 3:
  Day 1-2: Phase 5 (ranking objective, temporal sequences)
  Day 2:   Final sweep
  Day 3:   Model serialization + inference pipeline
```

## SHRUG Download Checklist

From [devdatalab.org/shrug_download](https://devdatalab.org/shrug_download/):

- [ ] Village/town shapefiles (2011 Census boundaries) — for settlement centroids
- [ ] Population Census 2011 (village level) — for population density
- [ ] PMGSY roads — for road proximity
- [ ] Night lights VIIRS (2012-2021) — for human activity proxy
- [ ] Economic Census 2013 (village level) — for economic pressure

Filter to Karnataka state (state code 29) to minimize download size.

**Format:** Flat CSV tables + shapefiles. Link via `shrid` (SHRUG location ID).

**License:** Open data, academic use. Check terms for commercial deployment.

## What SOTA Looks Like

Published fire prediction benchmarks for comparable settings (1km, weekly, subtropical):

| System | Region | Resolution | Metric | Score |
|--------|--------|-----------|--------|-------|
| EFFIS (EU) | Mediterranean | 10km | AUC | 0.85-0.90 |
| FireCast (Brazil) | Amazon | 1km | Precision@100 | 25-35% |
| GFWED (Global) | Global | 25km | AUC | 0.80 |
| **EcoFire (ours)** | **Karnataka** | **1km** | **Precision@50** | **9%** |

Direct comparison is difficult (different metrics, regions, time scales), but the gap to operational utility is clear. The path through SHRUG + contagion + better vegetation data is the most likely route to 25%+.
