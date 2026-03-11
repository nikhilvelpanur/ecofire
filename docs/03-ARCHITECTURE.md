# 03 — Architecture & Key Findings

## The Core Insight

**ERA5 weather data at 30km resolution cannot spatially discriminate between 1km cells.**

All cells within a ~30km ERA5 pixel receive identical weather values. When XGBoost ranks all 40K cells by weather-informed scores, it promotes cells that happen to have "fire weather" conditions but aren't historically fire-prone. The spatial signal (which cells burn) gets diluted by the weather signal (when is fire weather).

This single finding drove the entire architectural evolution from flat ranking to two-stage ranking.

## Architecture Evolution

### Attempt 1: MLP (Neural Network)

**Architecture:** 3-layer MLP with BatchNorm, BCE loss with pos_weight
```
Input (19 features) → Linear(19, 256) → BN → ReLU → Dropout(0.3)
                     → Linear(256, 128) → BN → ReLU → Dropout(0.3)
                     → Linear(128, 1)   → Sigmoid
```

**Result:** Precision@50 = 4.9% (worse than naive 7.38%)

**Why it failed:**
- BCE loss optimizes calibration, not ranking
- pos_weight=20 was too low for 0.31% fire rate; increased to 300 but still ineffective
- MLP fundamentally wrong for this tabular problem — no inductive bias for tree-like feature interactions
- Z-score normalization of features before MLP (unnecessary for tree models)

### Attempt 2: XGBoost Flat

**Architecture:** XGBoost binary classifier on all 40K cells per week
```
All 40K cells → XGBoost(binary:logistic) → Rank by probability → Top 50
```

**Result:** Precision@50 = 4.4% (from baselines.json)

**Why it failed:** Same as MLP — weather features dominate the ranking but can't distinguish cells within a 30km ERA5 pixel. The model learns "fire weather" but can't predict WHERE within that weather zone.

### Attempt 3: Two-Stage Ranking (Breakthrough)

**Architecture:**
```
Stage 1: Sort all cells by historical fire_freq → Top N candidates
Stage 2: XGBoost re-ranks N candidates using all features → Top 50
```

**Key insight:** Stage 1 uses the strong spatial prior (which cells historically burn). Stage 2 uses weather/NDVI to determine WHEN among those candidates.

**Result (N=300, no NDVI):** Precision@50 = 8.00% (+8.4% over naive)

**Why it works:**
1. Among N=300 fire-prone candidates, weather variation actually matters
2. XGBoost only needs to distinguish "fire this week" vs "fire-prone but not this week"
3. The spatial filtering removes 39,700 cells that weather would incorrectly promote

### Attempt 4: Two-Stage + NDVI

**Addition:** Sentinel-2 NDVI features (`ndvi_mean`, `ndvi_diff_4w`)

**Result (N=300):** Precision@50 = 8.38% (+13.5% over naive)

**Why NDVI matters:**
- NDVI varies at 10m resolution — unlike ERA5 (30km), it provides genuinely cell-specific temporal signal
- Vegetation dryness (low NDVI) is a direct fire risk indicator
- NDVI became the #1 feature by XGBoost gain

### Attempt 5: Overnight Sweep (145 experiments)

**Best model:** `feat_v3_N600` — Precision@50 = 9.00% (+21.9% over naive)

**Configuration:**
```python
{
    "top_n": 600,
    "feature_variant": "v3",
    "xgb_params": {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "max_depth": 4,
        "learning_rate": 0.02,
        "subsample": 0.7,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "gamma": 1.0,
        "lambda": 5.0,
    }
}
```

## Two-Stage Scoring Mechanism

The scoring ensures fair evaluation against all 40K cells, not just candidates:

```python
# Score candidates with XGBoost
cand_probs = model.predict(X_val_candidates)

# Map to full cell set (non-candidates get score = 0)
all_scores = np.zeros(len(val_all))
cand_score_map = {(cell_id, year, week): prob for ...}
for i, key in enumerate(val_keys):
    if key in cand_score_map:
        all_scores[i] = cand_score_map[key]

# Evaluate top 50 from ALL 40K cells
results = eval_precision_recall(years, weeks, labels, all_scores)
```

**Important:** Early implementations only evaluated within the candidate subset, inflating precision (8.35% vs true 6.38%). The corrected version scores all cells and gives non-candidates a score of 0.

## Feature Engineering Variants

Three progressive feature engineering variants were tested:

### Base (17 features)
Raw features only: fire_freq, fire_history_1yr, lat, lon, elevation_m, slope_deg, forest_fraction, ndvi_mean, ndvi_diff_4w, vpd_mean, days_no_rain, precip_cumul_30d, rh_mean, temp_max_c, wind_speed_mean, week_sin, week_cos

### v1 (+3 features = 20 total)
```python
ndvi_x_freq  = ndvi_mean × fire_freq          # NDVI × fire propensity
dry_veg      = (1 - ndvi_mean) × vpd_mean     # Dry vegetation index
drying_x_freq = |ndvi_diff_4w (neg only)| × fire_freq  # Drying trend × history
```

### v2 (+6 features = 23 total)
```python
# v1 features plus:
fire_weather  = vpd_mean × days_no_rain × (1 - ndvi_mean)  # Fire weather composite
temp_adjusted = temp_max_c + elevation_m × 0.0065           # Lapse-rate adjustment
cumul_dry     = 100 - precip_cumul_30d (clipped to 100)     # Inverse precipitation
```

### v3 (+9 features = 26 total)
```python
# v2 features plus:
geo_dry      = elevation_m × forest_fraction × vpd_mean / 1000  # Geography × dryness
ndvi_anomaly = ndvi_mean - overall_mean                          # NDVI departure
fire_risk_idx = fire_freq×10 + vpd_mean×days_no_rain/10 + (1-ndvi_mean)×5  # Composite index
```

**Best variant:** v3 at N=600 (9.00% precision@50). The `fire_risk_idx` composite became the #1 feature by gain.

## Candidate Pool Size (TOP_N)

The candidate pool size N balances recall (including enough fire cells) against precision (not diluting the ranking with too many non-fire cells):

| N | Best Precision@50 | Notes |
|---|-------------------|-------|
| 200 | 7.62% | Too restrictive — misses fires outside top 200 |
| 250 | 7.46% | Still too few candidates |
| 300 | 8.38% | Original sweet spot |
| 400 | 8.15% | Good but slightly diluted |
| 500 | 8.85% | Optimal for base features |
| **600** | **9.00%** | **Best overall with v3 features** |

**Interpretation:** Larger N (500-600) works better with richer feature engineering (v3) because the model has enough signal to discriminate among more candidates.

## Feature Importance (Top Features by XGBoost Gain)

From the best model (`feat_v3_N600`):

| Rank | Feature | Gain | Category |
|------|---------|------|----------|
| 1 | `fire_risk_idx` | 3,225 | Composite (v3) |
| 2 | `cumul_dry` | 2,632 | Engineered (v2) |
| 3 | `fire_weather` | 2,295 | Engineered (v2) |

From base model at N=500:
| Rank | Feature | Gain |
|------|---------|------|
| 1 | `precip_cumul_30d` | 1,201 |
| 2 | `days_no_rain` | 1,147 |
| 3 | `fire_freq` | 884 |

**Pattern:** In base models, raw weather features dominate. With engineered features, composites that combine weather + vegetation + history dominate. The composites encode domain knowledge about fire conditions.

## What Didn't Work

### LightGBM on T4 GPU
All 9 LightGBM experiments failed with "No OpenCL device found". The T4 is CUDA-based; LightGBM's GPU implementation requires OpenCL or a specific CUDA build (`lightgbm --install-option=--cuda`). Would need CPU fallback or custom build.

### Ensembles
Ensembles of top 3/5/7 models did not beat the best individual model:
- `ensemble_top3`: 8.85% (same as #2 individual)
- `ensemble_top5`: 8.69%
- `rank_ensemble_top3`: 8.69%

This suggests the top models are making similar predictions (high correlation), so averaging doesn't help.

### Heavy Regularization
Regularization sweep (64 configs varying gamma, lambda, min_child_weight) produced no improvement over the best model. The model is not overfitting — it's underfitting due to limited spatial signal.

## Test Set Performance

Best model on test (2025 weeks 27-52, monsoon season):
- **Test Precision@50: 5.31%**
- **Test Recall@50: 17.99%**

Lower than validation (9.00%) because the test period is monsoon season with 10× fewer fires (0.067% vs 0.599% fire rate). The high recall@50 (18%) suggests the model correctly identifies the few fires that occur but has more false positives in a low-fire period.

## Key Architectural Lessons

1. **Ranking problems need ranking architectures.** BCE/log-loss optimizes calibration, not the top-K the operator cares about.
2. **Resolution mismatch kills.** Using 30km weather to rank 1km cells is fundamentally limited. Weather tells you WHEN, not WHERE.
3. **Two-stage > flat** when the spatial prior is strong. Historical fire frequency is the best single predictor.
4. **Feature engineering > model complexity** for this problem size. Domain-informed composites (fire_weather, fire_risk_idx) outperform deeper trees or more rounds.
5. **NDVI is the critical variable** — it's the only temporal feature that varies spatially at the prediction resolution.
