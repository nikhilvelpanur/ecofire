# 05 — Deployment Roadmap

## Current State (11 Mar 2026)

**We have:**
- Complete data pipeline (5 sources → training data)
- Validated two-stage architecture
- Best model configuration identified (feat_v3_N600)
- Overnight sweep infrastructure on Modal GPU
- 9.00% precision@50 on validation (+21.9% over naive)

**We don't have:**
- Saved model artifact (no .pkl/.json model file — only training code)
- Inference API
- Real-time data pipeline (NDVI, ERA5 are batch-downloaded)
- Sufficient accuracy for deployment (need >25-30% for operational utility)

## What "Deployment-Ready" Means

For Karnataka Forest Department operational use:

| Requirement | Status |
|-------------|--------|
| Precision@50 ≥ 25% | Not met (currently 9%) |
| Weekly inference latency < 1 hour | Achievable (XGBoost inference is fast) |
| Real-time data pipeline | Not built |
| Model artifact saved + versioned | Not done |
| API for forest officer dashboard | Not built |
| Validation on multiple fire seasons | Done (2020-2025) |
| Edge deployment (Raspberry Pi) | Feasible (XGBoost is lightweight) |

## Gap Analysis: 9% → 25% Precision

### What Would Close the Gap

1. **Real settlement distances** (currently constant 5.0km)
   - Actual proximity to human settlements is a strong fire predictor (anthropogenic ignition)
   - Source: Census village/town centroids + road network
   - Expected impact: +2-5% precision

2. **Real-time NDVI (weekly, not monthly)**
   - Current NDVI is monthly median, forward-filled to weekly
   - Weekly NDVI composites would capture rapid drying before fire
   - Source: GEE Sentinel-2 with 5-day revisit
   - Expected impact: +1-3% precision

3. **Fuel moisture / LSWI**
   - Land Surface Water Index from Sentinel-2 (B8A, B11)
   - Direct measure of fuel moisture — more predictive than NDVI for fire
   - Expected impact: +2-4% precision

4. **Neighborhood fire activity**
   - Binary: "did any adjacent cell have fire in the past 1-2 weeks?"
   - Fires cluster spatially and propagate — knowing nearby activity is a strong signal
   - Source: Derived from FIRMS data in pipeline
   - Expected impact: +3-5% precision

5. **Higher-resolution weather**
   - ERA5 at 30km is fundamentally limiting
   - Options: ERA5-Land (9km), IMD gridded data (12.5km), WRF downscaling (1km)
   - Expected impact: +2-5% precision (if resolution approaches prediction scale)

6. **Wind direction and fire propagation model**
   - Wind direction + terrain + fuel load → fire spread likelihood
   - Physics-based rather than purely statistical
   - Expected impact: Unknown but could be transformative

### What Probably Won't Help

- Deeper XGBoost trees (already optimal at depth 4)
- More training data (already 5 years, 10M+ rows)
- LightGBM/CatBoost (same feature set → similar results)
- Complex neural architectures (tabular data, small candidate sets)
- Ensembles (top models too correlated)

## Deployment Architecture (When Ready)

### Phase 1: Batch Weekly Forecast

```
Weekly Cron Job:
  1. Download latest ERA5 (2-day lag)
  2. Download latest NDVI from GEE
  3. Run prepare.py to update features
  4. Run inference (XGBoost predict on 40K cells)
  5. Generate ranked list (top 50 cells)
  6. Push to dashboard / SMS alerts

Infrastructure:
  - Modal scheduled function (weekly)
  - Or: AWS Lambda + S3 + CloudWatch Events
  - Output: JSON with cell_id, lat, lon, risk_score, rank
```

### Phase 2: Dashboard Integration

```
Forest Officer Dashboard:
  - Map view with top 50 risk cells highlighted
  - Weekly fire risk heatmap
  - Historical accuracy tracking
  - Integration with FIRMS real-time alerts for validation

Tech: Folium/Leaflet map, served as static HTML or via FastAPI
```

### Phase 3: Edge Deployment

```
Raspberry Pi at Forest Office:
  - Pre-computed cell features stored locally
  - XGBoost model file (~1MB)
  - Weekly weather update via SMS/low-bandwidth
  - Local inference in < 1 second
  - Display on connected screen or SMS to rangers
```

## Model Serialization (TODO)

To save the model:
```python
# In train.py, after finding best model:
import json
model.save_model("model/ecofire_best.json")  # XGBoost native format

# Save config
with open("model/config.json", "w") as f:
    json.dump({
        "top_n": 600,
        "feature_variant": "v3",
        "feature_cols": feature_cols,
        "xgb_params": xgb_params,
        "val_precision_at_50": 0.0900,
        "training_date": "2026-03-11",
    }, f, indent=2)
```

## Immediate Next Steps

1. **Save model artifact** — Add model serialization to train.py
2. **Add real settlement distances** — Download Census 2011 village locations, compute distances
3. **Add neighborhood fire features** — Derive from existing FIRMS data (no new download)
4. **Weekly NDVI pipeline** — Modify download_ndvi.py for weekly composites
5. **Re-run sweep** with improved features → target 15%+ precision
6. **Build simple inference script** — `predict.py` that loads model + latest features → outputs ranked cells

## Long-Term Vision

EcoFire as a module in the Ecological DPI stack:
- Fire prediction for all Indian forests (not just Karnataka)
- Integration with MoEFCC monitoring dashboard
- Multi-state deployment with state-specific models
- Real-time fire propagation alerts (not just ignition prediction)
- Feedback loop: forest officer ground truth improves model over time

## Cost Estimate

| Component | Monthly Cost |
|-----------|-------------|
| Modal GPU (weekly inference) | ~$5 |
| GEE (NDVI downloads) | Free (Community Tier) |
| ERA5/CDS (weather downloads) | Free |
| Dashboard hosting (static) | ~$5 |
| **Total** | **~$10/month** |

The model itself is extremely cheap to run — XGBoost inference on 40K cells takes < 1 second. The cost is primarily data acquisition and hosting.
