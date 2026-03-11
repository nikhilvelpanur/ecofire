# EcoFire — Forest Fire Prediction for Karnataka, India

Predicts which 1km grid cells in Karnataka's forests will ignite in a given week, using satellite vegetation indices, weather reanalysis, terrain data, and historical fire patterns.

## Current Performance

| Model | Precision@50 | Improvement |
|-------|-------------|-------------|
| Naive (historical frequency) | 7.38% | — |
| XGBoost flat (all 40K cells) | 4.4% | -40% |
| **Two-stage + NDVI + feature v3** | **9.00%** | **+21.9%** |

Best model: `feat_v3_N600` — Two-stage ranking with XGBoost, 600 candidates, v3 feature engineering including NDVI interactions, fire weather composites, and fire risk index. Validated on 26 weeks of 2025 dry season data.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Prepare data (requires cached raw data)
python prepare.py

# Train and evaluate
python train.py

# Run on Modal GPU
modal run modal_app.py::train

# Run overnight sweep (detached)
modal run -d modal_app.py::sweep
```

## Architecture

Two-stage ranking system:
1. **Stage 1 (filter):** Select top N cells per week by historical fire frequency (no ML)
2. **Stage 2 (rank):** XGBoost re-ranks candidates using weather, vegetation, terrain, and temporal features

This architecture emerged from the finding that ERA5 weather data (30km resolution) hurts performance when applied to all 40K cells, but helps when discriminating among already fire-prone candidates.

## Data Sources

| Source | What | Resolution | Coverage |
|--------|------|-----------|----------|
| NASA FIRMS | Fire detections (labels) | Point | 293K fires, 2020-2026 |
| ERA5/CDS | Weather (temp, humidity, precip, wind, VPD) | ~30km | 72 months |
| SRTM GL1 | Elevation + slope | 30m | Karnataka state |
| ESA WorldCover 2021 | Forest fraction | 10m | Karnataka state |
| Sentinel-2 NDVI (GEE) | Vegetation dryness | 10m | 72 months |

## Project Structure

```
fire/
├── README.md               # This file
├── prepare.py              # Data pipeline + evaluation (fixed)
├── train.py                # Model training (iterated by AI)
├── program.md              # Autoresearch agent instructions
├── modal_app.py            # Modal serverless GPU runner
├── download_ndvi.py        # Sentinel-2 NDVI via Google Earth Engine
├── download_srtm.py        # SRTM elevation data
├── download_worldcover.py  # ESA WorldCover land use
├── download_firms_batch.py # NASA FIRMS fire detections
├── requirements.txt        # Python dependencies
├── data/                   # Processed parquet files
│   ├── train.parquet       # 10.44M rows, 2020-2024
│   ├── val.parquet         # 1.04M rows, 2025 weeks 1-26
│   ├── test.parquet        # 1.04M rows, 2025 weeks 27-52
│   └── feature_stats.json  # Feature normalization stats
├── grid/
│   └── karnataka_grid.parquet  # 40K cell grid with terrain
├── cache/                  # Raw data caches
│   ├── era5/               # 72 monthly ERA5 NetCDF files
│   ├── firms/              # NASA FIRMS fire CSVs
│   ├── ndvi/               # Monthly NDVI parquets
│   ├── srtm/               # SRTM elevation tiles
│   └── lulc/               # WorldCover tiles
├── baselines/
│   └── baselines.json      # Pre-computed baseline results
├── docs/                   # Detailed documentation
│   ├── 01-PROJECT-OVERVIEW.md
│   ├── 02-DATA-PIPELINE.md
│   ├── 03-ARCHITECTURE.md
│   ├── 04-EXPERIMENT-LOG.md
│   └── 05-DEPLOYMENT-ROADMAP.md
└── sweep_results.txt       # Full overnight sweep output
```

## Documentation

- [Project Overview & Motivation](docs/01-PROJECT-OVERVIEW.md)
- [Data Pipeline](docs/02-DATA-PIPELINE.md)
- [Architecture & Key Findings](docs/03-ARCHITECTURE.md)
- [Experiment Log](docs/04-EXPERIMENT-LOG.md)
- [Deployment Roadmap](docs/05-DEPLOYMENT-ROADMAP.md)

## Methodology

This project follows the **autoresearch pattern** (Karpathy): `prepare.py` is fixed (data pipeline + evaluation), while `train.py` is iterated by an AI research agent. The agent runs experiments autonomously, guided by `program.md`, evaluating against Precision@50 on the validation set.

## Key Metric

**Precision@50:** Of the top 50 cells flagged per week, how many actually had fires? This is the operationally relevant metric — forest officers can only visit ~50 locations per week.
