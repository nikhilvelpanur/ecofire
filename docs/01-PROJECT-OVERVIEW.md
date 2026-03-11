# 01 — Project Overview & Motivation

## Why This Exists

Karnataka's forests burn every dry season. The Karnataka Forest Department lacks predictive tools — fire response is reactive, triggered by smoke sightings or FIRMS alerts after ignition. A weekly fire risk forecast at 1km resolution would let forest officers pre-position resources and conduct preventive patrols.

This project builds a machine learning model that predicts, for each 1km grid cell in Karnataka's forested area, the probability of fire ignition in a given week. The output is a ranked list: the top 50 highest-risk cells per week.

## The Problem

**Predict WHERE fires will occur, not IF fires will occur.**

Karnataka has ~113,000 forested 1km grid cells. In any given week during fire season, 100-400 of these cells experience fire (0.1-0.4% fire rate). The challenge is spatial precision: which specific cells will burn?

Key characteristics of the problem:
- **Extreme class imbalance:** 0.31% fire rate in training data
- **Spatial diffuseness:** 5,708 unique cells burn across 26 validation weeks, averaging only 1.1 fires per cell. Fires don't concentrate in a few hotspots.
- **Coarse weather data:** ERA5 reanalysis at ~30km resolution gives all nearby 1km cells identical weather, providing no spatial discrimination
- **Temporal seasonality:** Fire season peaks January-May; monsoon (June-September) has near-zero fire activity

## Scope

| Dimension | Value |
|-----------|-------|
| Geography | Karnataka state, India |
| Grid | 40,000 subsampled cells (from 113K forested cells at 1km resolution) |
| Time period | 2020-2025 (261 training weeks + 52 evaluation weeks) |
| Prediction unit | (cell_id, year, week) → binary fire/no-fire |
| Primary metric | Precision@50 per week, averaged across weeks |
| Ground truth | NASA FIRMS satellite fire detections |

## The Autoresearch Pattern

This project uses Andrej Karpathy's **autoresearch** methodology:

1. **`prepare.py` is sacred** — the data pipeline, feature engineering, evaluation function, and train/val/test splits are fixed. No changes allowed.
2. **`train.py` is iterated** — an AI research agent (Claude) modifies the model architecture, hyperparameters, loss function, and training strategy.
3. **`program.md` is the brief** — instructions for the AI agent, including what to explore and rules for experimentation.
4. **Evaluation is automated** — `train.py` outputs `precision_at_50` in a grep-friendly format for tracking.

The agent runs an experiment loop:
```
FOREVER:
    1. Hypothesize
    2. Edit train.py
    3. Run experiment
    4. Log result
    5. Keep or discard
    6. GOTO 1
```

## Timeline

| Date | Milestone |
|------|-----------|
| 10 Mar 2026 | Project initialized. Grid created. FIRMS data downloaded (293K fires). |
| 10 Mar 2026 | ERA5 weather data downloaded (72 months). SRTM elevation integrated. WorldCover forest fraction integrated. |
| 10 Mar 2026 | First models trained. MLP baseline: 4.9% precision@50. Discovery that weather features hurt flat ranking. |
| 10 Mar 2026 | Two-stage architecture invented. N=300: 8.00% precision@50 (+8.4% over naive). |
| 11 Mar 2026 | NDVI download from GEE completed (72 months, 40K cells). Integrated into pipeline. |
| 11 Mar 2026 | Two-stage with NDVI: 8.38% precision@50. NDVI confirmed as #1 feature by gain. |
| 11 Mar 2026 | Overnight sweep on Modal T4 GPU: 145 experiments in 21 minutes. Best: 9.00% precision@50 (+21.9% over naive). |

## Operational Context

**Precision@50 = 9.00%** means that of the 50 cells flagged per week, approximately 4.5 actually burn. This is:
- **+21.9% better than naive** (just picking historically fire-prone cells)
- **+103% better than flat XGBoost** (4.4% on all 40K cells)
- **Not yet deployment-ready** — operational utility requires >25-30% precision

The gap to deployment is primarily driven by:
1. Spatial diffuseness of fires (fundamental physical challenge)
2. Missing fine-scale features (real-time NDVI, fuel moisture, wind propagation models)
3. ERA5's coarse resolution (30km for a 1km prediction problem)

## Infrastructure

| Component | Details |
|-----------|---------|
| Compute | Modal serverless GPU (T4), app "ecofire", volume "ecofire-data" |
| GEE | Service account `ecofire-gee@karnatakafire.iam.gserviceaccount.com` |
| GCP project | `karnatakafire` (noncommercial, Community Tier) |
| Data storage | ~530MB processed parquets, ~2GB raw cache |

## Part of Ecological DPI

This project is one component of the MoEFCC Ecological AI initiative under Emergent Narrative's ecological data infrastructure program. The fire prediction model is designed to integrate with a broader ecological monitoring dashboard for Indian forest departments.
