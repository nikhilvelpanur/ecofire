#!/usr/bin/env python3
"""
EcoFire Evaluation — Single source of truth for all metrics.

Loads a saved model (or retrains best config), computes per-week P@50
breakdown, and outputs metrics.json. All documentation and pitch claims
MUST reference this file's output, never ad-hoc in-context calculations.

Why this exists (13 Mar 2026):
  Ad-hoc per-week analysis during a long session produced inflated numbers
  (16.7% peak P@50 vs actual 11.5%). The analysis code was lost to context
  compression, but the inflated numbers were written to docs as "facts."
  This script prevents that from happening again.

Usage:
  python eval.py                    # Retrain best config + evaluate
  python eval.py --model best       # Load saved model from data/best_model.json
  python eval.py --split test       # Evaluate on test set instead of val

Output: data/metrics.json (source of truth), stdout (human-readable report)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
K = 50  # cells flagged per week


def load_data(split="val"):
    """Load train + eval split, add fire_freq."""
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    eval_df = pd.read_parquet(DATA_DIR / f"{split}.parquet")

    # fire_freq from training data
    cell_fire_freq = train_df.groupby("cell_id")["fire_binary"].mean()
    train_df["fire_freq"] = train_df["cell_id"].map(cell_fire_freq).fillna(0).values
    eval_df["fire_freq"] = eval_df["cell_id"].map(cell_fire_freq).fillna(0).values

    # Clean inf
    for df in [train_df, eval_df]:
        numeric = df.select_dtypes(include=[np.number]).columns
        df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)

    return train_df, eval_df, cell_fire_freq


def base_features():
    """Must match train.py exactly."""
    return [
        "fire_freq", "fire_history_1yr",
        "lat", "lon", "elevation_m", "slope_deg", "forest_fraction",
        "dist_to_settlement_km", "dist_to_town_km",
        "pop_within_5km", "n_settlements_5km", "nightlight_mean",
        "ndvi_mean", "ndvi_diff_4w",
        "ndvi_weekly", "ndvi_diff_1w",
        "lswi", "lswi_diff_1w", "lswi_diff_4w",
        "ndvi_lswi_ratio",
        "vpd_mean", "days_no_rain", "precip_cumul_30d", "rh_mean",
        "temp_max_c", "temp_mean_c", "wind_speed_mean", "precip_sum_mm",
        "swvl1", "swvl2", "swvl3", "swvl4",
        "stl1", "lai_hv", "lai_lv",
        "smap_sm_mean", "smap_sm_min",
        "fwi_mean", "fwi_max", "ffmc_mean", "dmc_mean", "dc_mean",
        "isi_mean", "bui_mean",
        "fire_neighbor_1w", "fire_neighbor_2w", "fire_radius_5km_2w",
        "week_sin", "week_cos",
    ]


def get_model_and_scores(train_df, eval_df, model_path=None):
    """Get model predictions on eval set."""
    import xgboost as xgb

    features = [f for f in base_features() if f in eval_df.columns]

    if model_path and Path(model_path).exists():
        # Load saved model
        model = xgb.Booster()
        model.load_model(model_path)
        print(f"Loaded model from {model_path}")

        # Check if model needs features we have
        meta_path = DATA_DIR / "best_model_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            print(f"Model config: {meta}")
    else:
        # Retrain best config (allcell classification, nr=0.1, d=7, lr=0.05)
        print("Retraining best config (allcell_nr0.1_d7_lr0.05)...")
        pos = train_df[train_df["fire_binary"] == 1]
        neg = train_df[train_df["fire_binary"] == 0].sample(frac=0.1, random_state=42)
        train_sampled = pd.concat([pos, neg]).sort_values(["year", "week", "cell_id"])
        print(f"  Train: {len(train_sampled):,} rows ({len(pos):,} pos + {len(neg):,} neg)")

        X_train = train_sampled[features].values.astype(np.float32)
        y_train = train_sampled["fire_binary"].values.astype(np.float32)

        fire_rate = max(y_train.mean(), 0.001)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "max_depth": 7,
            "learning_rate": 0.05,
            "subsample": 0.7,
            "colsample_bytree": 0.8,
            "min_child_weight": 50,
            "gamma": 1.0,
            "lambda": 5.0,
            "scale_pos_weight": 1.0 / fire_rate,
            "tree_method": "hist",
        }

        X_val = eval_df[features].values.astype(np.float32)
        y_val = eval_df["fire_binary"].values.astype(np.float32)

        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=features)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=features)

        t0 = time.time()
        model = xgb.train(params, dtrain, num_boost_round=3000,
                          evals=[(dval, "val")], early_stopping_rounds=100,
                          verbose_eval=100)
        dt = time.time() - t0
        print(f"  Trained in {dt:.0f}s, best round: {model.best_iteration}")

        # Save model
        model.save_model(str(DATA_DIR / "best_model.json"))
        print(f"  Saved to {DATA_DIR / 'best_model.json'}")

    # Predict
    X_eval = eval_df[features].values.astype(np.float32)
    deval = xgb.DMatrix(X_eval, feature_names=features)
    scores = model.predict(deval)

    # Feature importance
    importance = {}
    if hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")

    return scores, importance


def compute_per_week(eval_df, scores):
    """Compute per-week P@50 breakdown. The authoritative metric computation."""
    years = eval_df["year"].values
    weeks = eval_df["week"].values
    labels = eval_df["fire_binary"].values

    week_results = []

    for yr in sorted(eval_df["year"].unique()):
        for wk in sorted(eval_df[eval_df["year"] == yr]["week"].unique()):
            mask = (years == yr) & (weeks == wk)
            wk_scores = scores[mask]
            wk_labels = labels[mask]
            n_fires = int(wk_labels.sum())
            n_cells = int(mask.sum())

            if n_cells < K or n_fires == 0:
                week_results.append({
                    "year": int(yr), "week": int(wk),
                    "n_fires": n_fires, "n_cells": n_cells,
                    "hits": 0, "p_at_50": 0.0, "r_at_50": 0.0,
                })
                continue

            top_k_idx = np.argsort(wk_scores)[-K:]
            hits = int(wk_labels[top_k_idx].sum())
            p = hits / K
            r = hits / n_fires

            week_results.append({
                "year": int(yr), "week": int(wk),
                "n_fires": n_fires, "n_cells": n_cells,
                "hits": hits, "p_at_50": round(p, 6), "r_at_50": round(r, 6),
            })

    return week_results


def compute_band_metrics(week_results):
    """Compute band averages from per-week results."""
    bands = {
        "overall": lambda w: True,
        "season_w1_20": lambda w: w["week"] <= 20,
        "peak_w5_17": lambda w: 5 <= w["week"] <= 17,
        "hot_peak_w6_12": lambda w: 6 <= w["week"] <= 12,
        "monsoon_w21_plus": lambda w: w["week"] > 20,
    }

    band_metrics = {}
    for band_name, filter_fn in bands.items():
        filtered = [w for w in week_results if filter_fn(w)]
        # Only include weeks with fires (same as sweep logic)
        with_fires = [w for w in filtered if w["n_fires"] > 0]

        if not with_fires:
            band_metrics[band_name] = {
                "weeks": len(filtered), "weeks_with_fires": 0,
                "p_at_50": 0.0, "avg_fires_per_week": 0,
                "fires_intercepted": 0,
            }
            continue

        avg_p = np.mean([w["p_at_50"] for w in with_fires])
        avg_fires = np.mean([w["n_fires"] for w in with_fires])
        total_hits = sum(w["hits"] for w in with_fires)

        band_metrics[band_name] = {
            "weeks": len(filtered),
            "weeks_with_fires": len(with_fires),
            "p_at_50": round(float(avg_p), 6),
            "avg_fires_per_week": round(float(avg_fires), 1),
            "fires_intercepted": int(total_hits),
            "concentration": round(float(avg_p / (avg_fires / 40000)), 1) if avg_fires > 0 else 0,
        }

    return band_metrics


def main():
    print("=" * 60)
    print("ECOFIRE EVAL — SINGLE SOURCE OF TRUTH")
    print("=" * 60)

    # Parse args
    split = "val"
    model_path = None
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--split" and i + 2 < len(sys.argv):
            split = sys.argv[i + 2]
        if arg == "--model" and i + 2 < len(sys.argv):
            if sys.argv[i + 2] == "best":
                model_path = str(DATA_DIR / "best_model.json")
            else:
                model_path = sys.argv[i + 2]

    print(f"Split: {split}")
    print(f"Model: {model_path or 'retrain best config'}")

    # Load data
    train_df, eval_df, cell_fire_freq = load_data(split)
    print(f"Eval set: {len(eval_df):,} rows, {eval_df['fire_binary'].sum():.0f} fires")

    # Get predictions
    scores, importance = get_model_and_scores(train_df, eval_df, model_path)

    # Naive baseline
    naive_scores = eval_df["cell_id"].map(cell_fire_freq).fillna(0).values

    # Per-week breakdown
    print(f"\n{'=' * 60}")
    print("PER-WEEK P@50 BREAKDOWN")
    print(f"{'=' * 60}")

    week_results = compute_per_week(eval_df, scores)
    naive_week_results = compute_per_week(eval_df, naive_scores)

    print(f"{'Week':>6} {'Fires':>6} {'Hits':>5} {'P@50':>8} {'Naive':>8} {'Band'}")
    print("-" * 55)

    for wr, nwr in zip(week_results, naive_week_results):
        band = ""
        wk = wr["week"]
        if 6 <= wk <= 12: band = "HOT PEAK"
        elif 5 <= wk <= 17: band = "PEAK"
        elif wk <= 20: band = "SEASON"
        else: band = "MONSOON"

        print(f"W{wk:02d}    {wr['n_fires']:5d}   {wr['hits']:3d}   "
              f"{wr['p_at_50']:6.1%}   {nwr['p_at_50']:6.1%}   {band}")

    # Band metrics
    band_metrics = compute_band_metrics(week_results)
    naive_bands = compute_band_metrics(naive_week_results)

    print(f"\n{'=' * 60}")
    print("BAND AVERAGES (verified)")
    print(f"{'=' * 60}")

    for band_name, bm in band_metrics.items():
        nb = naive_bands.get(band_name, {})
        print(f"\n  {band_name}:")
        print(f"    Weeks: {bm['weeks']} (with fires: {bm['weeks_with_fires']})")
        print(f"    P@50:  {bm['p_at_50']:.1%} (naive: {nb.get('p_at_50', 0):.1%})")
        print(f"    Avg fires/week: {bm['avg_fires_per_week']}")
        print(f"    Fires intercepted: {bm['fires_intercepted']}")
        print(f"    Concentration: {bm['concentration']}x vs base rate")

    # Top features
    if importance:
        print(f"\n{'=' * 60}")
        print("TOP FEATURES")
        print(f"{'=' * 60}")
        top = sorted(importance.items(), key=lambda x: -x[1])[:15]
        for feat, gain in top:
            print(f"  {feat:30s} {gain:.0f}")

    # Save metrics.json
    metrics = {
        "eval_date": time.strftime("%Y-%m-%d %H:%M"),
        "split": split,
        "model": model_path or "retrained_best_config",
        "K": K,
        "total_cells": 40000,
        "bands": band_metrics,
        "naive_bands": naive_bands,
        "per_week": week_results,
        "top_features": sorted(importance.items(), key=lambda x: -x[1])[:15] if importance else [],
        "pitch_claims": {
            "area_reduction": "800x (40000 cells -> 50 flagged, arithmetic)",
            "concentration_peak": f"{band_metrics['peak_w5_17']['concentration']}x",
            "fires_intercepted_season": band_metrics["season_w1_20"]["fires_intercepted"],
            "fires_intercepted_peak": band_metrics["peak_w5_17"]["fires_intercepted"],
            "p_at_50_overall": band_metrics["overall"]["p_at_50"],
            "p_at_50_season": band_metrics["season_w1_20"]["p_at_50"],
            "p_at_50_peak": band_metrics["peak_w5_17"]["p_at_50"],
            "p_at_50_hot_peak": band_metrics["hot_peak_w6_12"]["p_at_50"],
        },
    }

    metrics_path = DATA_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: {metrics_path}")
    print("^ This file is the SINGLE SOURCE OF TRUTH for all pitch claims.")


if __name__ == "__main__":
    main()
