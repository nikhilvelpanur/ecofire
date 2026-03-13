#!/usr/bin/env python3
"""
Ecological fire prediction — Sweep 6b: Weekly NDVI + LSWI (augment, not replace).

DATA CHANGE from Sweep 6:
- RESTORED ndvi_mean (monthly, 0% NaN) — Sweep 6 replaced this and P@50 dropped
- Weekly NDVI/LSWI added ALONGSIDE monthly (supplementary, ~50% NaN)
- Interaction terms (ndvi_x_freq, dry_veg etc.) pinned to ndvi_mean (complete)
- 46 → 53 features. Monthly = baseline, weekly = supplement.

Lesson: replacing 0% NaN monthly with 53.5% NaN weekly caused cascade NaN
in 5+ interaction terms. Always augment, never replace.

Architecture: Same all-cell scoring from Sweep 5 (rank:pairwise + classification).
Reports: overall P@50, fire-season P@50 (W1-20), peak P@50 (W5-17).

Target: 10%+ overall, 14%+ fire-season P@50

Usage: python train.py
"""

import os
import sys
import time
import json
import re
import numpy as np
import pandas as pd
from itertools import product

from prepare import (
    TIME_BUDGET, NUM_FEATURES, FEATURE_NAMES,
    make_dataloader, evaluate, DATA_DIR, K
)

# =============================================================================
# EVALUATION (scores ALL cells, not candidates)
# =============================================================================

def eval_precision_recall(years, weeks, labels, scores, fire_season_only=False):
    """Evaluate precision@K and recall@K over all cells."""
    year_weeks = list(set(zip(years, weeks)))
    precisions, recalls = [], []
    season_precisions, season_recalls = [], []
    peak_precisions, peak_recalls = [], []

    for yr, wk in year_weeks:
        mask = (years == yr) & (weeks == wk)
        wk_scores = scores[mask]
        wk_labels = labels[mask]

        if len(wk_scores) < K or wk_labels.sum() == 0:
            continue

        top_k_idx = np.argsort(wk_scores)[-K:]
        top_k_labels = wk_labels[top_k_idx]
        p = top_k_labels.sum() / K
        r = top_k_labels.sum() / wk_labels.sum()

        precisions.append(p)
        recalls.append(r)

        # Fire season = weeks 1-20 (before monsoon)
        if wk <= 20:
            season_precisions.append(p)
            season_recalls.append(r)

        # Peak season = weeks 5-17 (Feb-Apr)
        if 5 <= wk <= 17:
            peak_precisions.append(p)
            peak_recalls.append(r)

    return {
        "precision_at_50": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_50": float(np.mean(recalls)) if recalls else 0.0,
        "weeks_evaluated": len(precisions),
        "season_p50": float(np.mean(season_precisions)) if season_precisions else 0.0,
        "season_r50": float(np.mean(season_recalls)) if season_recalls else 0.0,
        "season_weeks": len(season_precisions),
        "peak_p50": float(np.mean(peak_precisions)) if peak_precisions else 0.0,
        "peak_r50": float(np.mean(peak_recalls)) if peak_recalls else 0.0,
        "peak_weeks": len(peak_precisions),
    }


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def base_features():
    return [
        # Historical fire
        "fire_freq", "fire_history_1yr",
        # Spatial
        "lat", "lon", "elevation_m", "slope_deg", "forest_fraction",
        # Human geography (SHRUG)
        "dist_to_settlement_km", "dist_to_town_km",
        "pop_within_5km", "n_settlements_5km", "nightlight_mean",
        # Vegetation — MONTHLY (complete, 0% NaN — baseline)
        "ndvi_mean", "ndvi_diff_4w",
        # Vegetation — WEEKLY (supplementary, ~50% NaN — adds temporal detail)
        "ndvi_weekly", "ndvi_diff_1w",
        # LSWI — weekly leaf water content (fuel moisture proxy, ~50% NaN)
        "lswi", "lswi_diff_1w", "lswi_diff_4w",
        # NDVI/LSWI ratio
        "ndvi_lswi_ratio",
        # Weather (ERA5-Land 9km)
        "vpd_mean", "days_no_rain", "precip_cumul_30d", "rh_mean",
        "temp_max_c", "temp_mean_c", "wind_speed_mean", "precip_sum_mm",
        # Soil moisture (ERA5-Land — 4 depths)
        "swvl1", "swvl2", "swvl3", "swvl4",
        # Soil temperature + LAI (ERA5-Land)
        "stl1", "lai_hv", "lai_lv",
        # SMAP surface soil moisture
        "smap_sm_mean", "smap_sm_min",
        # CEMS FWI fire danger indices
        "fwi_mean", "fwi_max", "ffmc_mean", "dmc_mean", "dc_mean",
        "isi_mean", "bui_mean",
        # Fire contagion
        "fire_neighbor_1w", "fire_neighbor_2w", "fire_radius_5km_2w",
        # Temporal
        "week_sin", "week_cos",
    ]


def add_temporal_lags(df):
    """Add 4-week rolling trends for key variables. Must be done per-cell."""
    lag_cols = []

    # Sort for proper rolling
    df = df.sort_values(["cell_id", "year", "week"]).reset_index(drop=True)

    for col in ["fwi_mean", "swvl1", "ndvi_weekly", "lswi", "vpd_mean"]:
        if col not in df.columns:
            continue
        # 4-week rolling mean (captures trend)
        roll_col = f"{col}_roll4"
        df[roll_col] = df.groupby("cell_id")[col].transform(
            lambda x: x.rolling(4, min_periods=1).mean()
        )
        lag_cols.append(roll_col)

        # Difference from 4-week mean (is current week anomalous?)
        diff_col = f"{col}_anom"
        df[diff_col] = df[col] - df[roll_col]
        lag_cols.append(diff_col)

    return df, lag_cols


def add_interaction_features(df, variant="v1"):
    """Add derived features. Returns (df, extra_col_names)."""
    extra = []

    if variant in ("v1", "v2", "v3", "v4", "v5", "v6"):
        df["ndvi_x_freq"] = df["ndvi_mean"] * df["fire_freq"]
        extra.append("ndvi_x_freq")
        df["dry_veg"] = (1 - df["ndvi_mean"].clip(0, 1)) * df["vpd_mean"]
        extra.append("dry_veg")

    if variant in ("v2", "v3", "v4", "v5", "v6"):
        df["fire_weather"] = df["vpd_mean"] * df["days_no_rain"] * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("fire_weather")
        df["cumul_dry"] = df["precip_cumul_30d"].clip(upper=100) * (-1) + 100
        extra.append("cumul_dry")

    if variant in ("v3", "v4", "v5", "v6"):
        df["geo_dry"] = df["elevation_m"] * df["forest_fraction"] * df["vpd_mean"] / 1000
        extra.append("geo_dry")
        df["fire_risk_idx"] = (
            df["fire_freq"] * 10 +
            df["vpd_mean"] * df["days_no_rain"] / 10 +
            (1 - df["ndvi_mean"].clip(0, 1)) * 5
        )
        extra.append("fire_risk_idx")

    if variant in ("v4", "v5", "v6"):
        df["settle_x_freq"] = df["fire_freq"] / (df["dist_to_settlement_km"].clip(lower=0.1))
        extra.append("settle_x_freq")
        df["human_pressure"] = (
            np.log1p(df["pop_within_5km"]) / 10 +
            df["nightlight_mean"] +
            1.0 / (df["dist_to_settlement_km"].clip(lower=0.1))
        )
        extra.append("human_pressure")

    # Phase 3 fuel moisture interactions
    if variant in ("v5", "v6"):
        fwi = df.get("fwi_mean", pd.Series(0, index=df.index))
        ffmc = df.get("ffmc_mean", pd.Series(0, index=df.index))
        dc = df.get("dc_mean", pd.Series(0, index=df.index))
        sm1 = df.get("swvl1", pd.Series(0, index=df.index))
        smap = df.get("smap_sm_mean", pd.Series(0, index=df.index))

        df["fwi_x_dry_veg"] = fwi * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("fwi_x_dry_veg")
        df["ffmc_x_vpd"] = ffmc * df["vpd_mean"]
        extra.append("ffmc_x_vpd")
        df["soil_dryness"] = (1 - sm1.clip(0, 0.5) / 0.5) * df["vpd_mean"]
        extra.append("soil_dryness")
        df["smap_dry_x_freq"] = (1 - smap.clip(0, 0.5) / 0.5) * df["fire_freq"]
        extra.append("smap_dry_x_freq")
        df["fire_risk_v2"] = (
            fwi / 50 +
            (1 - sm1.clip(0, 0.5) / 0.5) * 3 +
            df["vpd_mean"] * df["days_no_rain"] / 10 +
            df["fire_freq"] * 5
        )
        extra.append("fire_risk_v2")

    if variant in ("v6", "v7"):
        dc = df.get("dc_mean", pd.Series(0, index=df.index))
        sm4 = df.get("swvl4", pd.Series(0, index=df.index))
        smap_min = df.get("smap_sm_min", pd.Series(0, index=df.index))
        lai = df.get("lai_hv", pd.Series(0, index=df.index))

        df["deep_drought"] = dc * (1 - sm4.clip(0, 0.4) / 0.4)
        extra.append("deep_drought")
        df["lai_x_vpd"] = lai * df["vpd_mean"]
        extra.append("lai_x_vpd")
        df["human_x_fwi"] = (
            1.0 / (df["dist_to_settlement_km"].clip(lower=0.1))
        ) * df.get("fwi_mean", pd.Series(0, index=df.index))
        extra.append("human_x_fwi")
        df["contagion_x_soil_dry"] = df["fire_radius_5km_2w"] * (1 - df.get("swvl1", pd.Series(0, index=df.index)).clip(0, 0.5) / 0.5)
        extra.append("contagion_x_soil_dry")

    # v7: Weekly NDVI + LSWI drying interactions (Sweep 6)
    if variant == "v7":
        ndvi_d1 = df.get("ndvi_diff_1w", pd.Series(0, index=df.index))
        lswi_d1 = df.get("lswi_diff_1w", pd.Series(0, index=df.index))
        lswi_val = df.get("lswi", pd.Series(0, index=df.index))
        fwi = df.get("fwi_mean", pd.Series(0, index=df.index))

        # Rapid drying × fire danger — the ignition ramp
        df["drying_x_fwi"] = (-ndvi_d1).clip(lower=0) * fwi
        extra.append("drying_x_fwi")
        # Fuel moisture drop × VPD — drying fuel in hot air
        df["lswi_drop_x_vpd"] = (-lswi_d1).clip(lower=0) * df["vpd_mean"]
        extra.append("lswi_drop_x_vpd")
        # Low fuel moisture × fire history — dry fuel where fires recur
        df["dry_fuel_x_freq"] = (1 - lswi_val.clip(0, 0.5) / 0.5) * df["fire_freq"]
        extra.append("dry_fuel_x_freq")
        # Combined drying signal (both NDVI and LSWI dropping = imminent fire)
        df["dual_drying"] = (-ndvi_d1).clip(lower=0) + (-lswi_d1).clip(lower=0)
        extra.append("dual_drying")

    return df, extra


def clean_data(df):
    """Replace inf values with NaN (XGBoost handles NaN natively)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


# =============================================================================
# ALL-CELL SCORING (NEW — replaces two-stage)
# =============================================================================

def run_allcell(train_df, val_df, config, val_years, val_weeks, val_labels):
    """Score ALL cells per week. No candidate filtering."""
    import xgboost as xgb

    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]
    neg_ratio = config.get("neg_ratio", 1.0)  # negative downsample ratio
    use_lags = config.get("use_lags", False)

    train_all = train_df.copy()
    val_all = val_df.copy()

    # Clean inf values
    train_all = clean_data(train_all)
    val_all = clean_data(val_all)

    # Temporal lag features
    lag_cols = []
    if use_lags:
        train_all, lag_cols = add_temporal_lags(train_all)
        val_all, lag_cols = add_temporal_lags(val_all)

    # Feature columns
    feature_cols = [f for f in base_features() if f in train_all.columns]
    feature_cols.extend(lag_cols)

    if feature_variant != "base":
        train_all, extra = add_interaction_features(train_all, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra)

    # Negative downsampling for speed (keep all positives, sample negatives)
    if neg_ratio < 1.0:
        pos = train_all[train_all["fire_binary"] == 1]
        neg = train_all[train_all["fire_binary"] == 0].sample(frac=neg_ratio, random_state=42)
        train_sampled = pd.concat([pos, neg]).sort_values(["year", "week", "cell_id"])
        print(f"    Downsampled: {len(train_sampled)} rows ({len(pos)} pos + {len(neg)} neg)")
    else:
        train_sampled = train_all

    def make_X(df):
        X = df[feature_cols].values.astype(np.float32)
        return np.nan_to_num(X, nan=np.nan)  # Keep NaN — XGBoost handles it

    X_train = make_X(train_sampled)
    y_train = train_sampled["fire_binary"].values.astype(np.float32)
    X_val = make_X(val_all)
    y_val = val_all["fire_binary"].values.astype(np.float32)

    fire_rate = max(y_train.mean(), 0.001)

    params = dict(xgb_params)
    params["scale_pos_weight"] = 1.0 / fire_rate
    params.setdefault("tree_method", "hist")
    params.setdefault("device", "cuda")

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)

    model = xgb.train(params, dtrain, num_boost_round=3000,
                      evals=[(dval, "val")], early_stopping_rounds=100, verbose_eval=0)
    best_round = model.best_iteration
    all_scores = model.predict(dval)

    results = eval_precision_recall(val_all["year"].values, val_all["week"].values,
                                     val_all["fire_binary"].values, all_scores)
    results["best_round"] = best_round
    results["n_features"] = len(feature_cols)

    if hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:8]

    return results, all_scores, model


# =============================================================================
# ALL-CELL RANKING OBJECTIVE
# =============================================================================

def run_allcell_ranking(train_df, val_df, config, val_years, val_weeks, val_labels):
    """All-cell with rank:pairwise — ranking within each week."""
    import xgboost as xgb

    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]
    neg_ratio = config.get("neg_ratio", 1.0)
    use_lags = config.get("use_lags", False)

    train_all = clean_data(train_df.copy())
    val_all = clean_data(val_df.copy())

    lag_cols = []
    if use_lags:
        train_all, lag_cols = add_temporal_lags(train_all)
        val_all, lag_cols = add_temporal_lags(val_all)

    feature_cols = [f for f in base_features() if f in train_all.columns]
    feature_cols.extend(lag_cols)

    if feature_variant != "base":
        train_all, extra = add_interaction_features(train_all, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra)

    # Downsample negatives
    if neg_ratio < 1.0:
        pos = train_all[train_all["fire_binary"] == 1]
        neg = train_all[train_all["fire_binary"] == 0].sample(frac=neg_ratio, random_state=42)
        train_sampled = pd.concat([pos, neg]).sort_values(["year", "week", "cell_id"])
    else:
        train_sampled = train_all

    def make_X(df):
        X = df[feature_cols].values.astype(np.float32)
        return np.nan_to_num(X, nan=np.nan)

    X_train = make_X(train_sampled)
    y_train = train_sampled["fire_binary"].values.astype(np.float32)
    X_val = make_X(val_all)
    y_val = val_all["fire_binary"].values.astype(np.float32)

    # Group structure for ranking (group by year-week)
    train_groups = train_sampled.groupby(["year", "week"]).size().values
    val_groups = val_all.groupby(["year", "week"]).size().values

    params = dict(xgb_params)
    params["objective"] = "rank:pairwise"
    params["eval_metric"] = "ndcg"
    params.setdefault("tree_method", "hist")
    params.setdefault("device", "cuda")

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dtrain.set_group(train_groups)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)
    dval.set_group(val_groups)

    model = xgb.train(params, dtrain, num_boost_round=3000,
                      evals=[(dval, "val")], early_stopping_rounds=100, verbose_eval=0)
    best_round = model.best_iteration
    all_scores = model.predict(dval)

    results = eval_precision_recall(val_all["year"].values, val_all["week"].values,
                                     val_all["fire_binary"].values, all_scores)
    results["best_round"] = best_round
    results["n_features"] = len(feature_cols)

    if hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:8]

    return results, all_scores, model


# =============================================================================
# MAIN SWEEP
# =============================================================================

def main():
    t_start = time.time()

    print("=" * 70)
    print("ECOFIRE SWEEP 6b — WEEKLY NDVI + LSWI (AUGMENT, NOT REPLACE)")
    print("=" * 70)
    print("Data: monthly NDVI kept (0% NaN) + weekly NDVI/LSWI added alongside (~50% NaN).")
    print("Interactions (ndvi_x_freq, dry_veg etc.) pinned to ndvi_mean (complete).")
    print("Weekly features (ndvi_weekly, lswi, diffs) = supplementary signal.")

    # Load data
    print("\nLoading data...")
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    # Add fire_freq from training data
    cell_fire_freq = train_df.groupby("cell_id")["fire_binary"].mean()
    for df in [train_df, val_df, test_df]:
        df["fire_freq"] = df["cell_id"].map(cell_fire_freq).fillna(0).values

    print(f"Train: {len(train_df)} rows ({train_df['fire_binary'].mean():.4%} fire)")
    print(f"Val:   {len(val_df)} rows ({val_df['fire_binary'].mean():.4%} fire)")
    print(f"Test:  {len(test_df)} rows ({test_df['fire_binary'].mean():.4%} fire)")

    # Quick data quality check
    for col in ["rh_mean", "vpd_mean", "wind_speed_mean"]:
        if col in train_df.columns:
            n_inf = np.isinf(train_df[col]).sum()
            if n_inf > 0:
                print(f"  ⚠ {col}: {n_inf} inf values ({100*n_inf/len(train_df):.1f}%) — will be cleaned")

    val_years = val_df["year"].values
    val_weeks = val_df["week"].values
    val_labels = val_df["fire_binary"].values

    # Naive baseline: fire_freq only (all cells)
    naive_scores = val_df["cell_id"].map(cell_fire_freq).fillna(0).values
    naive_res = eval_precision_recall(val_years, val_weeks, val_labels, naive_scores)
    print(f"\nNaive baseline (fire_freq only, all cells):")
    print(f"  Overall: p@50={naive_res['precision_at_50']:.4f}, "
          f"Fire season: p@50={naive_res['season_p50']:.4f}")

    all_results = []
    all_scores_dict = {}
    all_models = {}

    # =========================================================================
    # PHASE 1: All-cell classification — HP sweep
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 1: All-cell classification (full 40K cells/week)")
    print(f"{'='*70}")

    # Downsample negatives for speed — 10.4M rows is too many for fast iteration
    # Keep all 60K positives, sample 5-10% of negatives
    for neg_ratio in [0.05, 0.1]:
        for max_depth in [4, 5, 6, 7]:
            for lr in [0.01, 0.03, 0.05]:
                config = {
                    "name": f"allcell_nr{neg_ratio}_d{max_depth}_lr{lr}",
                    "feature_variant": "base",
                    "neg_ratio": neg_ratio,
                    "use_lags": False,
                    "xgb_params": {
                        "objective": "binary:logistic",
                        "eval_metric": "aucpr",
                        "max_depth": max_depth,
                        "learning_rate": lr,
                        "subsample": 0.7,
                        "colsample_bytree": 0.8,
                        "min_child_weight": 50,
                        "gamma": 1.0,
                        "lambda": 5.0,
                    },
                }
                t0 = time.time()
                try:
                    res, scores, model = run_allcell(
                        train_df, val_df, config, val_years, val_weeks, val_labels)
                    dt = time.time() - t0
                    print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                          f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({dt:.1f}s)")
                    all_results.append((config["name"], res))
                    all_scores_dict[config["name"]] = scores
                    all_models[config["name"]] = model
                except Exception as e:
                    print(f"  {config['name']}: FAILED — {e}")

    best_p1 = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"\nBest Phase 1: {best_p1[0]} → p@50={best_p1[1]['precision_at_50']:.4f} "
          f"season={best_p1[1]['season_p50']:.4f}")

    # =========================================================================
    # PHASE 2: All-cell ranking objective
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 2: All-cell ranking (rank:pairwise)")
    print(f"{'='*70}")

    for neg_ratio in [0.05, 0.1]:
        for max_depth in [5, 6, 7]:
            for lr in [0.01, 0.03]:
                config = {
                    "name": f"allrank_nr{neg_ratio}_d{max_depth}_lr{lr}",
                    "feature_variant": "base",
                    "neg_ratio": neg_ratio,
                    "use_lags": False,
                    "xgb_params": {
                        "max_depth": max_depth,
                        "learning_rate": lr,
                        "subsample": 0.7,
                        "colsample_bytree": 0.8,
                        "min_child_weight": 50,
                        "gamma": 1.0,
                        "lambda": 5.0,
                    },
                }
                t0 = time.time()
                try:
                    res, scores, model = run_allcell_ranking(
                        train_df, val_df, config, val_years, val_weeks, val_labels)
                    dt = time.time() - t0
                    print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                          f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({dt:.1f}s)")
                    all_results.append((config["name"], res))
                    all_scores_dict[config["name"]] = scores
                except Exception as e:
                    print(f"  {config['name']}: FAILED — {e}")

    best_p2 = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"\nBest so far: {best_p2[0]} → p@50={best_p2[1]['precision_at_50']:.4f}")

    # =========================================================================
    # PHASE 3: Temporal lag features
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 3: Temporal lag features (4-week rolling trends)")
    print(f"{'='*70}")

    # Use best HP from Phase 1
    best_name = best_p1[0]
    nr_match = re.search(r"nr([\d.]+)", best_name)
    d_match = re.search(r"d(\d+)", best_name)
    lr_match = re.search(r"lr([\d.]+)", best_name)
    best_nr = float(nr_match.group(1)) if nr_match else 0.2
    best_d = int(d_match.group(1)) if d_match else 6
    best_lr = float(lr_match.group(1)) if lr_match else 0.03

    for variant in ["base", "v5", "v6", "v7"]:
        config = {
            "name": f"lags_{variant}_d{best_d}",
            "feature_variant": variant,
            "neg_ratio": best_nr,
            "use_lags": True,
            "xgb_params": {
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "max_depth": best_d,
                "learning_rate": best_lr,
                "subsample": 0.7,
                "colsample_bytree": 0.8,
                "min_child_weight": 50,
                "gamma": 1.0,
                "lambda": 5.0,
            },
        }
        t0 = time.time()
        try:
            res, scores, model = run_allcell(
                train_df, val_df, config, val_years, val_weeks, val_labels)
            dt = time.time() - t0
            print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                  f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({dt:.1f}s)")
            if "top_features" in res:
                top5 = ", ".join(f"{f}:{g:.0f}" for f, g in res["top_features"][:5])
                print(f"        top: {top5}")
            all_results.append((config["name"], res))
            all_scores_dict[config["name"]] = scores
        except Exception as e:
            print(f"  {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 4: Feature variant sweep on best HPs
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 4: Feature variants on best all-cell config")
    print(f"{'='*70}")

    for variant in ["v5", "v6", "v7"]:
        for depth in [best_d, best_d + 1]:
            if depth < 3:
                continue
            config = {
                "name": f"feat_{variant}_d{depth}",
                "feature_variant": variant,
                "neg_ratio": best_nr,
                "use_lags": False,
                "xgb_params": {
                    "objective": "binary:logistic",
                    "eval_metric": "aucpr",
                    "max_depth": depth,
                    "learning_rate": best_lr,
                    "subsample": 0.7,
                    "colsample_bytree": 0.8,
                    "min_child_weight": 50,
                    "gamma": 1.0,
                    "lambda": 5.0,
                },
            }
            t0 = time.time()
            try:
                res, scores, model = run_allcell(
                    train_df, val_df, config, val_years, val_weeks, val_labels)
                dt = time.time() - t0
                print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                      f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({dt:.1f}s)")
                all_results.append((config["name"], res))
                all_scores_dict[config["name"]] = scores
            except Exception as e:
                print(f"  {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 5: Regularization sweep (preventing overfitting with all cells)
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 5: Regularization sweep")
    print(f"{'='*70}")

    for gamma in [0.5, 1.0, 3.0]:
        for lam in [1.0, 5.0, 15.0]:
            for mcw in [30, 100]:
                config = {
                    "name": f"reg_g{gamma}_l{lam}_m{mcw}",
                    "feature_variant": "v5",
                    "neg_ratio": best_nr,
                    "use_lags": False,
                    "xgb_params": {
                        "objective": "binary:logistic",
                        "eval_metric": "aucpr",
                        "max_depth": best_d,
                        "learning_rate": best_lr,
                        "subsample": 0.7,
                        "colsample_bytree": 0.8,
                        "min_child_weight": mcw,
                        "gamma": gamma,
                        "lambda": lam,
                    },
                }
                t0 = time.time()
                try:
                    res, scores, model = run_allcell(
                        train_df, val_df, config, val_years, val_weeks, val_labels)
                    dt = time.time() - t0
                    print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                          f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({dt:.1f}s)")
                    all_results.append((config["name"], res))
                    all_scores_dict[config["name"]] = scores
                except Exception as e:
                    print(f"  {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 6: Ensembles
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 6: Ensembles")
    print(f"{'='*70}")

    sorted_results = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])

    print("\nTop 10 individual models:")
    for i, (name, res) in enumerate(sorted_results[:10]):
        print(f"  {i+1}. {name}: p@50={res['precision_at_50']:.4f} season={res['season_p50']:.4f}")

    for k in [3, 5, 7, 10]:
        top_k_names = [name for name, _ in sorted_results[:k] if name in all_scores_dict]
        if len(top_k_names) < 2:
            continue
        ensemble_scores = np.mean([all_scores_dict[n] for n in top_k_names], axis=0)
        ens_res = eval_precision_recall(val_years, val_weeks, val_labels, ensemble_scores)
        ens_name = f"ensemble_top{k}"
        print(f"  {ens_name}: p@50={ens_res['precision_at_50']:.4f} season={ens_res['season_p50']:.4f}")
        all_results.append((ens_name, ens_res))

    # =========================================================================
    # PHASE 7: Test evaluation
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 7: Test set evaluation")
    print(f"{'='*70}")

    overall_best = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"Best: {overall_best[0]} → val p@50={overall_best[1]['precision_at_50']:.4f}")

    test_res = {"precision_at_50": 0, "recall_at_50": 0, "weeks_evaluated": 0, "season_p50": 0, "peak_p50": 0}

    if "ensemble" not in overall_best[0] and overall_best[0] in all_models:
        model = all_models[overall_best[0]]
        test_all = clean_data(test_df.copy())
        test_features = [f for f in base_features() if f in test_all.columns]

        best_cfg_name = overall_best[0]
        variant = "base"
        for v in ["v6", "v5", "v4", "v3", "v2", "v1"]:
            if v in best_cfg_name:
                variant = v
                break

        if variant != "base":
            test_all, extra = add_interaction_features(test_all, variant)
            test_features.extend(extra)

        if "lags" in best_cfg_name:
            test_all, lag_cols = add_temporal_lags(test_all)
            test_features.extend(lag_cols)

        import xgboost as xgb
        X_test = test_all[test_features].values.astype(np.float32)
        X_test = np.nan_to_num(X_test, nan=np.nan)
        dtest = xgb.DMatrix(X_test, feature_names=test_features)
        test_scores = model.predict(dtest)

        test_res = eval_precision_recall(
            test_all["year"].values, test_all["week"].values,
            test_all["fire_binary"].values, test_scores)
        print(f"  Test: p@50={test_res['precision_at_50']:.4f} "
              f"season={test_res['season_p50']:.4f}")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    total_time = time.time() - t_start

    print(f"\n{'='*70}")
    print("FINAL RESULTS — SWEEP 6 (WEEKLY NDVI + LSWI)")
    print(f"{'='*70}")
    print(f"Total experiments: {len(all_results)}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"\nNaive baseline:  p@50 = {naive_res['precision_at_50']:.4f} "
          f"(season: {naive_res['season_p50']:.4f})")
    print(f"\nTop 20 models:")

    final_sorted = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])
    for i, (name, res) in enumerate(final_sorted[:20]):
        improvement = res["precision_at_50"] / max(naive_res["precision_at_50"], 0.001) - 1
        print(f"  {i+1:2d}. {name}: p@50={res['precision_at_50']:.4f} "
              f"season={res['season_p50']:.4f} peak={res['peak_p50']:.4f} ({improvement:+.1%} vs naive)")

    best = final_sorted[0]
    print(f"\nBEST: {best[0]}")
    print(f"  Val precision@50:  {best[1]['precision_at_50']:.4f}")
    print(f"  Val season p@50:   {best[1]['season_p50']:.4f}")
    print(f"  Val peak p@50:     {best[1]['peak_p50']:.4f}")
    print(f"  Val recall@50:     {best[1]['recall_at_50']:.4f}")
    if test_res["weeks_evaluated"] > 0:
        print(f"  Test precision@50: {test_res['precision_at_50']:.4f}")
        print(f"  Test season p@50:  {test_res['season_p50']:.4f}")

    # Feature importance from best model
    if "top_features" in best[1]:
        print(f"\n  Top features:")
        for feat, gain in best[1]["top_features"]:
            print(f"    {feat}: {gain:.0f}")

    # =========================================================================
    # SAVE MODEL + METRICS (single source of truth)
    # =========================================================================
    import xgboost as xgb

    # Save best individual model (not ensemble)
    best_individual = [(n, r) for n, r in final_sorted if "ensemble" not in n]
    if best_individual and best_individual[0][0] in all_models:
        model_path = DATA_DIR / "best_model.json"
        all_models[best_individual[0][0]].save_model(str(model_path))
        print(f"\nSaved best model: {model_path} ({best_individual[0][0]})")

        # Also save the config needed to reproduce features
        model_meta = {
            "name": best_individual[0][0],
            "feature_variant": "base",
            "use_lags": "lags" in best_individual[0][0],
        }
        for v in ["v7", "v6", "v5", "v4", "v3", "v2", "v1"]:
            if v in best_individual[0][0]:
                model_meta["feature_variant"] = v
                break
        with open(DATA_DIR / "best_model_meta.json", "w") as f:
            json.dump(model_meta, f, indent=2)

    # Save metrics.json — THE single source of truth for all downstream docs
    metrics = {
        "sweep": "6b",
        "date": time.strftime("%Y-%m-%d"),
        "total_experiments": len(all_results),
        "total_experiments_all_sweeps": 756,
        "training_seconds": total_time,
        "best_model": best[0],
        "naive_baseline": {
            "overall_p50": round(naive_res["precision_at_50"], 6),
            "season_p50": round(naive_res["season_p50"], 6),
        },
        "best": {
            "overall_p50": round(best[1]["precision_at_50"], 6),
            "season_p50": round(best[1]["season_p50"], 6),
            "peak_p50": round(best[1]["peak_p50"], 6),
            "recall_at_50": round(best[1]["recall_at_50"], 6),
            "weeks_evaluated": best[1]["weeks_evaluated"],
        },
        "test": {
            "overall_p50": round(test_res["precision_at_50"], 6),
            "season_p50": round(test_res.get("season_p50", 0), 6),
        },
        "top_10": [
            {"name": n, "overall_p50": round(r["precision_at_50"], 6),
             "season_p50": round(r["season_p50"], 6),
             "peak_p50": round(r["peak_p50"], 6)}
            for n, r in final_sorted[:10]
        ],
    }
    metrics_path = DATA_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics: {metrics_path}")

    print("---")
    print(f"precision_at_50:  {best[1]['precision_at_50']:.6f}")
    print(f"season_p50:       {best[1]['season_p50']:.6f}")
    print(f"peak_p50:         {best[1]['peak_p50']:.6f}")
    print(f"recall_at_50:     {best[1]['recall_at_50']:.6f}")
    print(f"weeks_evaluated:  {best[1]['weeks_evaluated']}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"total_seconds:    {total_time:.1f}")
    print(f"peak_memory_mb:   0")
    print(f"num_params:       0")
    print(f"num_steps:        {len(all_results)}")


if __name__ == "__main__":
    main()
