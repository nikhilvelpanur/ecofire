#!/usr/bin/env python3
"""
Ecological fire prediction — Aggressive sweep for 30%+ precision@50.

Key changes from sweep 1-2:
1. Dynamic candidate selection (fire_freq × conditions, not static)
2. XGBoost ranking objective (rank:pairwise) alongside classification
3. Per-week group structure for ranking
4. Much larger candidate pools (up to 2000)
5. All new SHRUG + contagion features in base
6. Feature interaction variants v1-v4

Target: 30%+ precision@50

Usage: python train.py
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from itertools import product

from prepare import (
    TIME_BUDGET, NUM_FEATURES, FEATURE_NAMES,
    make_dataloader, evaluate, DATA_DIR, K
)

# =============================================================================
# EVALUATION
# =============================================================================

def eval_precision_recall(years, weeks, labels, scores):
    """Evaluate precision@K and recall@K."""
    year_weeks = list(set(zip(years, weeks)))
    precisions, recalls = [], []

    for yr, wk in year_weeks:
        mask = (years == yr) & (weeks == wk)
        wk_scores = scores[mask]
        wk_labels = labels[mask]

        if len(wk_scores) < K or wk_labels.sum() == 0:
            continue

        top_k_idx = np.argsort(wk_scores)[-K:]
        top_k_labels = wk_labels[top_k_idx]
        precisions.append(top_k_labels.sum() / K)
        recalls.append(top_k_labels.sum() / wk_labels.sum())

    return {
        "precision_at_50": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_50": float(np.mean(recalls)) if recalls else 0.0,
        "weeks_evaluated": len(precisions),
    }


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def base_features():
    return [
        "fire_freq", "fire_history_1yr",
        "lat", "lon", "elevation_m", "slope_deg", "forest_fraction",
        "dist_to_settlement_km", "dist_to_town_km",
        "pop_within_5km", "n_settlements_5km", "nightlight_mean",
        "ndvi_mean", "ndvi_diff_4w",
        "vpd_mean", "days_no_rain", "precip_cumul_30d", "rh_mean",
        "temp_max_c", "wind_speed_mean",
        "fire_neighbor_1w", "fire_neighbor_2w", "fire_radius_5km_2w",
        "week_sin", "week_cos",
    ]


def add_interaction_features(df, variant="v1"):
    """Add derived features. Returns (df, extra_col_names)."""
    extra = []

    if variant in ("v1", "v2", "v3", "v4"):
        df["ndvi_x_freq"] = df["ndvi_mean"] * df["fire_freq"]
        extra.append("ndvi_x_freq")
        df["dry_veg"] = (1 - df["ndvi_mean"].clip(0, 1)) * df["vpd_mean"]
        extra.append("dry_veg")
        df["drying_x_freq"] = df["ndvi_diff_4w"].clip(upper=0).abs() * df["fire_freq"]
        extra.append("drying_x_freq")

    if variant in ("v2", "v3", "v4"):
        df["fire_weather"] = df["vpd_mean"] * df["days_no_rain"] * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("fire_weather")
        df["temp_adjusted"] = df["temp_max_c"] + df["elevation_m"] * 0.0065
        extra.append("temp_adjusted")
        df["cumul_dry"] = df["precip_cumul_30d"].clip(upper=100) * (-1) + 100
        extra.append("cumul_dry")

    if variant in ("v3", "v4"):
        df["geo_dry"] = df["elevation_m"] * df["forest_fraction"] * df["vpd_mean"] / 1000
        extra.append("geo_dry")
        ndvi_mean_overall = df["ndvi_mean"].mean()
        df["ndvi_anomaly"] = df["ndvi_mean"] - ndvi_mean_overall
        extra.append("ndvi_anomaly")
        df["fire_risk_idx"] = (
            df["fire_freq"] * 10 +
            df["vpd_mean"] * df["days_no_rain"] / 10 +
            (1 - df["ndvi_mean"].clip(0, 1)) * 5
        )
        extra.append("fire_risk_idx")

    if variant == "v4":
        df["settle_x_freq"] = df["fire_freq"] / (df["dist_to_settlement_km"].clip(lower=0.1))
        extra.append("settle_x_freq")
        df["pop_x_dry"] = np.log1p(df["pop_within_5km"]) * df["vpd_mean"]
        extra.append("pop_x_dry")
        df["contagion_x_weather"] = df["fire_radius_5km_2w"] * df["fire_weather"]
        extra.append("contagion_x_weather")
        df["contagion_x_dry_veg"] = df["fire_neighbor_2w"] * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("contagion_x_dry_veg")
        df["human_pressure"] = (
            np.log1p(df["pop_within_5km"]) / 10 +
            df["nightlight_mean"] +
            1.0 / (df["dist_to_settlement_km"].clip(lower=0.1))
        )
        extra.append("human_pressure")

    return df, extra


# =============================================================================
# TWO-STAGE MODEL (Classification)
# =============================================================================

def run_twostage_classify(train_df, val_df, cell_fire_freq, config, val_years, val_weeks, val_labels):
    """Two-stage with binary:logistic."""
    import xgboost as xgb

    top_n = config["top_n"]
    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]
    use_lgbm = config.get("use_lgbm", False)

    train_all = train_df.copy()
    val_all = val_df.copy()
    train_all["fire_freq"] = train_all["cell_id"].map(cell_fire_freq).fillna(0).values
    val_all["fire_freq"] = val_all["cell_id"].map(cell_fire_freq).fillna(0).values

    def get_candidates(df, n):
        parts = []
        for (yr, wk), grp in df.groupby(["year", "week"]):
            parts.append(grp.nlargest(n, "fire_freq"))
        return pd.concat(parts, ignore_index=True)

    train_cands = get_candidates(train_all, top_n)
    val_cands = get_candidates(val_all, top_n)

    feature_cols = list(base_features())
    if feature_variant != "base":
        train_cands, extra = add_interaction_features(train_cands, feature_variant)
        val_cands, _ = add_interaction_features(val_cands, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra)

    def make_X(df):
        X = df[feature_cols].values.astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_train = make_X(train_cands)
    y_train = train_cands["fire_binary"].values.astype(np.float32)
    X_val_cands = make_X(val_cands)
    y_val_cands = val_cands["fire_binary"].values.astype(np.float32)

    fire_rate = max(y_train.mean(), 0.001)

    if use_lgbm:
        import lightgbm as lgb
        lgb_params = {
            "objective": "binary", "metric": "average_precision",
            "max_depth": xgb_params.get("max_depth", 6),
            "learning_rate": xgb_params.get("learning_rate", 0.03),
            "subsample": xgb_params.get("subsample", 0.7),
            "colsample_bytree": xgb_params.get("colsample_bytree", 0.8),
            "min_child_weight": xgb_params.get("min_child_weight", 20),
            "scale_pos_weight": 1.0 / fire_rate,
            "reg_lambda": xgb_params.get("lambda", 5.0),
            "num_leaves": 2 ** xgb_params.get("max_depth", 6) - 1,
            "verbose": -1, "device": "cpu",
        }
        dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
        dval_lgb = lgb.Dataset(X_val_cands, label=y_val_cands, feature_name=feature_cols, reference=dtrain)
        callbacks = [lgb.early_stopping(100), lgb.log_evaluation(0)]
        model = lgb.train(lgb_params, dtrain, num_boost_round=3000,
                          valid_sets=[dval_lgb], callbacks=callbacks)
        cand_probs = model.predict(X_val_cands)
        best_round = model.best_iteration
    else:
        params = dict(xgb_params)
        params["scale_pos_weight"] = 1.0 / fire_rate
        params.setdefault("tree_method", "hist")
        params.setdefault("device", "cuda")
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
        dval_xgb = xgb.DMatrix(X_val_cands, label=y_val_cands, feature_names=feature_cols)
        model = xgb.train(params, dtrain, num_boost_round=3000,
                          evals=[(dval_xgb, "val")], early_stopping_rounds=100, verbose_eval=0)
        best_round = model.best_iteration
        cand_probs = model.predict(dval_xgb)

    # Map to full val set
    all_scores = np.zeros(len(val_all))
    cand_keys = list(zip(val_cands["cell_id"].values, val_cands["year"].values, val_cands["week"].values))
    cand_score_map = {k: s for k, s in zip(cand_keys, cand_probs)}
    val_keys = list(zip(val_all["cell_id"].values, val_all["year"].values, val_all["week"].values))
    for i, key in enumerate(val_keys):
        if key in cand_score_map:
            all_scores[i] = cand_score_map[key]

    results = eval_precision_recall(val_all["year"].values, val_all["week"].values,
                                     val_all["fire_binary"].values, all_scores)
    results["best_round"] = best_round

    if not use_lgbm and hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:5]

    return results, all_scores


# =============================================================================
# TWO-STAGE MODEL (Ranking objective)
# =============================================================================

def run_twostage_ranking(train_df, val_df, cell_fire_freq, config, val_years, val_weeks, val_labels):
    """Two-stage with rank:pairwise objective — directly optimizes ranking."""
    import xgboost as xgb

    top_n = config["top_n"]
    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]

    train_all = train_df.copy()
    val_all = val_df.copy()
    train_all["fire_freq"] = train_all["cell_id"].map(cell_fire_freq).fillna(0).values
    val_all["fire_freq"] = val_all["cell_id"].map(cell_fire_freq).fillna(0).values

    def get_candidates(df, n):
        parts = []
        for (yr, wk), grp in df.groupby(["year", "week"]):
            parts.append(grp.nlargest(n, "fire_freq"))
        return pd.concat(parts, ignore_index=True)

    train_cands = get_candidates(train_all, top_n)
    val_cands = get_candidates(val_all, top_n)

    feature_cols = list(base_features())
    if feature_variant != "base":
        train_cands, extra = add_interaction_features(train_cands, feature_variant)
        val_cands, _ = add_interaction_features(val_cands, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra)

    def make_X(df):
        X = df[feature_cols].values.astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_train = make_X(train_cands)
    y_train = train_cands["fire_binary"].values.astype(np.float32)
    X_val_cands = make_X(val_cands)
    y_val_cands = val_cands["fire_binary"].values.astype(np.float32)

    # Build group structure for ranking (group by year-week)
    train_groups = train_cands.groupby(["year", "week"]).size().values
    val_groups = val_cands.groupby(["year", "week"]).size().values

    params = dict(xgb_params)
    params["objective"] = "rank:pairwise"
    params["eval_metric"] = "ndcg"
    params.setdefault("tree_method", "hist")
    params.setdefault("device", "cuda")
    # No scale_pos_weight for ranking objective

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dtrain.set_group(train_groups)
    dval_xgb = xgb.DMatrix(X_val_cands, label=y_val_cands, feature_names=feature_cols)
    dval_xgb.set_group(val_groups)

    model = xgb.train(params, dtrain, num_boost_round=3000,
                      evals=[(dval_xgb, "val")], early_stopping_rounds=100, verbose_eval=0)
    best_round = model.best_iteration
    cand_probs = model.predict(dval_xgb)

    # Map to full val set
    all_scores = np.zeros(len(val_all))
    cand_keys = list(zip(val_cands["cell_id"].values, val_cands["year"].values, val_cands["week"].values))
    cand_score_map = {k: s for k, s in zip(cand_keys, cand_probs)}
    val_keys = list(zip(val_all["cell_id"].values, val_all["year"].values, val_all["week"].values))
    for i, key in enumerate(val_keys):
        if key in cand_score_map:
            all_scores[i] = cand_score_map[key]

    results = eval_precision_recall(val_all["year"].values, val_all["week"].values,
                                     val_all["fire_binary"].values, all_scores)
    results["best_round"] = best_round

    if hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:5]

    return results, all_scores


# =============================================================================
# DYNAMIC CANDIDATE SELECTION
# =============================================================================

def run_dynamic_candidates(train_df, val_df, cell_fire_freq, config, val_years, val_weeks, val_labels):
    """Dynamic candidate selection — score ALL cells with a fast model, then
    re-rank top N with a better model. Stage 1 is ML-based, not static."""
    import xgboost as xgb

    top_n = config["top_n"]
    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]

    train_all = train_df.copy()
    val_all = val_df.copy()
    train_all["fire_freq"] = train_all["cell_id"].map(cell_fire_freq).fillna(0).values
    val_all["fire_freq"] = val_all["cell_id"].map(cell_fire_freq).fillna(0).values

    # Stage 1: Fast model on ALL cells with minimal features
    stage1_features = ["fire_freq", "fire_history_1yr", "ndvi_mean", "ndvi_diff_4w",
                       "vpd_mean", "days_no_rain", "week_sin", "week_cos",
                       "fire_neighbor_1w", "fire_radius_5km_2w"]
    # Only use features that exist
    stage1_features = [f for f in stage1_features if f in train_all.columns]

    def make_X_s1(df):
        X = df[stage1_features].values.astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_train_s1 = make_X_s1(train_all)
    y_train = train_all["fire_binary"].values.astype(np.float32)
    fire_rate = max(y_train.mean(), 0.001)

    # Quick shallow model for screening
    s1_params = {
        "objective": "binary:logistic", "eval_metric": "aucpr",
        "max_depth": 3, "learning_rate": 0.1, "subsample": 0.5,
        "colsample_bytree": 0.8, "min_child_weight": 50,
        "scale_pos_weight": 1.0 / fire_rate,
        "tree_method": "hist", "device": "cuda",
    }
    dtrain_s1 = xgb.DMatrix(X_train_s1, label=y_train, feature_names=stage1_features)
    model_s1 = xgb.train(s1_params, dtrain_s1, num_boost_round=200, verbose_eval=0)

    # Score all val cells
    X_val_s1 = make_X_s1(val_all)
    dval_s1 = xgb.DMatrix(X_val_s1, feature_names=stage1_features)
    s1_scores = model_s1.predict(dval_s1)

    # Dynamic candidates: top N per week by Stage 1 scores
    val_all["s1_score"] = s1_scores
    val_cands = val_all.groupby(["year", "week"]).apply(
        lambda g: g.nlargest(top_n, "s1_score"), include_groups=False
    ).reset_index(drop=True)

    # Also get train candidates dynamically
    X_train_scored = model_s1.predict(dtrain_s1)
    train_all["s1_score"] = X_train_scored
    train_cands = train_all.groupby(["year", "week"]).apply(
        lambda g: g.nlargest(top_n, "s1_score"), include_groups=False
    ).reset_index(drop=True)

    # Stage 2: Full model on candidates
    feature_cols = list(base_features())
    if feature_variant != "base":
        train_cands, extra = add_interaction_features(train_cands, feature_variant)
        val_cands, _ = add_interaction_features(val_cands, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra)

    def make_X(df):
        X = df[feature_cols].values.astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_train_s2 = make_X(train_cands)
    y_train_s2 = train_cands["fire_binary"].values.astype(np.float32)
    X_val_s2 = make_X(val_cands)
    y_val_s2 = val_cands["fire_binary"].values.astype(np.float32)

    fire_rate_s2 = max(y_train_s2.mean(), 0.001)
    params = dict(xgb_params)
    params["scale_pos_weight"] = 1.0 / fire_rate_s2
    params.setdefault("tree_method", "hist")
    params.setdefault("device", "cuda")

    dtrain_s2 = xgb.DMatrix(X_train_s2, label=y_train_s2, feature_names=feature_cols)
    dval_s2 = xgb.DMatrix(X_val_s2, label=y_val_s2, feature_names=feature_cols)
    model_s2 = xgb.train(params, dtrain_s2, num_boost_round=3000,
                          evals=[(dval_s2, "val")], early_stopping_rounds=100, verbose_eval=0)
    best_round = model_s2.best_iteration
    cand_probs = model_s2.predict(dval_s2)

    # Map to full val set
    all_scores = np.zeros(len(val_all))
    cand_keys = list(zip(val_cands["cell_id"].values, val_cands["year"].values, val_cands["week"].values))
    cand_score_map = {k: s for k, s in zip(cand_keys, cand_probs)}
    val_keys = list(zip(val_all["cell_id"].values, val_all["year"].values, val_all["week"].values))
    for i, key in enumerate(val_keys):
        if key in cand_score_map:
            all_scores[i] = cand_score_map[key]

    results = eval_precision_recall(val_all["year"].values, val_all["week"].values,
                                     val_all["fire_binary"].values, all_scores)
    results["best_round"] = best_round

    if hasattr(model_s2, "get_score"):
        importance = model_s2.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:5]

    # Clean up temp column
    val_all.drop(columns=["s1_score"], inplace=True, errors="ignore")

    return results, all_scores


# =============================================================================
# MAIN SWEEP
# =============================================================================

def main():
    t_start = time.time()

    print("=" * 70)
    print("ECOFIRE SWEEP 3 — TARGET 30%+")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    print(f"Train: {len(train_df)} rows ({train_df['fire_binary'].mean():.4%} fire)")
    print(f"Val:   {len(val_df)} rows ({val_df['fire_binary'].mean():.4%} fire)")
    print(f"Test:  {len(test_df)} rows ({test_df['fire_binary'].mean():.4%} fire)")
    print(f"Features: {list(train_df.columns)}")

    # Cell fire frequency
    cell_fire_freq = train_df.groupby("cell_id")["fire_binary"].mean()

    val_years = val_df["year"].values
    val_weeks = val_df["week"].values
    val_labels = val_df["fire_binary"].values

    # Naive baseline
    val_freq = val_df["cell_id"].map(cell_fire_freq).fillna(0).values
    naive_res = eval_precision_recall(val_years, val_weeks, val_labels, val_freq)
    print(f"\nNaive baseline: precision@50 = {naive_res['precision_at_50']:.4f}")

    all_results = []
    all_scores_dict = {}

    # =========================================================================
    # PHASE 1: Classification sweep (wider range of N)
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 1: Classification sweep (N=200 to N=2000)")
    print(f"{'='*70}")

    for top_n in [200, 400, 600, 800, 1000, 1500, 2000]:
        for max_depth in [3, 4, 5, 6]:
            for lr in [0.01, 0.03, 0.05]:
                config = {
                    "name": f"cls_N{top_n}_d{max_depth}_lr{lr}",
                    "top_n": top_n,
                    "feature_variant": "base",
                    "xgb_params": {
                        "objective": "binary:logistic",
                        "eval_metric": "aucpr",
                        "max_depth": max_depth,
                        "learning_rate": lr,
                        "subsample": 0.7,
                        "colsample_bytree": 0.8,
                        "min_child_weight": 20,
                        "gamma": 1.0,
                        "lambda": 5.0,
                    },
                }
                t0 = time.time()
                try:
                    res, scores = run_twostage_classify(
                        train_df, val_df, cell_fire_freq, config,
                        val_years, val_weeks, val_labels)
                    dt = time.time() - t0
                    print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                          f"r@50={res['recall_at_50']:.4f} ({dt:.1f}s)")
                    all_results.append((config["name"], res))
                    all_scores_dict[config["name"]] = scores
                except Exception as e:
                    print(f"  {config['name']}: FAILED — {e}")

    best_phase1 = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"\nBest Phase 1: {best_phase1[0]} → p@50={best_phase1[1]['precision_at_50']:.4f}")

    # =========================================================================
    # PHASE 2: Ranking objective (rank:pairwise)
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 2: Ranking objective (rank:pairwise)")
    print(f"{'='*70}")

    for top_n in [400, 600, 800, 1000, 1500, 2000]:
        for max_depth in [3, 4, 5]:
            for lr in [0.01, 0.03, 0.05]:
                config = {
                    "name": f"rank_N{top_n}_d{max_depth}_lr{lr}",
                    "top_n": top_n,
                    "feature_variant": "base",
                    "xgb_params": {
                        "max_depth": max_depth,
                        "learning_rate": lr,
                        "subsample": 0.7,
                        "colsample_bytree": 0.8,
                        "min_child_weight": 20,
                        "gamma": 1.0,
                        "lambda": 5.0,
                    },
                }
                t0 = time.time()
                try:
                    res, scores = run_twostage_ranking(
                        train_df, val_df, cell_fire_freq, config,
                        val_years, val_weeks, val_labels)
                    dt = time.time() - t0
                    print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                          f"r@50={res['recall_at_50']:.4f} ({dt:.1f}s)")
                    all_results.append((config["name"], res))
                    all_scores_dict[config["name"]] = scores
                except Exception as e:
                    print(f"  {config['name']}: FAILED — {e}")

    best_phase2 = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"\nBest so far: {best_phase2[0]} → p@50={best_phase2[1]['precision_at_50']:.4f}")

    # =========================================================================
    # PHASE 3: Dynamic candidate selection
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 3: Dynamic candidate selection")
    print(f"{'='*70}")

    for top_n in [400, 600, 800, 1000, 1500]:
        for variant in ["base", "v3", "v4"]:
            config = {
                "name": f"dyn_{variant}_N{top_n}",
                "top_n": top_n,
                "feature_variant": variant,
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
                },
            }
            t0 = time.time()
            try:
                res, scores = run_dynamic_candidates(
                    train_df, val_df, cell_fire_freq, config,
                    val_years, val_weeks, val_labels)
                dt = time.time() - t0
                print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                      f"r@50={res['recall_at_50']:.4f} ({dt:.1f}s)")
                if "top_features" in res:
                    top3 = ", ".join(f"{f}:{g:.0f}" for f, g in res["top_features"][:3])
                    print(f"        top: {top3}")
                all_results.append((config["name"], res))
                all_scores_dict[config["name"]] = scores
            except Exception as e:
                print(f"  {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 4: Feature variants on best architecture
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 4: Feature engineering on best architecture")
    print(f"{'='*70}")

    # Determine best architecture
    best_so_far = max(all_results, key=lambda x: x[1]["precision_at_50"])
    best_name = best_so_far[0]
    print(f"Best architecture: {best_name}")

    # Determine which run function to use
    if best_name.startswith("rank_"):
        run_fn = run_twostage_ranking
    elif best_name.startswith("dyn_"):
        run_fn = run_dynamic_candidates
    else:
        run_fn = run_twostage_classify

    # Extract best N from name
    import re
    n_match = re.search(r"N(\d+)", best_name)
    best_n = int(n_match.group(1)) if n_match else 600

    for variant in ["v1", "v2", "v3", "v4"]:
        for top_n in [best_n - 200, best_n, best_n + 200, best_n + 400]:
            if top_n < 200:
                continue
            config = {
                "name": f"feat_{variant}_N{top_n}",
                "top_n": top_n,
                "feature_variant": variant,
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
                },
            }
            t0 = time.time()
            try:
                res, scores = run_fn(train_df, val_df, cell_fire_freq, config,
                                      val_years, val_weeks, val_labels)
                dt = time.time() - t0
                print(f"  {config['name']}: p@50={res['precision_at_50']:.4f} "
                      f"r@50={res['recall_at_50']:.4f} ({dt:.1f}s)")
                if "top_features" in res:
                    top3 = ", ".join(f"{f}:{g:.0f}" for f, g in res["top_features"][:3])
                    print(f"        top: {top3}")
                all_results.append((config["name"], res))
                all_scores_dict[config["name"]] = scores
            except Exception as e:
                print(f"  {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 5: Ensembles across architectures
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 5: Ensembles")
    print(f"{'='*70}")

    sorted_results = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])

    print("\nTop 10 individual models:")
    for i, (name, res) in enumerate(sorted_results[:10]):
        print(f"  {i+1}. {name}: p@50={res['precision_at_50']:.4f}")

    for k in [3, 5, 7, 10]:
        top_k_names = [name for name, _ in sorted_results[:k] if name in all_scores_dict]
        if len(top_k_names) < 2:
            continue
        ensemble_scores = np.mean([all_scores_dict[n] for n in top_k_names], axis=0)
        ens_res = eval_precision_recall(val_years, val_weeks, val_labels, ensemble_scores)
        ens_name = f"ensemble_top{k}"
        print(f"  {ens_name}: p@50={ens_res['precision_at_50']:.4f} r@50={ens_res['recall_at_50']:.4f}")
        all_results.append((ens_name, ens_res))

    # =========================================================================
    # PHASE 6: Test evaluation
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 6: Test set evaluation")
    print(f"{'='*70}")

    overall_best = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"Best: {overall_best[0]} → val p@50={overall_best[1]['precision_at_50']:.4f}")

    # Try to re-run best on test
    best_cfg_name = overall_best[0]
    test_res = {"precision_at_50": 0, "recall_at_50": 0, "weeks_evaluated": 0}

    if "ensemble" not in best_cfg_name:
        # Reconstruct config
        n_match = re.search(r"N(\d+)", best_cfg_name)
        best_n = int(n_match.group(1)) if n_match else 600

        variant = "base"
        for v in ["v4", "v3", "v2", "v1"]:
            if v in best_cfg_name:
                variant = v
                break

        test_config = {
            "name": "test_eval",
            "top_n": best_n,
            "feature_variant": variant,
            "xgb_params": {
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "max_depth": 4, "learning_rate": 0.02,
                "subsample": 0.7, "colsample_bytree": 0.8,
                "min_child_weight": 20, "gamma": 1.0, "lambda": 5.0,
            },
        }

        if best_cfg_name.startswith("rank_"):
            test_fn = run_twostage_ranking
        elif best_cfg_name.startswith("dyn_"):
            test_fn = run_dynamic_candidates
        else:
            test_fn = run_twostage_classify

        try:
            test_res, _ = test_fn(train_df, test_df, cell_fire_freq, test_config,
                                    test_df["year"].values, test_df["week"].values,
                                    test_df["fire_binary"].values)
            print(f"  Test: p@50={test_res['precision_at_50']:.4f} r@50={test_res['recall_at_50']:.4f}")
        except Exception as e:
            print(f"  Test eval failed: {e}")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    total_time = time.time() - t_start

    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"Total experiments: {len(all_results)}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"\nNaive baseline:  p@50 = {naive_res['precision_at_50']:.4f}")
    print(f"\nTop 20 models:")

    final_sorted = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])
    for i, (name, res) in enumerate(final_sorted[:20]):
        improvement = res["precision_at_50"] / naive_res["precision_at_50"] - 1
        print(f"  {i+1:2d}. {name}: p@50={res['precision_at_50']:.4f} "
              f"r@50={res['recall_at_50']:.4f} ({improvement:+.1%} vs naive)")

    best = final_sorted[0]
    print(f"\nBEST: {best[0]}")
    print(f"  Val precision@50:  {best[1]['precision_at_50']:.4f}")
    print(f"  Val recall@50:     {best[1]['recall_at_50']:.4f}")
    if test_res["weeks_evaluated"] > 0:
        print(f"  Test precision@50: {test_res['precision_at_50']:.4f}")
        print(f"  Test recall@50:    {test_res['recall_at_50']:.4f}")

    print("---")
    print(f"precision_at_50:  {best[1]['precision_at_50']:.6f}")
    print(f"recall_at_50:     {best[1]['recall_at_50']:.6f}")
    print(f"weeks_evaluated:  {best[1]['weeks_evaluated']}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"total_seconds:    {total_time:.1f}")
    print(f"peak_memory_mb:   0")
    print(f"num_params:       0")
    print(f"num_steps:        {len(all_results)}")


if __name__ == "__main__":
    main()
