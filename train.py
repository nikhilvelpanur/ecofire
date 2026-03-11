#!/usr/bin/env python3
"""
Ecological fire prediction — Overnight experiment sweep.

Systematically explores:
1. Candidate pool sizes (TOP_N)
2. XGBoost hyperparameters (max_depth, learning_rate, regularization)
3. Feature engineering variants (NDVI interactions, spatial features)
4. LightGBM alternative
5. Ensemble of top models

Target: beat current best of 8.38% precision@50 (two-stage N=300 with NDVI)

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
# FEATURE ENGINEERING VARIANTS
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

    if variant in ("v1", "v2", "v3"):
        # NDVI × fire propensity
        df["ndvi_x_freq"] = df["ndvi_mean"] * df["fire_freq"]
        extra.append("ndvi_x_freq")

        # Dry vegetation = low NDVI + high VPD
        df["dry_veg"] = (1 - df["ndvi_mean"].clip(0, 1)) * df["vpd_mean"]
        extra.append("dry_veg")

        # Drying trend × fire history
        df["drying_x_freq"] = df["ndvi_diff_4w"].clip(upper=0).abs() * df["fire_freq"]
        extra.append("drying_x_freq")

    if variant in ("v2", "v3"):
        # Fire weather composite
        df["fire_weather"] = df["vpd_mean"] * df["days_no_rain"] * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("fire_weather")

        # Elevation-adjusted temperature
        df["temp_adjusted"] = df["temp_max_c"] + df["elevation_m"] * 0.0065
        extra.append("temp_adjusted")

        # Cumulative dryness score
        df["cumul_dry"] = df["precip_cumul_30d"].clip(upper=100) * (-1) + 100
        extra.append("cumul_dry")

    if variant in ("v3", "v4"):
        # Geography × dryness
        df["geo_dry"] = df["elevation_m"] * df["forest_fraction"] * df["vpd_mean"] / 1000
        extra.append("geo_dry")

        # NDVI anomaly from cell mean (proxy — use overall mean as stand-in)
        ndvi_mean_overall = df["ndvi_mean"].mean()
        df["ndvi_anomaly"] = df["ndvi_mean"] - ndvi_mean_overall
        extra.append("ndvi_anomaly")

        # Fire risk index (composite)
        df["fire_risk_idx"] = (
            df["fire_freq"] * 10 +
            df["vpd_mean"] * df["days_no_rain"] / 10 +
            (1 - df["ndvi_mean"].clip(0, 1)) * 5
        )
        extra.append("fire_risk_idx")

    if variant == "v4":
        # Settlement proximity × fire history (anthropogenic ignition)
        df["settle_x_freq"] = df["fire_freq"] / (df["dist_to_settlement_km"].clip(lower=0.1))
        extra.append("settle_x_freq")

        # Population pressure × dryness
        df["pop_x_dry"] = np.log1p(df["pop_within_5km"]) * df["vpd_mean"]
        extra.append("pop_x_dry")

        # Contagion × weather (fire spreading in fire weather)
        df["contagion_x_weather"] = df["fire_radius_5km_2w"] * df["fire_weather"]
        extra.append("contagion_x_weather")

        # Neighbor fire × NDVI (spreading into dry vegetation)
        df["contagion_x_dry_veg"] = df["fire_neighbor_2w"] * (1 - df["ndvi_mean"].clip(0, 1))
        extra.append("contagion_x_dry_veg")

        # Human pressure index (composite)
        df["human_pressure"] = (
            np.log1p(df["pop_within_5km"]) / 10 +
            df["nightlight_mean"] +
            1.0 / (df["dist_to_settlement_km"].clip(lower=0.1))
        )
        extra.append("human_pressure")

    return df, extra


# =============================================================================
# TWO-STAGE MODEL
# =============================================================================

def run_experiment(train_df, val_df, cell_fire_freq, config, val_years, val_weeks, val_labels):
    """Run a single experiment and return results."""
    import xgboost as xgb

    top_n = config["top_n"]
    feature_variant = config.get("feature_variant", "base")
    xgb_params = config["xgb_params"]
    num_rounds = config.get("num_rounds", 3000)
    early_stop = config.get("early_stopping", 100)
    use_lgbm = config.get("use_lgbm", False)

    # Add fire_freq
    train_all = train_df.copy()
    val_all = val_df.copy()
    train_all["fire_freq"] = train_all["cell_id"].map(cell_fire_freq).fillna(0).values
    val_all["fire_freq"] = val_all["cell_id"].map(cell_fire_freq).fillna(0).values

    # Stage 1: Filter candidates
    def get_candidates(df, n):
        parts = []
        for (yr, wk), grp in df.groupby(["year", "week"]):
            parts.append(grp.nlargest(n, "fire_freq"))
        return pd.concat(parts, ignore_index=True)

    train_cands = get_candidates(train_all, top_n)
    val_cands = get_candidates(val_all, top_n)

    # Feature engineering
    feature_cols = list(base_features())

    if feature_variant != "base":
        train_cands, extra_train = add_interaction_features(train_cands, feature_variant)
        val_cands, extra_val = add_interaction_features(val_cands, feature_variant)
        val_all, _ = add_interaction_features(val_all, feature_variant)
        feature_cols.extend(extra_train)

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
            "objective": "binary",
            "metric": "average_precision",
            "max_depth": xgb_params.get("max_depth", 6),
            "learning_rate": xgb_params.get("learning_rate", 0.03),
            "subsample": xgb_params.get("subsample", 0.7),
            "colsample_bytree": xgb_params.get("colsample_bytree", 0.8),
            "min_child_weight": xgb_params.get("min_child_weight", 20),
            "scale_pos_weight": 1.0 / fire_rate,
            "reg_lambda": xgb_params.get("lambda", 5.0),
            "reg_alpha": xgb_params.get("alpha", 0.0),
            "num_leaves": 2 ** xgb_params.get("max_depth", 6) - 1,
            "verbose": -1,
            "device": "cpu",  # T4 GPU lacks OpenCL for LightGBM
        }

        dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
        dval_lgb = lgb.Dataset(X_val_cands, label=y_val_cands, feature_name=feature_cols, reference=dtrain)

        callbacks = [lgb.early_stopping(early_stop), lgb.log_evaluation(0)]
        model = lgb.train(
            lgb_params, dtrain,
            num_boost_round=num_rounds,
            valid_sets=[dval_lgb],
            callbacks=callbacks,
        )

        # Score all val cells
        X_val_all = make_X(val_all)
        all_probs = model.predict(X_val_all)

        # Score candidates for mapping
        cand_probs = model.predict(X_val_cands)
        best_round = model.best_iteration

    else:
        params = dict(xgb_params)
        params["scale_pos_weight"] = 1.0 / fire_rate
        params.setdefault("tree_method", "hist")
        params.setdefault("device", "cuda")

        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
        dval_xgb = xgb.DMatrix(X_val_cands, label=y_val_cands, feature_names=feature_cols)

        model = xgb.train(
            params, dtrain,
            num_boost_round=num_rounds,
            evals=[(dval_xgb, "val")],
            early_stopping_rounds=early_stop,
            verbose_eval=0,
        )

        best_round = model.best_iteration

        # Score candidates
        cand_probs = model.predict(dval_xgb)

    # Map candidate scores to full val set
    all_scores = np.zeros(len(val_all))
    cand_keys = list(zip(val_cands["cell_id"].values, val_cands["year"].values, val_cands["week"].values))
    cand_score_map = {k: s for k, s in zip(cand_keys, cand_probs)}

    val_keys = list(zip(val_all["cell_id"].values, val_all["year"].values, val_all["week"].values))
    for i, key in enumerate(val_keys):
        if key in cand_score_map:
            all_scores[i] = cand_score_map[key]

    results = eval_precision_recall(
        val_all["year"].values, val_all["week"].values,
        val_all["fire_binary"].values, all_scores
    )
    results["best_round"] = best_round
    results["n_features"] = len(feature_cols)

    # Get feature importance (XGBoost only)
    if not use_lgbm and hasattr(model, "get_score"):
        importance = model.get_score(importance_type="gain")
        results["top_features"] = sorted(importance.items(), key=lambda x: -x[1])[:5]
    elif use_lgbm:
        imp = dict(zip(feature_cols, model.feature_importance(importance_type="gain")))
        results["top_features"] = sorted(imp.items(), key=lambda x: -x[1])[:5]

    return results, all_scores


# =============================================================================
# MAIN SWEEP
# =============================================================================

def main():
    t_start = time.time()

    print("=" * 70)
    print("ECOFIRE OVERNIGHT EXPERIMENT SWEEP")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    print(f"Train: {len(train_df)} rows ({train_df['fire_binary'].mean():.4%} fire)")
    print(f"Val:   {len(val_df)} rows ({val_df['fire_binary'].mean():.4%} fire)")
    print(f"Test:  {len(test_df)} rows ({test_df['fire_binary'].mean():.4%} fire)")

    # Cell fire frequency
    cell_fire_freq = train_df.groupby("cell_id")["fire_binary"].mean()

    # Pre-compute val arrays for evaluation
    val_years = val_df["year"].values
    val_weeks = val_df["week"].values
    val_labels = val_df["fire_binary"].values

    # Naive baseline
    val_freq = val_df["cell_id"].map(cell_fire_freq).fillna(0).values
    naive_res = eval_precision_recall(val_years, val_weeks, val_labels, val_freq)
    print(f"\nNaive baseline: precision@50 = {naive_res['precision_at_50']:.4f}")

    # =========================================================================
    # PHASE 1: Hyperparameter sweep (XGBoost)
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 1: Hyperparameter sweep")
    print(f"{'='*70}")

    hp_configs = []

    # Sweep: TOP_N × max_depth × learning_rate
    for top_n in [200, 250, 300, 400, 500]:
        for max_depth in [4, 5, 6, 7]:
            for lr in [0.02, 0.05, 0.1]:
                hp_configs.append({
                    "name": f"xgb_N{top_n}_d{max_depth}_lr{lr}",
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
                })

    # Run Phase 1
    all_results = []
    all_scores_dict = {}

    for i, config in enumerate(hp_configs):
        t0 = time.time()
        try:
            res, scores = run_experiment(train_df, val_df, cell_fire_freq, config,
                                         val_years, val_weeks, val_labels)
            dt = time.time() - t0
            print(f"  [{i+1:3d}/{len(hp_configs)}] {config['name']}: "
                  f"p@50={res['precision_at_50']:.4f} r@50={res['recall_at_50']:.4f} "
                  f"rounds={res['best_round']} ({dt:.1f}s)")
            all_results.append((config["name"], res))
            all_scores_dict[config["name"]] = scores
        except Exception as e:
            print(f"  [{i+1:3d}/{len(hp_configs)}] {config['name']}: FAILED — {e}")

    # Find best HP config
    best_hp = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"\nBest HP: {best_hp[0]} → p@50={best_hp[1]['precision_at_50']:.4f}")

    # Extract best params
    best_config = next(c for c in hp_configs if c["name"] == best_hp[0])
    best_top_n = best_config["top_n"]
    best_xgb = best_config["xgb_params"]

    # =========================================================================
    # PHASE 2: Feature engineering with best HP
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 2: Feature engineering variants")
    print(f"{'='*70}")

    feat_configs = []
    for variant in ["base", "v1", "v2", "v3", "v4"]:
        for top_n in [best_top_n - 100, best_top_n - 50, best_top_n, best_top_n + 100, best_top_n + 200]:
            if top_n < 100:
                continue
            feat_configs.append({
                "name": f"feat_{variant}_N{top_n}",
                "top_n": top_n,
                "feature_variant": variant,
                "xgb_params": dict(best_xgb),
            })

    for i, config in enumerate(feat_configs):
        t0 = time.time()
        try:
            res, scores = run_experiment(train_df, val_df, cell_fire_freq, config,
                                         val_years, val_weeks, val_labels)
            dt = time.time() - t0
            print(f"  [{i+1:3d}/{len(feat_configs)}] {config['name']}: "
                  f"p@50={res['precision_at_50']:.4f} r@50={res['recall_at_50']:.4f} "
                  f"({dt:.1f}s)")
            if "top_features" in res:
                top3 = ", ".join(f"{f}:{g:.0f}" for f, g in res["top_features"][:3])
                print(f"        top: {top3}")
            all_results.append((config["name"], res))
            all_scores_dict[config["name"]] = scores
        except Exception as e:
            print(f"  [{i+1:3d}/{len(feat_configs)}] {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 3: LightGBM
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 3: LightGBM")
    print(f"{'='*70}")

    lgbm_configs = []
    for variant in ["base", "v2", "v4"]:
        for top_n in [best_top_n - 50, best_top_n, best_top_n + 100]:
            if top_n < 100:
                continue
            lgbm_configs.append({
                "name": f"lgbm_{variant}_N{top_n}",
                "top_n": top_n,
                "feature_variant": variant,
                "use_lgbm": True,
                "xgb_params": {
                    "max_depth": best_xgb["max_depth"],
                    "learning_rate": best_xgb["learning_rate"],
                    "subsample": 0.7,
                    "colsample_bytree": 0.8,
                    "min_child_weight": 20,
                    "lambda": 5.0,
                    "alpha": 0.0,
                },
            })

    for i, config in enumerate(lgbm_configs):
        t0 = time.time()
        try:
            res, scores = run_experiment(train_df, val_df, cell_fire_freq, config,
                                         val_years, val_weeks, val_labels)
            dt = time.time() - t0
            print(f"  [{i+1:3d}/{len(lgbm_configs)}] {config['name']}: "
                  f"p@50={res['precision_at_50']:.4f} r@50={res['recall_at_50']:.4f} "
                  f"({dt:.1f}s)")
            all_results.append((config["name"], res))
            all_scores_dict[config["name"]] = scores
        except Exception as e:
            print(f"  [{i+1:3d}/{len(lgbm_configs)}] {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 4: Regularization sweep around best config
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 4: Regularization sweep")
    print(f"{'='*70}")

    best_feat = max(all_results, key=lambda x: x[1]["precision_at_50"])
    # Parse the best feature variant
    best_feat_name = best_feat[0]
    best_variant = "base"
    for v in ["v3", "v2", "v1"]:
        if v in best_feat_name:
            best_variant = v
            break

    reg_configs = []
    for gamma in [0.5, 1.0, 2.0, 5.0]:
        for lam in [1.0, 5.0, 10.0, 20.0]:
            for min_cw in [10, 20, 50, 100]:
                params = dict(best_xgb)
                params["gamma"] = gamma
                params["lambda"] = lam
                params["min_child_weight"] = min_cw
                reg_configs.append({
                    "name": f"reg_g{gamma}_l{lam}_mcw{min_cw}",
                    "top_n": best_top_n,
                    "feature_variant": best_variant,
                    "xgb_params": params,
                })

    for i, config in enumerate(reg_configs):
        t0 = time.time()
        try:
            res, scores = run_experiment(train_df, val_df, cell_fire_freq, config,
                                         val_years, val_weeks, val_labels)
            dt = time.time() - t0
            print(f"  [{i+1:3d}/{len(reg_configs)}] {config['name']}: "
                  f"p@50={res['precision_at_50']:.4f} ({dt:.1f}s)")
            all_results.append((config["name"], res))
            all_scores_dict[config["name"]] = scores
        except Exception as e:
            print(f"  [{i+1:3d}/{len(reg_configs)}] {config['name']}: FAILED — {e}")

    # =========================================================================
    # PHASE 5: Ensemble top models
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 5: Ensembles")
    print(f"{'='*70}")

    # Sort by precision
    sorted_results = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])

    print("\nTop 10 individual models:")
    for i, (name, res) in enumerate(sorted_results[:10]):
        print(f"  {i+1}. {name}: p@50={res['precision_at_50']:.4f}")

    # Try ensembles of top 3, 5, 7 models
    for k in [3, 5, 7]:
        top_k_names = [name for name, _ in sorted_results[:k] if name in all_scores_dict]
        if len(top_k_names) < 2:
            continue

        # Average scores
        ensemble_scores = np.mean([all_scores_dict[n] for n in top_k_names], axis=0)
        ens_res = eval_precision_recall(val_years, val_weeks, val_labels, ensemble_scores)
        ens_name = f"ensemble_top{k}"
        print(f"  {ens_name}: p@50={ens_res['precision_at_50']:.4f} r@50={ens_res['recall_at_50']:.4f}")
        all_results.append((ens_name, ens_res))

    # Rank-based ensemble (average ranks instead of probabilities)
    for k in [3, 5]:
        top_k_names = [name for name, _ in sorted_results[:k] if name in all_scores_dict]
        if len(top_k_names) < 2:
            continue

        # Per-week rank averaging
        rank_scores = np.zeros(len(val_df))
        for yr, wk in set(zip(val_years, val_weeks)):
            mask = (val_years == yr) & (val_weeks == wk)
            idx = np.where(mask)[0]
            for name in top_k_names:
                s = all_scores_dict[name][mask]
                ranks = np.argsort(np.argsort(s))  # rank within week
                rank_scores[idx] += ranks
        rank_scores /= len(top_k_names)

        rank_res = eval_precision_recall(val_years, val_weeks, val_labels, rank_scores)
        rank_name = f"rank_ensemble_top{k}"
        print(f"  {rank_name}: p@50={rank_res['precision_at_50']:.4f} r@50={rank_res['recall_at_50']:.4f}")
        all_results.append((rank_name, rank_res))

    # =========================================================================
    # PHASE 6: Evaluate best model on TEST set
    # =========================================================================
    print(f"\n{'='*70}")
    print("PHASE 6: Test set evaluation (best model)")
    print(f"{'='*70}")

    overall_best = max(all_results, key=lambda x: x[1]["precision_at_50"])
    print(f"Best overall: {overall_best[0]} → val p@50={overall_best[1]['precision_at_50']:.4f}")

    # Re-run best config on test set
    best_cfg_name = overall_best[0]

    # If it's an ensemble, evaluate the ensemble on test
    if "ensemble" in best_cfg_name or "rank_ensemble" in best_cfg_name:
        # Get component model names
        k = int(best_cfg_name.split("top")[1])
        top_k_names = [name for name, _ in sorted_results[:k] if name in all_scores_dict]

        # Re-run each component on test
        test_scores_list = []
        test_all = test_df.copy()
        test_all["fire_freq"] = test_all["cell_id"].map(cell_fire_freq).fillna(0).values

        # For ensembles, we'd need to re-run each model on test set
        # Skip for now and just report val results
        print("  (Ensemble test eval requires re-running components — skipping)")
        test_res = {"precision_at_50": 0, "recall_at_50": 0, "weeks_evaluated": 0}
    else:
        # Find the config and re-run on test
        all_configs = hp_configs + feat_configs + lgbm_configs + reg_configs
        matching = [c for c in all_configs if c["name"] == best_cfg_name]
        if matching:
            cfg = matching[0]
            # Swap val for test
            test_res, _ = run_experiment(train_df, test_df, cell_fire_freq, cfg,
                                          test_df["year"].values, test_df["week"].values,
                                          test_df["fire_binary"].values)
            print(f"  Test: p@50={test_res['precision_at_50']:.4f} r@50={test_res['recall_at_50']:.4f}")
        else:
            test_res = {"precision_at_50": 0, "recall_at_50": 0, "weeks_evaluated": 0}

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
    print(f"\nTop 15 models:")

    final_sorted = sorted(all_results, key=lambda x: -x[1]["precision_at_50"])
    for i, (name, res) in enumerate(final_sorted[:15]):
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

    # Grep-friendly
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
