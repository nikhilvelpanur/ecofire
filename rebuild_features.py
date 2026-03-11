#!/usr/bin/env python3
"""
Rebuild training data with updated grid features (SHRUG) and
new fire contagion features.

Patches existing train/val/test parquets without re-running full pipeline.

Usage: python rebuild_features.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("data")
GRID_DIR = Path("grid")


def load_grid():
    """Load grid with new SHRUG features."""
    grid = pd.read_parquet(GRID_DIR / "karnataka_grid.parquet")
    print(f"Grid: {len(grid)} cells, columns: {list(grid.columns)}")

    # New features from SHRUG (beyond the originals)
    new_cols = [c for c in grid.columns if c not in
                ["lat", "lon", "cell_id", "elevation_m", "slope_deg", "forest_fraction"]]
    print(f"New grid features: {new_cols}")
    return grid, new_cols


def build_fire_contagion(df, grid):
    """Build neighborhood fire contagion features (vectorized).

    Strategy: fire events are sparse (0.31%), so expand FROM fire events
    TO their neighbors, then merge. Much faster than per-row lookups.

    For each (cell, week), compute:
    - fire_neighbor_1w: did any adjacent cell have fire in previous week?
    - fire_neighbor_2w: any adjacent fire in past 2 weeks?
    - fire_radius_5km_2w: fire count within 5km in past 2 weeks
    """
    from scipy.spatial import cKDTree

    print("\n--- Building fire contagion features (vectorized) ---")

    # Build adjacency using KD-tree
    cell_locs = grid[["cell_id", "lon", "lat"]].drop_duplicates("cell_id")
    coords = cell_locs[["lon", "lat"]].values
    cell_ids = cell_locs["cell_id"].values

    tree = cKDTree(coords)
    adj_radius_deg = 1.5 / 110.0   # ~1.5km (8-connected)
    radius_5km_deg = 5.0 / 110.0

    # Build neighbor pairs: (cell_id, neighbor_id) — adjacent
    print("  Building adjacency pairs...", end=" ", flush=True)
    adj_pairs = []
    adj_results = tree.query_ball_tree(tree, r=adj_radius_deg)
    for i, neighbors in enumerate(adj_results):
        for j in neighbors:
            if i != j:
                adj_pairs.append((cell_ids[i], cell_ids[j]))
    adj_df = pd.DataFrame(adj_pairs, columns=["cell_id", "neighbor_id"])
    print(f"{len(adj_df)} pairs, avg {len(adj_df)/len(cell_ids):.1f} neighbors/cell")

    # Build 5km neighbor pairs
    print("  Building 5km radius pairs...", end=" ", flush=True)
    pairs_5km = []
    results_5km = tree.query_ball_tree(tree, r=radius_5km_deg)
    for i, neighbors in enumerate(results_5km):
        for j in neighbors:
            if i != j:
                pairs_5km.append((cell_ids[i], cell_ids[j]))
    pairs_5km_df = pd.DataFrame(pairs_5km, columns=["cell_id", "neighbor_id"])
    print(f"{len(pairs_5km_df)} pairs, avg {len(pairs_5km_df)/len(cell_ids):.1f} neighbors/cell")

    del adj_results, results_5km, adj_pairs, pairs_5km

    # Fire events (sparse)
    fires = df[df["fire_binary"] == 1][["cell_id", "year", "week"]].copy()
    fires = fires.drop_duplicates()
    print(f"  Fire events: {len(fires)}")

    # --- fire_neighbor_1w: adjacent cell had fire in (year, week-1) ---
    # For each fire event, create "contagion signals" for all neighbors at week+1
    print("  Computing fire_neighbor_1w...", end=" ", flush=True)

    # Shift fire events forward by 1 week (fire at week W → signal at week W+1)
    fires_shifted_1 = fires.copy()
    fires_shifted_1["week"] = fires_shifted_1["week"] + 1
    # Handle year boundary
    overflow = fires_shifted_1["week"] > 52
    fires_shifted_1.loc[overflow, "year"] = fires_shifted_1.loc[overflow, "year"] + 1
    fires_shifted_1.loc[overflow, "week"] = 1

    # Join with adjacency: for each fire, which cells are affected?
    contagion_1w = fires_shifted_1.merge(
        adj_df, left_on="cell_id", right_on="neighbor_id"
    )[["cell_id_y", "year", "week"]].rename(columns={"cell_id_y": "cell_id"})
    contagion_1w = contagion_1w.drop_duplicates()
    contagion_1w["fire_neighbor_1w"] = 1

    # Merge into main df
    df_idx = df[["cell_id", "year", "week"]].copy()
    df_idx["_idx"] = np.arange(len(df))
    merged_1w = df_idx.merge(contagion_1w, on=["cell_id", "year", "week"], how="left")
    fire_neighbor_1w = merged_1w["fire_neighbor_1w"].fillna(0).values.astype(np.float32)
    # Handle duplicates from merge (multiple neighbors could signal)
    if len(merged_1w) > len(df):
        # Deduplicate: keep first (all have fire_neighbor_1w=1 anyway)
        fire_neighbor_1w = np.zeros(len(df), dtype=np.float32)
        pos_idx = merged_1w.dropna(subset=["fire_neighbor_1w"])["_idx"].unique()
        fire_neighbor_1w[pos_idx] = 1.0

    print(f"{(fire_neighbor_1w > 0).sum()} positive ({(fire_neighbor_1w > 0).mean()*100:.3f}%)")

    # --- fire_neighbor_2w: adjacent fire in past 2 weeks ---
    print("  Computing fire_neighbor_2w...", end=" ", flush=True)

    fires_shifted_2 = fires.copy()
    fires_shifted_2["week"] = fires_shifted_2["week"] + 2
    overflow = fires_shifted_2["week"] > 52
    fires_shifted_2.loc[overflow, "year"] = fires_shifted_2.loc[overflow, "year"] + 1
    fires_shifted_2.loc[overflow, "week"] = fires_shifted_2.loc[overflow, "week"] - 52

    contagion_2w_signals = pd.concat([
        fires_shifted_1.merge(adj_df, left_on="cell_id", right_on="neighbor_id")[
            ["cell_id_y", "year", "week"]].rename(columns={"cell_id_y": "cell_id"}),
        fires_shifted_2.merge(adj_df, left_on="cell_id", right_on="neighbor_id")[
            ["cell_id_y", "year", "week"]].rename(columns={"cell_id_y": "cell_id"}),
    ]).drop_duplicates()
    contagion_2w_signals["fire_neighbor_2w"] = 1

    merged_2w = df_idx.merge(contagion_2w_signals, on=["cell_id", "year", "week"], how="left")
    fire_neighbor_2w = np.zeros(len(df), dtype=np.float32)
    pos_idx_2w = merged_2w.dropna(subset=["fire_neighbor_2w"])["_idx"].unique()
    fire_neighbor_2w[pos_idx_2w] = 1.0
    print(f"{(fire_neighbor_2w > 0).sum()} positive ({(fire_neighbor_2w > 0).mean()*100:.3f}%)")

    # --- fire_radius_5km_2w: count of fires within 5km in past 2 weeks ---
    print("  Computing fire_radius_5km_2w...", end=" ", flush=True)

    # Expand fire events to 5km neighbors, shift by 1 and 2 weeks
    signals_5km = []
    for shifted in [fires_shifted_1, fires_shifted_2]:
        expanded = shifted.merge(
            pairs_5km_df, left_on="cell_id", right_on="neighbor_id"
        )[["cell_id_y", "year", "week"]].rename(columns={"cell_id_y": "cell_id"})
        signals_5km.append(expanded)

    signals_5km_df = pd.concat(signals_5km)
    # Count fires per (cell, year, week)
    fire_counts = signals_5km_df.groupby(["cell_id", "year", "week"]).size().reset_index(name="fire_radius_5km_2w")

    merged_5km = df_idx.merge(fire_counts, on=["cell_id", "year", "week"], how="left")
    fire_radius_5km_2w = np.zeros(len(df), dtype=np.float32)
    # Handle duplicates
    if len(merged_5km) > len(df):
        grouped = merged_5km.groupby("_idx")["fire_radius_5km_2w"].first()
        fire_radius_5km_2w[grouped.index.values] = grouped.fillna(0).values.astype(np.float32)
    else:
        fire_radius_5km_2w = merged_5km["fire_radius_5km_2w"].fillna(0).values.astype(np.float32)

    print(f"mean={fire_radius_5km_2w.mean():.4f}, max={fire_radius_5km_2w.max():.0f}")

    return {
        "fire_neighbor_1w": fire_neighbor_1w,
        "fire_neighbor_2w": fire_neighbor_2w,
        "fire_radius_5km_2w": fire_radius_5km_2w,
    }


def rebuild_parquet(split_name, grid, new_grid_cols, all_fire_contagion=None):
    """Rebuild a single parquet file with updated features."""
    path = DATA_DIR / f"{split_name}.parquet"
    print(f"\n--- Rebuilding {split_name} ---")

    df = pd.read_parquet(path)
    print(f"  Loaded: {len(df)} rows")

    # 1. Update grid-based features (replace old values)
    grid_features = grid[["cell_id"] + new_grid_cols].drop_duplicates("cell_id")

    # Drop old columns if they exist, then merge new
    for col in new_grid_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    df = df.merge(grid_features, on="cell_id", how="left")
    print(f"  Grid features updated: {new_grid_cols}")

    # 2. Add fire contagion features if provided
    if all_fire_contagion is not None:
        for feat_name, feat_values in all_fire_contagion.items():
            df[feat_name] = feat_values
        print(f"  Contagion features added: {list(all_fire_contagion.keys())}")

    # Save
    df.to_parquet(path, index=False)
    print(f"  Saved: {path} ({path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Columns ({len(df.columns)}): {list(df.columns)}")

    return df


def update_feature_stats(train_df):
    """Update feature_stats.json with new features."""
    import json

    stats_path = DATA_DIR / "feature_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    new_features = [
        "dist_to_settlement_km", "dist_to_town_km", "pop_within_5km",
        "n_settlements_5km", "nightlight_mean",
        "fire_neighbor_1w", "fire_neighbor_2w", "fire_radius_5km_2w",
    ]

    for feat in new_features:
        if feat in train_df.columns:
            vals = train_df[feat].dropna()
            stats[feat] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
            print(f"  {feat}: mean={stats[feat]['mean']:.4f}, std={stats[feat]['std']:.4f}")

    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"  Saved: {stats_path}")


def main():
    print("=" * 60)
    print("REBUILD FEATURES — SHRUG + Fire Contagion")
    print("=" * 60)

    grid, new_grid_cols = load_grid()

    # Load all data for contagion computation
    print("\n--- Loading all splits for contagion ---")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    test = pd.read_parquet(DATA_DIR / "test.parquet")
    all_data = pd.concat([train, val, test], ignore_index=True)
    print(f"  Total rows: {len(all_data)}")

    # Compute fire contagion for all data at once
    contagion = build_fire_contagion(all_data, grid)

    # Split contagion features back
    n_train = len(train)
    n_val = len(val)
    n_test = len(test)

    train_contagion = {k: v[:n_train] for k, v in contagion.items()}
    val_contagion = {k: v[n_train:n_train + n_val] for k, v in contagion.items()}
    test_contagion = {k: v[n_train + n_val:] for k, v in contagion.items()}

    del all_data  # free memory

    # Rebuild each split
    train_df = rebuild_parquet("train", grid, new_grid_cols, train_contagion)
    rebuild_parquet("val", grid, new_grid_cols, val_contagion)
    rebuild_parquet("test", grid, new_grid_cols, test_contagion)

    # Update feature stats
    print("\n--- Updating feature stats ---")
    update_feature_stats(train_df)

    print("\n" + "=" * 60)
    print("REBUILD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
