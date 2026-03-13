# 04 — Experiment Log

## Pre-Sweep Experiments (Manual, 10-11 Mar 2026)

### Exp 0: Baselines (prepare.py)

Run via `prepare.py`'s built-in baseline evaluation. Results in `baselines/baselines.json`:

| Baseline | Precision@50 | Recall@50 | Method |
|----------|-------------|-----------|--------|
| NDVI threshold | 0.17% | 0.03% | Flag cells with lowest NDVI |
| Temperature | 0.61% | 0.15% | Flag cells with highest temp |
| VPD | 0.26% | 0.05% | Flag cells with highest VPD |
| Climatology | 3.30% | 1.28% | Flag by weekly fire climatology |
| Composite rule | 0.35% | 0.08% | Combined weather rules |
| XGBoost (flat) | 4.43% | 1.79% | XGBoost on all 40K cells |

**Key finding:** Pure weather-based baselines perform terribly. The flat XGBoost (4.43%) is worse than naive frequency (7.38%). Weather features are HARMING spatial ranking.

### Exp 1: MLP Baseline

**Config:** 3-layer MLP (19→256→128→1), BatchNorm, ReLU, Dropout(0.3), BCE loss, pos_weight=20

**Result:** Precision@50 = 4.9%

**Diagnosis:** MLP with BCE loss is wrong for this problem. Pos_weight=20 insufficient for 0.31% fire rate. Increased to pos_weight=300 → still 4.4%. Neural networks don't have the right inductive bias for tabular data with this sample size.

### Exp 2: XGBoost Flat (All Cells)

**Config:** XGBoost binary:logistic on all 40K cells per week

**Result:** Precision@50 = 5-6% (varied by hyperparameters)

**Diagnosis:** Weather features dominate and promote cells within fire-weather zones regardless of whether they historically burn. Same ERA5 pixel → same weather → can't distinguish cells.

### Exp 3: Two-Stage Architecture (First Attempt)

**Config:** Top 300 by fire_freq → XGBoost re-ranks → Top 50

**Result:** Precision@50 = 8.35% (INFLATED — evaluation bug)

**Bug:** Evaluated only within the 300 candidates, not against all 40K cells. True precision was 6.38% when evaluated correctly.

### Exp 4: Two-Stage (Corrected Evaluation)

**Config:** Same as Exp 3, but scoring all cells (non-candidates get score=0)

**Result:** Precision@50 = 8.00% (+8.4% over naive)

**Breakthrough:** First model to beat naive baseline. Two-stage architecture validated.

### Exp 5: Two-Stage + NDVI

**Config:** Top 300, XGBoost with NDVI features added

**Result:** Precision@50 = 8.38% (+13.5% over naive)

**Finding:** NDVI (`ndvi_mean`) became the #1 feature by gain. First spatially-varying temporal feature at prediction resolution. NDVI diff (4-week change) also useful as drying indicator.

---

## Overnight Sweep (Modal T4 GPU, 11 Mar 2026)

**Infrastructure:** Modal app "ecofire", T4 GPU, 7200s timeout
**Command:** `modal run -d modal_app.py::sweep`
**Duration:** 21.4 minutes (1287 seconds)
**Total experiments:** 145
**All results saved to:** `sweep_results.txt`

### Phase 1: Hyperparameter Sweep (60 experiments)

Grid search over:
- `TOP_N`: [200, 250, 300, 400, 500]
- `max_depth`: [4, 5, 6, 7]
- `learning_rate`: [0.02, 0.05, 0.1]

Fixed params: subsample=0.7, colsample_bytree=0.8, min_child_weight=20, gamma=1.0, lambda=5.0

**Best:** `xgb_N500_d4_lr0.02` → p@50=0.0885

**Key findings:**
- N=500 consistently best (larger candidate pool with shallow trees)
- max_depth=4 best (shallow trees prevent overfitting to small candidate sets)
- lr=0.02 best (slow learning rate with early stopping finds better optima)
- N=200-250 consistently underperforms (too restrictive, misses fire cells)

**Full Phase 1 results:**

| N | d=4, lr=0.02 | d=4, lr=0.05 | d=5, lr=0.02 | d=5, lr=0.05 | d=6, lr=0.02 | d=7, lr=0.02 |
|---|-------------|-------------|-------------|-------------|-------------|-------------|
| 200 | 7.62% | 7.00% | 6.92% | 6.46% | 6.54% | 6.38% |
| 250 | 7.15% | 7.46% | 7.23% | 7.23% | 6.85% | 6.77% |
| 300 | 7.92% | 8.00% | 8.38% | 7.31% | 8.00% | 7.62% |
| 400 | 8.15% | 7.85% | 8.08% | 7.77% | 7.54% | 7.46% |
| **500** | **8.85%** | 8.46% | 8.23% | 7.85% | 7.92% | 8.15% |

### Phase 2: Feature Engineering (16 experiments)

Using best HP from Phase 1 (d=4, lr=0.02), tested 4 feature variants × 4 pool sizes:
- Variants: base, v1, v2, v3
- Pool sizes: N-50, N, N+50, N+100 (around best N=500)

**Results:**

| Variant | N=450 | N=500 | N=550 | N=600 |
|---------|-------|-------|-------|-------|
| base | 8.23% | 8.85% | 8.62% | 8.69% |
| v1 | 7.92% | 8.31% | 8.38% | 8.31% |
| v2 | 8.00% | 8.46% | 8.54% | 8.38% |
| **v3** | 7.92% | 8.46% | 7.92% | **9.00%** |

**Best:** `feat_v3_N600` → p@50=0.0900 (+21.9% vs naive)

**Top features for feat_v3_N600:** fire_risk_idx (3225), cumul_dry (2632), fire_weather (2295)

**Note on v1:** Adding NDVI interactions (ndvi_x_freq, dry_veg) slightly hurts at some pool sizes. The raw NDVI features are already informative; some interactions may add noise.

### Phase 3: LightGBM (9 experiments)

**All 9 failed:** "No OpenCL device found"

T4 GPU is CUDA-based. LightGBM's GPU implementation requires OpenCL. Would need:
- CPU fallback (`device: "cpu"`)
- Custom CUDA build (`lightgbm --install-option=--cuda`)
- Different GPU type (AMD/Intel with OpenCL)

### Phase 4: Regularization Sweep (64 experiments)

Using best model config (v3, N=500), swept:
- `gamma`: [0.5, 1.0, 2.0, 5.0]
- `lambda`: [1.0, 5.0, 10.0, 20.0]
- `min_child_weight`: [10, 20, 50, 100]

**Range of results:** 7.85% to 8.77%

**Best regularization:** `reg_g2.0_l5.0_mcw10` → p@50=0.0877

**Finding:** No regularization setting improved over feat_v3_N600 (9.00%). The model is not overfitting — it's limited by input data quality, not model capacity. Heavy regularization (gamma=5) compresses results, light regularization (gamma=0.5) is slightly noisier.

### Phase 5: Ensembles (5 experiments)

Averaged scores from top individual models:

| Ensemble | Models | Precision@50 |
|----------|--------|-------------|
| ensemble_top3 | feat_v3_N600 + xgb_N500 + feat_base_N500 | 8.85% |
| ensemble_top5 | Top 5 individual | 8.69% |
| ensemble_top7 | Top 7 individual | 8.69% |
| rank_ensemble_top3 | Rank-averaged top 3 | 8.69% |
| rank_ensemble_top5 | Rank-averaged top 5 | 8.69% |

**Finding:** No ensemble beats the best individual model. The top models are highly correlated (same architecture, similar features, same training data). Diversity is needed for ensemble gains.

### Phase 6: Test Set Evaluation

Best model (`feat_v3_N600`) evaluated on held-out test set:

| Metric | Validation | Test |
|--------|-----------|------|
| Precision@50 | 9.00% | 5.31% |
| Recall@50 | 4.38% | 17.99% |

Test period is monsoon (weeks 27-52) with 10× fewer fires (0.067% vs 0.599%). Lower precision is expected. Higher recall suggests the model finds the rare monsoon fires well.

---

## Summary: All Results Ranked

| Rank | Model | Val P@50 | vs Naive |
|------|-------|----------|----------|
| 1 | feat_v3_N600 | 9.00% | +21.9% |
| 2 | xgb_N500_d4_lr0.02 | 8.85% | +19.8% |
| 3 | feat_base_N500 | 8.85% | +19.8% |
| 4 | ensemble_top3 | 8.85% | +19.8% |
| 5 | reg_g2.0_l5.0_mcw10 | 8.77% | +18.7% |
| 6 | feat_base_N600 | 8.69% | +17.7% |
| 7-15 | Various reg/ensemble | 8.69% | +17.7% |
| — | Naive (fire_freq only) | 7.38% | — |
| — | XGBoost flat | 4.43% | -40.0% |
| — | MLP | 4.90% | -33.6% |
| — | Climatology | 3.30% | -55.3% |

---

## Sweep 2: SHRUG + Fire Contagion (Modal T4, 11 Mar 2026)

**App ID:** `ap-odCD7h9xzWrzYmAfFbextM`
**Duration:** 28.6 minutes (1716 seconds)
**Total experiments:** 155
**All results saved to:** `sweep_results_v2.txt`

### What Changed from Sweep 1

**New data features (13 new, 30 total):**
- SHRUG (5): `dist_to_settlement_km` (real, was constant 5.0), `dist_to_town_km`, `pop_within_5km`, `n_settlements_5km`, `nightlight_mean`
- Fire contagion (3): `fire_neighbor_1w`, `fire_neighbor_2w`, `fire_radius_5km_2w`
- Engineered v4 (5): `settle_x_freq`, `pop_x_dry`, `contagion_x_weather`, `contagion_x_dry_veg`, `human_pressure`

**Code fixes:**
- LightGBM changed from `device: "gpu"` to `device: "cpu"` (OpenCL not available on T4)
- New feature variant v4 with settlement × fire_freq, population × dryness, contagion × weather interactions

### Phase 1: HP Sweep (60 experiments)

Same grid as Sweep 1 but with new features automatically included in base feature set.

**Best:** `xgb_N400_d5_lr0.02` → p@50=0.0869

| N | Best P@50 | Best Config |
|---|-----------|-------------|
| 200 | 7.23% | d4_lr0.02, d4_lr0.05 |
| 250 | 7.46% | d4_lr0.1 |
| 300 | 8.38% | d4_lr0.02 |
| 400 | 8.69% | d5_lr0.02 |
| 500 | 8.54% | d7_lr0.02, d6_lr0.05 |

**Key finding:** N=400-600 optimal (same as Sweep 1). SHRUG features in the base set didn't shift the optimal architecture.

### Phase 2: Feature Engineering (25 experiments)

| Variant | N=300 | N=350 | N=400 | N=500 | N=600 |
|---------|-------|-------|-------|-------|-------|
| base | 8.08% | 7.85% | 8.69% | 8.31% | 8.62% |
| v1 | 7.85% | 8.31% | 8.23% | 8.31% | **9.00%** |
| v2 | 8.00% | 8.08% | 8.00% | 8.31% | 8.62% |
| v3 | 8.31% | 7.77% | 8.38% | 8.23% | 8.77% |
| v4 | FAILED | FAILED | FAILED | FAILED | FAILED |

**Best:** `feat_v1_N600` → p@50=0.0900 (same as Sweep 1 best)

**v4 failure:** All 5 v4 experiments crashed with `KeyError: 'fire_weather'`. Root cause: v4 depended on `fire_weather` (computed in v2 block) but the condition `if variant in ("v2", "v3")` excluded v4. Bug fixed post-sweep.

**Top features for feat_v1_N600:** fire_freq (642), precip_cumul_30d (527), days_no_rain (456)

### Phase 3: LightGBM (9 experiments)

Now running on CPU (fixed from Sweep 1). All 6 non-v4 experiments succeeded:

| Config | P@50 | AP |
|--------|------|----|
| lgbm_base_N350 | 8.00% | 0.156 |
| lgbm_base_N400 | 8.15% | 0.166 |
| lgbm_base_N500 | 8.62% | 0.152 |
| lgbm_v2_N350 | 7.85% | 0.171 |
| lgbm_v2_N400 | 7.85% | 0.175 |
| lgbm_v2_N500 | 8.46% | 0.156 |

**Finding:** LightGBM works but underperforms XGBoost (best 8.62% vs 9.00%). Higher average precision doesn't translate to better P@50 — the models differ in how they rank the very top of the list.

### Phase 4: Regularization (64 experiments)

Same grid as Sweep 1 (gamma × lambda × min_child_weight). Range: 7.85% to 8.77%.

**Finding:** min_child_weight=100 consistently best across all gamma/lambda combos. Heavy regularization forces simpler splits that generalize better in the small candidate pools. But still can't break 9%.

### Phase 5: Ensembles (5 experiments)

| Ensemble | P@50 |
|----------|------|
| ensemble_top3 | 8.15% |
| ensemble_top5 | 8.38% |
| **ensemble_top7** | **8.85%** |
| rank_ensemble_top3 | 8.15% |
| rank_ensemble_top5 | 8.31% |

### Phase 6: Test Evaluation

Best: `feat_v1_N600` → val=9.00%, test=5.31% (same as Sweep 1)

### Sweep 2 Verdict

**SHRUG features did NOT improve precision.** The 5 new settlement/population features and 3 contagion features added no lift. Likely reason: within the top-N fire-prone candidates (already filtered by fire_freq), all cells are near settlements and have similar population exposure. The discriminating signal lives in vegetation dryness and weather, not human geography — at least at this spatial resolution.

---

## Sweep 3: Three Architectures (Modal T4, 11 Mar 2026)

**App ID:** `ap-8LjBvRPITPgkpOw8RNFQUd`
**Duration:** 32.6 minutes (1957 seconds)
**Total experiments:** 158
**All results saved to:** `sweep_results_v3.txt`

### What Changed from Sweep 2

**Three architectures tested:**
1. `run_twostage_classify()` — standard classification with expanded N range (200-2000)
2. `run_twostage_ranking()` — XGBoost `rank:pairwise` with per-week group structure
3. `run_dynamic_candidates()` — ML-based Stage 1 (fast shallow XGBoost scores all cells, replaces static fire_freq filter)

**v4 bug fixed:** Changed condition to `if variant in ("v1", "v2", "v3", "v4")` and `if variant in ("v2", "v3", "v4")`

### Phase 1: Classification Sweep (84 experiments)

Extended N range: [200, 400, 600, 800, 1000, 1500, 2000]

| N | Best P@50 | Best Config |
|---|-----------|-------------|
| 200 | 7.46% | d3_lr0.01, d4_lr0.01 |
| 400 | 8.62% | d4_lr0.05, d5_lr0.01, d5_lr0.05 |
| **600** | **8.92%** | **d3_lr0.03, d5_lr0.01** |
| 800 | 8.69% | d6_lr0.03 |
| 1000 | 8.85% | d5_lr0.03 |
| 1500 | 8.54% | d5_lr0.05 |
| 2000 | 8.38% | d5_lr0.03 |

**Key finding:** N=600 remains the sweet spot. Larger pools (N>800) dilute the signal. Precision degrades monotonically above N=600. Shallower trees (d=3) now competitive with d=4-5, suggesting the model is fitting noise in candidate pools.

### Phase 2: Ranking Objective (60 experiments)

XGBoost `rank:pairwise` with per-week groups via `dtrain.set_group(train_groups)`.

| N | Best P@50 | Best Config |
|---|-----------|-------------|
| 400 | 7.46% | d5_lr0.01 |
| 600 | 8.54% | d5_lr0.03 |
| 800 | 8.31% | d4_lr0.03, d5_lr0.03 |
| 1000 | 8.15% | d3_lr0.01, d4_lr0.05, d5_lr0.01 |
| 1500 | 8.69% | d4_lr0.01 |
| 2000 | 8.62% | d4_lr0.01 |

**Best ranking model:** `rank_N1500_d4_lr0.01` → p@50=0.0869

**Finding:** Ranking objective underperforms classification across all pool sizes. Best ranking (8.69%) < best classification (8.92%). The pairwise ranking loss optimizes for ordering all pairs correctly, but P@50 only cares about the very top. Classification with logistic loss naturally produces well-calibrated probabilities that rank the top better.

### Phase 3: Dynamic Candidates (15 experiments)

**All 15 FAILED** with `KeyError: 'year'`.

Root cause: `groupby(["year", "week"]).apply(lambda g: g.nlargest(top_n, "s1_score"), include_groups=False)` — the `include_groups=False` parameter causes groupby keys (`year`, `week`) to be excluded from the lambda's dataframe, but downstream code references `year` for train/val splitting.

**Not yet fixed.**

### Phase 4: Feature Engineering (16 experiments)

Using best architecture (`cls_N600_d3_lr0.03`):

| Variant | N=400 | N=600 | N=800 | N=1000 |
|---------|-------|-------|-------|--------|
| v1 | 8.00% | 8.46% | 8.31% | 8.62% |
| v2 | 8.15% | 8.69% | 8.62% | 8.54% |
| v3 | 8.00% | 8.62% | 8.00% | 8.38% |
| **v4** | 8.15% | **8.77%** | 8.15% | 8.46% |

**v4 now works** (bug fixed). Best v4: `feat_v4_N600` → p@50=0.0877. The settlement × freq and contagion × weather interactions provide marginal gain over base but don't break through 9%.

**Top features for feat_v4_N600:** fire_risk_idx (1087), cumul_dry (970), fire_freq (906)

### Phase 5: Ensembles (4 experiments)

| Ensemble | P@50 |
|----------|------|
| **ensemble_top3** | **9.08%** |
| ensemble_top5 | 9.00% |
| ensemble_top7 | 8.77% |
| ensemble_top10 | 8.85% |

**NEW BEST:** `ensemble_top3` → p@50=0.0908 (+22.9% vs naive)

Component models: `cls_N600_d3_lr0.03` (8.92%), `cls_N600_d5_lr0.01` (8.92%), `cls_N600_d6_lr0.01` (8.85%)

### Phase 6: Test Evaluation

Best: `ensemble_top3` → val=9.08% (test not reported in log — ensemble was computed post-hoc)

### Sweep 3 Verdict

**Marginal gain only.** 9.08% ensemble vs 9.00% individual — not statistically meaningful over 26 weeks. Three architecture variants (classification, ranking, dynamic) all converge to the same ~9% ceiling. The problem is data, not model.

---

## Sweep 4: Phase 3 Data Integration (Modal T4, 11-12 Mar 2026)

**Total experiments:** 162
**Feature set:** 46 features (30 original + 16 from ERA5-Land 9km, SMAP, CEMS FWI)

### What Changed from Sweep 3

**New data sources integrated (Phase 3 downloads):**

| Source | Resolution | Features Added |
|--------|-----------|---------------|
| ERA5-Land (CDS) | 9km (was 30km) | 3x finer weather + soil moisture (swvl1-4) + soil temp + LAI |
| SMAP (GEE) | 9km daily | Surface soil moisture — direct fuel moisture proxy |
| CEMS FWI (EWDS) | 8km daily | FWI, FFMC, DMC, DC, ISI, BUI — expert fire danger indices |

Processing: `rebuild_phase3.py` — interpolates ERA5-Land/FWI to 40K grid cells, merges SMAP monthly.

### Architecture

Same two-stage approach (fire_freq filter -> XGBoost re-rank), now with 46 features. Feature variants v5 (fuel moisture x fire danger) and v6 (deep drought).

### Results

**Best: 9.23%** — effectively zero lift (+0.15 points over Sweep 3)

### Feature Correlation Analysis

Diagnostic analysis revealed new features are redundant with existing weather:

| Feature Pair | Correlation | Implication |
|-------------|-------------|-------------|
| fwi_mean <-> vpd_mean | r=0.91 | FWI is repackaged VPD |
| swvl1 <-> days_no_rain | r=-0.80 | Soil moisture = inverse rain count |
| ffmc_mean <-> precip_sum_mm | r=-0.89 | Fine fuel moisture = inverse precip |

**Verdict:** New data sources are better-calibrated versions of existing weather signals, not genuinely new information. The 9km resolution improvement was absorbed by fire_freq filtering (candidates already spatially clustered).

### Critical Diagnostic Findings

1. **80.7% of val fires occur in cells with ZERO prior fire history** — the two-stage approach filters by fire_freq and literally never sees most fires
2. **inf values in weather features** (~2.9% of cells) — data bug in ERA5-Land interpolation
3. **Monsoon weeks (21-26) have 1-25 fires** — Week 21 has 1 fire, maximum possible P@50 = 2%. These weeks count equally in the average.

---

## Sweep 5: All-Cell Scoring (Modal A10G, 12 Mar 2026)

**App ID:** `ap-GlZCCzNbfoj6odVZGdIDEp`
**Duration:** 35 minutes
**Total experiments:** 68
**GPU:** A10G (upgraded from T4 — original 180 experiments timed out on T4)

### What Changed from Sweep 4

**Fundamental architecture change:**
- Old: Select top-600 by fire_freq -> XGBoost re-ranks within -> top 50
- New: Score ALL 40,000 cells per week -> top 50 win
- fire_freq remains a *feature* but not a *filter*
- Motivation: 80.7% of fires in cells with zero fire history were being filtered out

**New metric:** Fire-season P@50 (weeks 1-20 only, excluding monsoon drag)

**Why 68 not 180:** Original 180 timed out on T4 (preempted). Cut redundant configs:
- Removed neg_ratio=0.5 (too slow), depth=8 (overfitting), lr=0.1 (too aggressive)
- Removed v1/v2/v4 features (already tested in Sweeps 1-4)
- Removed extreme regularization values
- Each experiment ~60s on A10G (training on ~1M downsampled rows vs 30K candidates before)

### Phase 1: All-Cell Classification (24 experiments)

HP sweep: neg_ratio × depth × learning_rate on all 40K cells with `binary:logistic`.

**Finding:** All classification models (allcell_*) failed to crack the top 20. At 40K-cell scale, classification objective collapses — it optimizes for calibrated probabilities across all cells, but the extreme class imbalance (0.31% fire rate) means the model learns "everything is not-fire" and cannot distinguish the top 50.

### Phase 2: All-Cell Ranking (12 experiments)

XGBoost `rank:pairwise` on all 40K cells per week.

**Finding:** Ranking objective is essential at all-cell scale. The pairwise loss directly optimizes for ordering, which is exactly what P@50 needs. All top-20 models use ranking.

**Best individual:** `allrank_nr0.05_d6_lr0.03` → P@50=8.85%, Season=11.00%

### Phase 3: Temporal Lags (4 experiments)

4-week rolling trends for FWI, soil moisture, NDVI, VPD.

| Model | P@50 | Season P@50 |
|-------|------|-------------|
| lags_v5_d7 | 8.69% | 10.90% |
| lags_v6_d7 | 8.31% | 10.40% |

**Finding:** Modest improvement from temporal lags. lags_v5 (including FWI trends) cracks top 5. But temporal features don't break the ceiling — the underlying signal is still "is it dry?" not "will someone ignite?"

### Phase 4: Feature Variants (6 experiments)

v3, v5, v6 interaction features on all-cell ranking architecture.

**Finding:** Feature interactions that worked in the two-stage approach (v3: fire_risk_idx, cumul_dry) don't transfer to all-cell scoring. The ranking objective already captures these relationships implicitly.

### Phase 5: Regularization (18 experiments)

gamma, lambda, min_child_weight sweep on best ranking config.

**Finding:** Regularization has minimal effect. The model is not overfitting — confirmed again at all-cell scale.

### Phase 6: Ensembles (4 experiments)

Top-3/5/7/10 model averaging from all Sweep 5 models.

| Ensemble | P@50 | Season P@50 |
|----------|------|-------------|
| **ensemble_top3** | **9.00%** | **11.30%** |
| ensemble_top5 | 9.00% | 11.20% |
| ensemble_top7 | 8.54% | 10.70% |
| ensemble_top10 | 8.85% | 11.10% |

### Full Top 20

| Rank | Model | P@50 | Season P@50 |
|------|-------|------|-------------|
| 1 | ensemble_top3 | 9.00% | 11.30% |
| 2 | ensemble_top5 | 9.00% | 11.20% |
| 3 | allrank_nr0.05_d6_lr0.03 | 8.85% | 11.00% |
| 4 | ensemble_top10 | 8.85% | 11.10% |
| 5 | lags_v5_d7 | 8.69% | 10.90% |
| 6 | allrank_nr0.05_d5_lr0.01 | 8.54% | 10.60% |
| 7 | ensemble_top7 | 8.54% | 10.70% |
| 8 | allrank_nr0.05_d6_lr0.01 | 8.46% | 10.50% |
| 9 | allrank_nr0.1_d6_lr0.03 | 8.38% | 10.40% |
| 10 | allrank_nr0.05_d5_lr0.03 | 8.31% | 10.40% |
| 11-20 | Various allrank/lags configs | 7.85-8.23% | 9.80-10.30% |

### Sweep 5 Verdict

**All-cell scoring did NOT break the ceiling.** The architecture change — removing the fire_freq filter that was dropping 80.7% of fires — should have been transformative. It wasn't. This confirms the bottleneck is in the features themselves, not the pipeline.

**Key diagnostic conclusion:** Features describe fire CONDITIONS (is it dry? is it hot? is it windy?) not fire IGNITION (where will someone light a match, or where will lightning strike?). Every cell in a dry zone looks equally "ready to burn" — the model cannot predict which specific cell will ignite.

**Classification vs ranking:** At all-cell scale (40K cells), classification objective fails completely. Only ranking (rank:pairwise) produces competitive results. This is the opposite of Sweep 3's finding within candidate pools — there, classification beat ranking. The difference is scale: with 600 candidates, calibrated probabilities work; with 40K cells at 0.31% fire rate, they don't.

---

## Cross-Sweep Analysis: The 9% Ceiling (688 experiments)

### All Sweeps Combined

| Sweep | Experiments | Duration | Best P@50 | Best Season P@50 | Best Model |
|-------|-------------|----------|-----------|-----------------|------------|
| 1 (baseline) | 145 | 21.4 min | 9.00% | — | feat_v3_N600 |
| 2 (SHRUG+contagion) | 155 | 28.6 min | 9.00% | — | feat_v1_N600 |
| 3 (3 architectures) | 158 | 32.6 min | 9.08% | — | ensemble_top3 |
| 4 (Phase 3 data) | 162 | ~35 min | 9.23% | — | two-stage + 46 features |
| 5 (all-cell scoring) | 68 | 35 min | 9.00% | 11.30% | ensemble_top3 |
| **Total** | **688** | **~153 min** | **9.23%** | **11.30%** | — |

### What We've Exhaustively Ruled Out

| Approach | Experiments | Max P@50 | Finding |
|----------|-------------|----------|---------|
| Hyperparameter tuning (HP grid) | ~200 | 8.92% | N=600, d=3-5, lr=0.01-0.03 optimal |
| Feature engineering (v1-v6) | ~80 | 9.00% | Engineered interactions don't help |
| SHRUG human geography | ~25 | 9.00% | Settlement/population features zero-lift within candidates |
| Fire contagion features | ~25 | 9.00% | Too sparse (1.7%) to influence ranking |
| LightGBM | 15 | 8.62% | Underperforms XGBoost on P@50 |
| Regularization sweep | ~150 | 8.77% | Not overfitting — data-limited |
| Ensembles | ~22 | 9.08% | Top models too correlated for diversity |
| Ranking within candidates | 60 | 8.69% | Worse than classification in candidate pools |
| Larger candidate pools (N>1000) | ~36 | 8.85% | Dilutes signal, hurts precision |
| Smaller candidate pools (N<400) | ~36 | 7.46% | Misses too many fire cells |
| ERA5-Land 9km (3x finer weather) | ~80 | 9.23% | Redundant with existing weather (r=0.89-0.92) |
| SMAP soil moisture | ~80 | 9.23% | Redundant with rain features (r=-0.80) |
| CEMS FWI fire danger indices | ~80 | 9.23% | Redundant with VPD (r=0.91) |
| All-cell scoring (no fire_freq filter) | 68 | 9.00% | Classification fails; ranking matches but doesn't exceed |
| All-cell classification | 24 | <8.00% | Collapses at 40K-cell scale with 0.31% fire rate |
| Temporal lags (4-week trends) | 4 | 8.69% | Modest improvement, doesn't break ceiling |

### Root Cause Analysis: 4 Confirmed Bottlenecks

The model can identify ~4.5 out of 50 fire cells per week. After 688 experiments, the ceiling is firmly understood:

1. **Features predict CONDITIONS, not IGNITION.** All features (weather, soil, vegetation, fire danger indices) describe whether a cell is *ready* to burn. They cannot predict *where* ignition will occur — that depends on human behavior (agricultural burning, campfires, arson) or lightning, neither of which is in the feature set. Every cell in a dry zone looks equally "ready to burn."

2. **New data is redundant.** ERA5-Land 9km, SMAP soil moisture, and CEMS FWI are all highly correlated (r=0.80-0.92) with existing weather features. They are better-calibrated versions of the same signal — dryness — not new information.

3. **Monsoon drag.** Weeks 21-26 have 1-25 fires per week. Maximum possible P@50 for week 21 = 2%. These 6 weeks count equally in the 26-week average, dragging overall P@50 down. Fire-season P@50 (weeks 1-20) is 11.3% — 25% higher than overall.

4. **Classification collapses at scale.** At candidate-pool scale (600 cells), classification objective works. At all-cell scale (40K cells), only ranking objective (rank:pairwise) is competitive. But ranking still can't exceed the ceiling because the features lack discriminative power for ignition.

### Path Forward

| Approach | Rationale | Expected Impact |
|----------|-----------|----------------|
| Weekly NDVI + LSWI (GEE) | 1-2 week drying signal invisible in monthly composites | Potentially +3-6% |
| Daily fire contagion | FIRMS has daily resolution, currently aggregated weekly | Unknown |
| Metric redesign | Fire-season P@50 already 11.3%; dynamic K | Reframing, not model improvement |
| Online learning (FIRMS feedback) | Zero-cost feedback loop, continuous model update | Long-term, see `10-ONLINE-LEARNING-ROADMAP.md` |
| Spatial deep learning (GNN) | Graph neural network on cell adjacency for ignition patterns | Speculative |
| Ignition proxy data | FIRMS active fire clustering, road network, ag calendar | Addresses root cause |

---

## Compute Summary

| Sweep | Experiments | Duration | GPU | Cost (est.) |
|-------|-------------|----------|-----|-------------|
| 1 | 145 | 21.4 min | T4 | ~$0.15 |
| 2 | 155 | 28.6 min | T4 | ~$0.20 |
| 3 | 158 | 32.6 min | T4 | ~$0.22 |
| 4 | 162 | ~35 min | T4 | ~$0.24 |
| 5 | 68 | 35 min | A10G | ~$0.40 |
| **Total** | **688** | **~153 min** | | **~$1.21** |

- **Training data:** 10.44M rows (1.14 GB parquet), 46 features (30 original + 16 Phase 3)
- **Validation:** 1.04M rows, 26 weeks (dry season)
- **Average per experiment:** Sweeps 1-4: 8-12s (T4, 30K candidate rows); Sweep 5: ~30s (A10G, ~1M downsampled rows)
- **Platform:** Modal, "ecofire" app, ecofire-data volume
