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

## Compute Summary

- **All 145 sweep experiments:** 21.4 minutes on T4 GPU (Modal)
- **Average per experiment:** 8.9 seconds
- **Training data loaded:** 10.44M rows (444MB parquet)
- **XGBoost typical rounds:** 4-746 (early stopping at 100 rounds patience)
- **Cost:** ~$0.15 (Modal T4 pricing × 21.4 min)
