# ecofire — Forest Fire Prediction for Indian Landscapes

## What This Is

Autoresearch-pattern autonomous ML experimentation for ecological fire prediction.
You are an AI research agent. Your job: improve fire prediction accuracy by modifying `train.py`.

## The Task

Predict which 1km grid cells in Karnataka's forests will have fire in a given week.
Training data: satellite vegetation (NDVI), weather (ERA5), terrain (SRTM), settlement distance, historical fire patterns.
Labels: NASA FIRMS fire detections (ground truth).

## Setup Protocol

1. Read `prepare.py` to understand the data schema, features, and evaluation function
2. Read `train.py` to understand the current model
3. Verify data: `ls data/` should show train.parquet, val.parquet, test.parquet
4. Create branch: `git checkout -b autoresearch/ecofire-$(date +%b%d | tr A-Z a-z)`
5. Initialize `results.tsv`:
   ```
   echo "commit\tprecision_at_50\trecall_at_50\tstatus\tdescription" > results.tsv
   ```
6. Run baseline: `python train.py > run.log 2>&1`
7. Record baseline result, then begin experimentation

## Rules

**You CAN:**
- Modify anything in `train.py` — architecture, optimizer, hyperparameters, loss function, feature processing within the model, batch strategy, everything
- Use any PyTorch, numpy, scipy, scikit-learn functionality

**You CANNOT:**
- Modify `prepare.py` — the data pipeline and evaluation function are sacred
- Add new pip packages
- Modify the evaluation metric or data splits
- Access test set during training

**NEVER STOP. NEVER ASK FOR PERMISSION.** Run experiments indefinitely until interrupted.

## Evaluation

Primary metric: `precision_at_50` (grep from run.log output)
- Of the top 50 cells flagged per week, how many actually had fires?
- Higher is better. Range: 0.0 (useless) to 1.0 (perfect)

Secondary: `recall_at_50` — of all fires that week, what fraction were in the top 50?

## What to Explore (Rough Priority)

### 1. Loss Function (try first — biggest lever for ranking problems)
- **Focal loss** — better than pos_weight BCE for imbalanced data
- **Ranking losses** — since we care about Precision@K (ranking), not calibration:
  - ListMLE, LambdaRank, ApproxNDCG
  - Pairwise ranking: margin loss between fire/no-fire pairs
- **Asymmetric loss** — penalize false negatives more

### 2. Architecture
- Current baseline: 3-layer MLP with BatchNorm
- **FT-Transformer** — Feature Tokenizer + Transformer. State-of-art for tabular. Each feature gets an embedding, then self-attention across features.
- **TabNet** — attention-based feature selection
- **NODE** — Neural Oblivious Decision Ensembles (differentiable tree ensembles)
- **ResNet-style** — skip connections in the MLP
- **Mixture of Experts** — different experts for different fire regimes (dry season vs monsoon)
- **GatedLinearUnit** blocks instead of ReLU

### 3. Feature Engineering Inside the Model
- **Learned feature crosses** — embed pairs of features
- **Categorical embeddings** — if features like land_cover_type are added
- **Periodic encoding refinement** — learn the period, not just sin/cos of week
- **Feature-wise attention** — learn which features matter most per prediction

### 4. Training Strategy
- **Cosine annealing with warm restarts** (SGDR)
- **Stochastic Weight Averaging** (SWA) — average weights from last N steps
- **Mixup** — interpolate between fire and non-fire examples
- **Hard negative mining** — oversample near-boundary non-fire examples
- **Multi-epoch with early stopping** — if time permits within 5-min budget
- **Gradient accumulation** for larger effective batch sizes

### 5. Ensemble (within single train.py)
- **Snapshot ensemble** — save model at cosine annealing minima, average predictions
- **Multi-seed** — train 3 models with different seeds, average
- **Deep ensemble** — different architectures, average predictions

### 6. Advanced
- **Spatial encoding** — learn embeddings for lat/lon positions (like positional encoding in transformers)
- **Temperature-NDVI interaction** — explicit cross-term between drought indicators
- **Temporal context** — restructure dataloader to feed sequences of weeks per cell (requires changes only in how train.py processes batches from the same dataloader)

## Output Format

After training, `train.py` must print (for grep extraction):

```
---
precision_at_50:  0.340000
recall_at_50:     0.220000
weeks_evaluated:  26
training_seconds: 300.1
total_seconds:    325.9
peak_memory_mb:   2048.0
num_params:       12345
num_steps:        500
```

## Results Logging

Append to `results.tsv` (tab-separated):

```
commit    precision_at_50    recall_at_50    status    description
a1b2c3d   0.340000           0.220000        keep      baseline MLP 3-layer
```

Status: `keep` (improved), `discard` (no improvement), `crash` (failed to run)

## Experiment Loop

```
FOREVER:
    1. Think of a hypothesis
    2. Edit train.py to implement it
    3. git add train.py && git commit -m "exp: <description>"
    4. python train.py > run.log 2>&1
    5. Extract: grep "^precision_at_50:" run.log
    6. If crashed: tail -50 run.log, diagnose, fix trivial bugs and retry
       If fundamentally broken: discard and try different idea
    7. Log to results.tsv
    8. If precision_at_50 > previous best:
         Status = keep, advance the branch
       Else:
         Status = discard, git reset --hard HEAD~1
    9. GOTO 1
```

## Simplicity Criterion

- A 0.001 improvement with 50 lines of hacky code: probably not worth keeping
- A 0.001 improvement with 5 lines of clean code: keep
- Same precision with fewer parameters / simpler code: definitely keep
- Deleting unused complexity for same result: always keep

## Context

This model predicts forest fires in Karnataka, India. The data is real satellite/weather/terrain data. The output will be deployed to actual forest officers. Accuracy matters. The model must be small enough to run on edge hardware (Raspberry Pi) eventually. Prefer architectures under 1M parameters.
