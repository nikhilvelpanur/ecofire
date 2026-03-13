# 10 — Online Learning Roadmap: From Static Model to Self-Improving Intelligence

> 1-year roadmap for EcoFire's feedback loop, online learning, and RL evolution.
> Created 11 Mar 2026.

---

## The Core Insight: Zero-Cost Automatic Labeling

EcoFire has one of the cleanest feedback loops in applied ML:

- **Week N:** Model ranks 40K cells, flags top 50
- **Week N+0.5:** FIRMS satellite data reveals which cells actually burned (ground truth arrives automatically, for free, within days)
- **Week N+1:** Model retrains with the new labeled week

No human labeling required. No survey. No annotation budget. **The sky labels the data for free.**

This isn't RL in the classic sense — it's **online supervised learning with zero-cost automatic labeling.** Even better than standard RL because you get the ground truth for ALL 40K cells every week, not just the 50 you predicted. You see the full reward landscape.

But it **becomes RL** the moment interventions start, because of the **prevention paradox** (see Phase 3).

---

## Phase 0: Ship & Observe (Now → Month 2)

**Goal:** Deploy current 9% model, establish the feedback loop, prove the concept.

### Week-by-Week

| Week | Action |
|------|--------|
| 1-2 | Deploy model as weekly PDF/dashboard for Karnataka Forest Dept (50-cell risk map) |
| 3-4 | Automated FIRMS ground truth pipeline: every Monday, compare last week's predictions vs actuals |
| 5-8 | Accumulate 8 weeks of live prediction-vs-reality data. Build first accuracy report card. |

### What Gets Built

- **Weekly prediction pipeline:** Model runs every Monday, produces 50-cell risk map
- **Automated scoring pipeline:** FIRMS data pulled weekly, compared against predictions, precision/recall computed automatically
- **Report card template:** Week N predictions vs Week N actuals, with running averages

### What You Learn

- Real-world precision vs validation-set precision
- Does 9% hold on live 2026 fire season?
- Seasonal drift patterns
- Which feature signals degrade fastest (NDVI staleness, weather forecast vs reanalysis gap)

### Key Output

**"Week 1-8 Live Deployment Report"** — the first document proving predictive fire intelligence works in India. This is the artifact for every subsequent meeting.

### What You DON'T Do

- No retraining yet. Just observe, log, build trust.
- No officer action required. Predictions are observational only.
- No exploration. Pure exploitation of current model.

---

## Phase 1: Online Recalibration (Month 2-4)

**Goal:** Close the loop. Model retrains monthly with new data.

### Technical Actions

| Action | Detail |
|--------|--------|
| Monthly retrain | Add each month's 40K × 4 weeks = 160K new labeled rows to training set |
| Rolling window | Train on last 36 months (not all history) — recent patterns weighted more |
| Feature expansion | Ship SHRUG + contagion features (sweep 2 results) |
| Weekly NDVI | Integrate real-time Sentinel-2 NDVI (GEE pipeline already built) |
| LSWI fuel moisture | Add Live Fuel Moisture proxy from Sentinel-2 SWIR bands |
| ERA5-Land upgrade | Replace 30km ERA5 with 9km ERA5-Land for 3x finer weather |

### Data Feedback Per Week

- 40K cells × binary label (fire/no-fire) — free from FIRMS
- For the 50 predicted cells: officer response (if any) — did they visit? What did they find?
- Weather actuals vs ERA5 forecast — calibration signal for weather features
- NDVI actuals vs last-month NDVI — vegetation dryness trajectory

### Retraining Protocol

```
Every 4 weeks:
1. Pull latest FIRMS data for Karnataka
2. Join with feature matrix (NDVI, ERA5, SHRUG, terrain)
3. Append to training set (rolling 36-month window)
4. Retrain XGBoost with same hyperparameters
5. Evaluate on last 4 weeks as holdout
6. If precision@50 improves or holds → deploy new model
7. If precision@50 drops >20% → alert, investigate, keep previous model
```

### Expected Performance Trajectory

- Month 2: 9% (validated on live data)
- Month 3: 12-15% (feature expansion: SHRUG + contagion)
- Month 4: 15-20% (weekly NDVI + first monthly retrain cycle)

---

## Phase 2: Exploration & Active Learning (Month 4-7)

**Goal:** Move from pure exploitation (always flag highest-probability cells) to intelligent exploration that discovers new fire patterns.

### The Exploitation Trap

Pure ranking models always flag the same historically fire-prone cells. The model is confident about them — right or wrong. It never learns about the **surprising cells** — ones that burn despite low historical frequency due to:
- New land use change (encroachment, road building)
- Unusual weather events (early heat wave, delayed monsoon)
- Human activity shifts (NTFP collection routes, grazing patterns)
- Contagion from adjacent areas

These surprising fires are the most dangerous because nobody is watching for them.

### Exploration Strategies

| Strategy | How It Works | Tradeoff |
|----------|-------------|----------|
| **Epsilon-greedy** | 80% of 50 slots → top model predictions. 20% (10 cells) → cells where model uncertainty is highest. | Simple. Fixed exploration rate. |
| **Thompson sampling** | Maintain posterior distribution over fire probability per cell. Sample from posteriors to select 50. Naturally balances exploration/exploitation. | Elegant. Requires Bayesian model or posterior approximation. |
| **Upper Confidence Bound (UCB)** | Flag cells where (predicted probability + uncertainty bonus) is highest. Cells with few observations get boosted. | Well-understood theory. Tuning parameter for exploration bonus. |
| **Boltzmann exploration** | Select cells proportional to exp(predicted_score / temperature). Temperature anneals over time. | Temperature schedule needs tuning. |

### Recommended: Thompson Sampling with XGBoost

- Train ensemble of N XGBoost models (bagging with different random seeds)
- For each cell, fire probability = mean of ensemble predictions
- Uncertainty = variance across ensemble
- Each week, sample one prediction per cell from N(mean, variance)
- Select top 50 from sampled values
- High-mean + high-variance cells get selected more often → exploration

### Active Learning Addition

For the ~10 "exploration" cells each week (cells flagged due to uncertainty, not high confidence):
- Explicitly flag to officers: "We're uncertain about these cells. Can you verify?"
- Officer reports become high-value training data for exactly the cells where the model needs it most
- This is **directed human labeling** — not random ground-truthing, but targeted at model uncertainty

### Channel for Officer Feedback

| Option | Complexity | Quality |
|--------|-----------|---------|
| WhatsApp group (weekly prediction image + reply with notes) | Low | Low (unstructured) |
| Simple web form (cell ID → dropdown: fire/no fire/not visited) | Medium | Medium |
| Mobile app with GPS + photo | High | High (geotagged evidence) |

Start with WhatsApp. Graduate to web form when there's traction.

### Expected Performance Trajectory

- Month 4: 15-20% (from Phase 1 features)
- Month 5: 18-22% (exploration finding new patterns + ERA5-Land 9km)
- Month 6-7: 22-25% (active learning data enriching model on uncertain cells)

---

## Phase 3: Causal / Counterfactual Layer (Month 7-10)

**Goal:** Handle the prevention paradox — the model must learn correctly even when interventions suppress fires.

### The Prevention Paradox

By Month 7, if the system works, officers ARE acting on predictions:
- Going to predicted cells
- Clearing fire lines
- Pre-positioning crews
- Some fires that would have happened... don't

**The paradox:** FIRMS says "no fire in cell X" — but is that because:
- (a) Model was wrong (cell was never going to burn), OR
- (b) Model was right AND intervention prevented the fire?

If you don't solve this, the model degrades:
1. Model correctly predicts cell X will burn
2. Officers prevent fire in cell X
3. FIRMS shows no fire
4. Model retrains: "I was wrong about cell X"
5. Next time, model downgrades cell X
6. Officers don't go to cell X
7. Cell X burns uncontested

**Success makes the model worse.** This is the death spiral of naive online learning in intervention systems.

### Solution Architecture

Four complementary approaches, layered:

#### A. Propensity Scoring (Standard Causal Inference)

For each cell-week:
- Estimate P(intervened | features) using a separate model
- Compare outcomes between similar cells WITH vs WITHOUT intervention
- Use inverse propensity weighting to de-bias the fire probability estimates

**Data required:** Officer patrol logs (which cells were visited, when)

#### B. Held-Out Control (Ethical in Early Phase)

- Each week, randomly withhold 10-20% of predictions from officers
- Those cells are "uncontaminated" ground truth — FIRMS data is unbiased for them
- Use control cells to estimate counterfactual fire rates

**Ethical justification:** In early deployment when model is still weak (9-25%), withholding predictions for some cells doesn't meaningfully change outcomes. Officers weren't using predictions before EcoFire existed — the control cells simply revert to status quo.

**Phase out** once model is strong enough that withholding predictions would meaningfully increase fire risk.

#### C. Officer Reporting (Disambiguation Labels)

Officers report one of:
1. "Arrived. Found active fire. Suppressed." → TRUE POSITIVE (prediction correct, intervention worked)
2. "Arrived. No fire. No evidence of fire risk." → FALSE POSITIVE (prediction wrong)
3. "Arrived. Found fire evidence (dry fuel, recent burn marks). No active fire." → AMBIGUOUS (possibly prevented)
4. "Did not visit." → UNLABELED

Categories 1 and 2 are clean labels. Category 3 is the valuable signal — it suggests intervention effect without confirming it.

#### D. Structural Counterfactual Model

- Model P(fire | features, no_intervention) explicitly
- Train on historical data (pre-deployment) + held-out control cells
- For intervened cells, use structural model's prediction as the counterfactual
- Gap between structural model prediction and observed outcome = estimated intervention effect

**This is the impact measurement.** "In cell X, our model predicted 73% fire probability. Officers intervened. No fire occurred. Our counterfactual model estimates 65% probability without intervention. Estimated intervention effect: prevented fire with ~65% likelihood."

Sum across all intervened cells → **"EcoFire-guided interventions prevented an estimated N fires this season."**

### The Intellectual Property

**The counterfactual-aware online learning system is the moat.**

- Anyone can train XGBoost on FIRMS data
- The exploration framework is well-known (bandits literature)
- But the counterfactual layer that correctly updates under intervention — this is the hard ML problem
- Nobody doing fire prediction in the US, Australia, or Europe has solved this cleanly (most retrain on uncontaminated satellite data and ignore intervention effects)
- If solved: publishable paper + potential patent extension

### Expected Performance Trajectory

- Month 7: 22-25% (Phase 2 gains)
- Month 8-9: 25-28% (temporal sequence models, ranking objective)
- Month 10: 28-30% (counterfactual-corrected training prevents degradation from interventions)

---

## Phase 4: Multi-State Transfer & Compounding (Month 10-12)

**Goal:** Prove cross-state transfer. Each new state deployment enriches the national model.

### Transfer Learning Strategy

Karnataka-trained model → new states (Uttarakhand, Madhya Pradesh, Odisha, Chhattisgarh).

| Component | Transfers? | Needs Local Fine-tuning? |
|-----------|----------|-------------------------|
| Feature engineering pipeline | Yes (all data sources are national) | No |
| XGBoost model weights | Partially (forest dynamics differ) | Yes — fine-tune on 2-3 seasons of local FIRMS data |
| Two-stage architecture | Yes (concept transfers) | N threshold needs recalibration per state |
| Exploration framework | Yes | Thompson sampling posteriors re-initialize |
| Counterfactual model | Partially | Local intervention patterns differ |

### The Compounding Effect

Each state deployed adds:
- ~40K cells × 52 weeks = **2M+ new training rows per year**
- New forest types, terrain patterns, climate zones
- Cross-state patterns invisible to single-state models

10 states = **20M rows/year.** No one has assembled a dataset this large for Indian fire prediction — because no one has built the pipeline.

### Federated Architecture

```
National Model (shared backbone)
├── Karnataka fine-tuned head
├── Uttarakhand fine-tuned head
├── Madhya Pradesh fine-tuned head
├── Odisha fine-tuned head
└── ...

Each state's data improves the shared backbone.
Shared backbone improves each state's predictions.
Positive feedback loop.
```

### Cross-State Fire Intelligence

New capabilities only possible with multi-state deployment:
- **Border cell contagion:** Fires in border cells of one state predict fires in adjacent state
- **National fire weather patterns:** Heat waves, delayed monsoons affect multiple states simultaneously
- **Seasonal migration patterns:** Fire follows predictable geographic patterns (south → central → north through fire season)

### Expected Performance Trajectory

- Month 10: 28-30% (Karnataka)
- Month 11: 15-20% (new states, first deployment with transfer)
- Month 12: 30%+ (Karnataka, now with 10 months of online learning) | 20-25% (new states, rapidly catching up)

---

## 12-Month Summary Table

| Month | Phase | Precision@50 | States | Learning Mode | Key Milestone |
|-------|-------|-------------|--------|--------------|---------------|
| 0-2 | Ship & Observe | 9% (validated live) | Karnataka (observe) | None — pure logging | Live deployment report |
| 2-4 | Online Recalibration | 15-20% | Karnataka | Monthly retrain | Feature expansion shipped |
| 4-7 | Exploration & Active Learning | 22-25% | Karnataka + 1 pilot | Bandit exploration + officer feedback | Discovering new fire patterns |
| 7-10 | Causal/Counterfactual | 28-30% | 3 states | Counterfactual-aware updates | Prevention paradox solved |
| 10-12 | Multi-State Transfer | 30%+ (KA) / 20-25% (new) | 5-10 states | Federated, compounding | Network effect operational |

---

## Data Accumulation Over 12 Months

| Month | Cumulative New Rows (Karnataka) | Cumulative States | Total New Training Data |
|-------|-------------------------------|-------------------|----------------------|
| 1 | 160K (4 weeks × 40K) | 1 | 160K |
| 3 | 480K | 1 | 480K |
| 6 | 960K | 2 | 1.9M |
| 9 | 1.4M | 3 | 4.3M |
| 12 | 1.9M | 5-10 | 10-19M |

Compare: Current training set = 10.4M rows (5 years × 40K cells × 52 weeks). In 12 months of multi-state deployment, the model accumulates **more fresh data than the entire historical training set.**

---

## Defensibility Analysis

| Moat Layer | When It Activates | Who Can Replicate? |
|-----------|-------------------|-------------------|
| First mover (only prediction system in India) | Month 0 | Anyone with satellite data + ML skills (months to catch up) |
| Validated live accuracy report | Month 2 | Requires actual deployment + government trust (hard to get) |
| Feature engineering + data pipeline | Month 4 | Replicable but time-consuming (SHRUG integration, GEE pipelines) |
| Online learning with exploration | Month 6 | Requires sustained deployment + feedback infrastructure |
| Counterfactual-aware learning | Month 9 | Novel ML — research-grade problem, potential paper/patent |
| Multi-state federated model | Month 12 | Requires multi-state government contracts — **nearly impossible to replicate without being deployed first** |

**The data moat IS the deployment moat.** Whoever deploys first accumulates learning that no competitor can replicate without deploying first. The strategic window is Year 1.

---

## Pitch Version (for Government / Investors)

> "EcoFire isn't a model. It's a learning system.
>
> Every week it predicts, every week the satellite tells it the truth. Every month it retrains. Every state we deploy in makes every other state smarter.
>
> In Month 1, it intercepts 4 fires a week. By Month 12, it intercepts 15. Not because we made it better in a lab — because it learned from deployment. The forest department's operations are the training data.
>
> This is why Year 1 is the strategic window. Whoever deploys first accumulates a year of learning that no competitor can replicate without deploying first. The data moat is the deployment moat."

---

## Technical References

- **Contextual bandits:** Agarwal et al. (2014), "Taming the Monster: A Fast and Simple Algorithm for Contextual Bandits"
- **Thompson sampling:** Russo et al. (2018), "A Tutorial on Thompson Sampling"
- **Counterfactual evaluation:** Dudik et al. (2014), "Doubly Robust Policy Evaluation and Optimization"
- **Prevention paradox in ML:** Perdomo et al. (2020), "Performative Prediction"
- **Federated learning:** McMahan et al. (2017), "Communication-Efficient Learning of Deep Networks"
- **Fire prediction SOTA:** See `07-LANDSCAPE-STUDY.md` for global models and their limitations
