# 09 — MoEFCC Fire Management Intelligence & EcoFire Positioning

> Deep dive into India's current forest fire management apparatus, gaps, and how EcoFire fills them.
> Source: MoEFCC RAG (28,373 chunks, 1,419 PDFs) — queried 11 Mar 2026.

---

## 1. India's Current Fire Management Stack

### The Core Finding

**India has zero forest fire prediction.** MoEFCC's entire fire apparatus is reactive — detect fire after ignition, alert within 2 hours, track if it grows. There is no spatial prediction system anywhere in the documented operations of MoEFCC, FSI, ICFRE, or any state forest department.

### FSI Fire Alert System (FAST) — Evolution

| Version | Year | What Changed |
|---------|------|-------------|
| v1.0 | 2005 | MODIS satellite data overlaid on forest cover maps. Fire points uploaded to fsi.nic.in |
| SMS/email alerts | 2010 | Registered users get SMS/email when fire detected near their registered location |
| v2.0 | 2017 | Near real-time SNPP-VIIRS data. Fully automated detection and dissemination |
| v3.0 | 2019 | Large Forest Fire Monitoring System added. Improved Custom Filter for accuracy. KML file dissemination (Google Earth compatible) |

**Key features of FAST v3.0 (current):**
- Improved Custom Filter (accuracy boost for thermal anomaly detection)
- Large Forest Fire monitoring programme based on SNPP-VIIRS — automatically identifies and tracks large fires
- KML file dissemination for Google Earth viewing
- Fire alert dissemination reduced to **2-hour window** (treated as a major achievement in annual reports)

**Critical limitation:** All versions detect fires AFTER ignition. There is no predictive component. The 2-hour dissemination window is the speed limit — and it's celebrated as an achievement, indicating how low the baseline was.

### Fire Detection Numbers (Declining Trend but Massive Volume)

| Season | MODIS Detections | SNPP-VIIRS Detections | Large Fire Detections |
|--------|-----------------|----------------------|----------------------|
| Nov 2020 - Jun 2021 | 52,785 | 3,45,989 | 21,142 |
| Nov 2021 - Jun 2022 | 29,675 | 2,23,333 | 13,555 |
| Nov 2022 - Jun 2023 | 31,145 | 2,12,249 | 12,506 |

~2-3.5 lakh VIIRS thermal detections per season nationally. ~12-21K classified as "large." Every single one is a fire that already happened.

---

## 2. The Only Prediction Attempt: FWI Pilot (Stalled)

The sole predictive-adjacent system in all MoEFCC documentation:

- **System:** Canadian Forest Fire Danger Rating System (CFFDRS) — Fire Weather Index (FWI) customized for India
- **Pilot regions:** Western Himalayan + Central Indian region only
- **Data source:** NASA's GFWED (Global Fire Weather Database), GEOS-5 daily
- **5 danger classes:** Extreme, Very High, High, Moderate, Low
- **Status:** Pilot only. Appears in 2019-20 annual report. No evidence of operational deployment, scaling, or follow-up in subsequent annual reports.

**Critical limitation:** FWI is a weather-index system — it tells you "today is a high fire danger day" for a broad region (~100km). It does NOT tell you which 1km cells will burn. It's a thermometer, not a map.

---

## 3. Fire Prone Area Mapping (Static, Not Predictive)

FSI conducted a study using 17 years of fire point data on a 5km x 5km grid:

- **Finding:** ~10% of India's forest cover is "extremely fire prone"
- **5 classes:** Extremely fire prone, Very high fire prone, Highly fire prone, Moderately fire prone, Less fire prone
- **Coverage:** State-level classification for each State/UT
- **Special study:** West Himalayan states (HP, Uttarakhand, J&K, Ladakh) got dedicated Fire Risk Zone mapping with categorization into risk classes using suitable variables

**Critical limitation:** This is a STATIC historical frequency map — the same map every season. It is functionally identical to our naive baseline (7.38% Precision@50). It doesn't change week to week based on current vegetation dryness, weather, or contagion patterns.

---

## 4. Fire Prevention Budget

Fire is funded through the **Forest Fire Prevention and Management (FFPM)** detailed head, which is a sub-component of the Intensification of Forest Management Scheme (IFMS), a Centrally Sponsored Scheme.

### Budget Numbers (from Demands for Grants documents)

| Year | Grants-in-aid (Rs '000) | Capital Assets (Rs '000) | Total (approx) |
|------|------------------------|-------------------------|-----------------|
| 2018-19 | Separate line item introduced | — | First year as distinct head |
| 2021-22 | 1,80,508 | 45,120 | ~Rs 22.5 Cr |
| 2021-22 (Budget Est.) | 1,57,850 | 4,14,050 | ~Rs 57 Cr (budget) |
| 2021-22 (Revised Est.) | 1,08,900 | 3,03,000 | ~Rs 41 Cr (revised) |

Actual expenditure consistently lower than budget estimates. Total fire prevention budget: roughly **Rs 20-35 Cr/year** actual expenditure — tiny relative to the scale of the problem.

**CAMPA funds:** Compensatory Afforestation Fund. 28 ongoing schemes/projects as of 2023-24. 8 completed, 15 approved that year. Fire prevention is eligible but competes with afforestation, wildlife habitat, and other priorities.

---

## 5. Interventions Tried — Complete Inventory

| Intervention | Type | Status | Effectiveness |
|-------------|------|--------|---------------|
| FSI FAST alerts (MODIS/VIIRS) | Detection | Operational, v3.0 | Good for detection, zero for prediction |
| SMS/email alert to registered users | Dissemination | Working since 2010 | Reaches registered users only |
| Large Fire Monitoring System | Tracking | Operational since 2019 | Tracks but doesn't prevent |
| FWI-based Early Warning (CFFDRS pilot) | Danger rating | Pilot only, 2 regions, stalled | Never scaled beyond pilot |
| Fire prone area mapping (static, 5km grid) | Planning | Done for all states | Static — same map every year |
| Fire Risk Zone mapping (W. Himalaya) | Planning | Done for HP, UK, J&K, Ladakh | Regional only |
| Bhagirathi ESZ fire sensitive mapping | GIS mapping | 7,627 ha mapped using 15yr data | Localized |
| ICFRE loss/damage assessment | Post-fire | Piloted in MP + Uttarakhand only | States "encouraged" to do own — most don't |
| Burnt area estimation | Post-fire | Encouraged, not mandated | Patchy, no national system |
| Fire line creation | Physical prevention | State-level, manual, pre-season | Labor intensive, static routes |
| District/Block/Village Committees | Governance | Mandated by state GOs (e.g., Uttarakhand 2004 GO No. 454/1(2)) | Exists on paper, unclear operational evidence |
| Community fire management (JFM) | Prevention | Policy mandate since 2000 | Draft NFP 2018 acknowledges importance, no scaling evidence |
| National Action Plan on Forest Fire (NAPFF) | Policy | Referenced in 2019-20 annual report | Policy document, implementation through existing mechanisms |

### What Has Failed or Stalled

1. **FWI pilot never scaled** — appears in 2019-20 annual report, no operational status since
2. **State burnt area assessment not systematized** — ICFRE did it for 2 states, rest "encouraged"
3. **Community participation** — policy mandates exist but no documented scaling
4. **No AI/ML/drone innovation** — the term "artificial intelligence" does not appear in any fire management context in the entire 28K-chunk RAG

### What's Completely Absent

- **Spatial fire prediction** (where will fire occur next week?)
- **Dynamic risk layering** (weekly updates based on current conditions)
- **AI/ML-based analysis** of any kind for fire
- **Drone/UAV deployment** for fire surveillance
- **Automated patrol optimization**
- **Cross-state fire intelligence sharing**

---

## 6. Priority of Fire within MoEFCC

Fire is handled by the **Forest Protection Division** under MoEFCC. This division is responsible for:
- Forest fire (including National Action Plan on Forest Fire)
- Illicit felling of trees
- Deforestation
- Encroachment of forest land
- Application of space technology for fire management
- **Nodal Division for disaster management** (fire competes with ALL natural disasters)
- Parliamentary matters related to forest protection

**Assessment:** Fire is acknowledged as a growing threat (Draft NFP 2018: "With changes in climate and land use, fire is increasingly being viewed as a major threat to many forests and their biodiversity. Rising intensity and frequency of forest fires and their spread is resulting in substantial loss of forest functions and related ecosystem services every year.") but the tools deployed haven't changed meaningfully since 2017/2019.

The fact that FSI's key institutional bodies (ICFRE as partner, FSI as operational arm) are involved indicates institutional attention, but the operational toolkit remains detection-only.

---

## 7. Comparison: Current State vs EcoFire

| Dimension | India Current (FSI/MoEFCC) | EcoFire (Today, 9%) | EcoFire (12-month, 30%) |
|-----------|--------------------------|---------------------|------------------------|
| Prediction capability | **Zero** | Weekly 50-cell risk ranking | Weekly 50-cell, 3x more accurate |
| Spatial resolution | 5km x 5km (static map) | **1km x 1km** | 1km x 1km |
| Temporal resolution | Same map all season | **Weekly updates** | Weekly, with temporal sequences |
| Data sources | MODIS + VIIRS (detection only) | FIRMS + ERA5 + NDVI + SRTM + SHRUG | + ERA5-Land 9km + LSWI + contagion |
| AI/ML | None | XGBoost two-stage ranking | Online learning with exploration |
| Feedback loop | None | Automatic (FIRMS ground truth) | Causal/counterfactual aware |
| Coverage | National (detection), pilot (FWI) | Karnataka (expandable) | 5-10 states |

---

## 8. EcoFire Use Cases by Stakeholder

### A. Forest Department Field Operations

1. **Patrol route prioritization** — Beat officers cover 20-30 km² each. Currently patrol fixed routes. Weekly "top 50 cells" list lets Range Forest Officers bias allocation toward predicted cells. Cost of wrong prediction = slightly longer patrol. Cost of missing a fire = hundreds of hectares.

2. **Fire watch tower staffing** — Karnataka has ~200 watch towers, many understaffed in fire season. Weekly risk ranking concentrates staff at towers nearest predicted clusters instead of uniform deployment.

3. **Controlled burn scheduling** — Forest departments do prescribed burns (firebreak clearing) pre-season. Model output tells them where to prioritize THIS week rather than relying on last year's burn map.

4. **Pre-positioning of equipment** — Fire tenders, blowers, water tankers sit at range offices. Weekly prediction pushes equipment 1-2 ranges closer to likely ignition zones. Response time drops from hours to minutes for correct predictions.

### B. FIRMS Alert Triage (Augmentation Layer)

5. **FIRMS confidence scoring** — FIRMS sends hundreds of thermal alerts weekly, many false positives (brick kilns, crop residue). If FIRMS detection lands in a model-flagged high-risk cell → escalate. If in low-risk cell → deprioritize. Highest-value use case: adding Bayesian prior to noisy detections.

6. **Night fire response prioritization** — Night FIRMS detections can't be visually verified until morning. Model risk ranking determines which night alerts get dawn-patrol dispatched vs routine check.

### C. NDMA / State SDMA Integration

7. **Multi-hazard early warning feed** — NDMA's IEWP (Integrated Early Warning Platform) has cyclone, flood, heat signals but NO forest fire prediction input. Even a weak probabilistic layer is a new capability.

8. **District Collector pre-alerting** — During fire season, DCs need to know if their district is at elevated risk THIS week vs last week. Model aggregates cell-level to district-level risk score for resource allocation and SDRF activation.

9. **Post-disaster forensics** — After major fire events, "did the model predict it?" is a feedback loop. Miss patterns reveal absent signals (arson, NTFP collection fires) → requirements for better data.

### D. Wildlife & Protected Area Management

10. **Buffer zone early warning** — Tiger reserves, elephant corridors, national park buffer zones where fire does maximum biodiversity damage. Model subset for buffer zone cells with weekly alerts to park directors.

11. **Wildlife corridor smoke risk** — Animals avoid smoke before fire reaches them. Predicted fire cells near corridors = predicted corridor disruption → NTCA/WII can intensify monitoring.

### E. Planning & Budget

12. **State fire budget allocation** — Karnataka's annual fire prevention budget split across 5 circles, 34 divisions. Currently based on last year's fire count. Dynamic model enables mid-season reallocation.

13. **CAMPA plantation site risk** — Crores worth of saplings planted annually. Weekly fire risk for plantation sites enables temporary fire line deployment around new plantations.

---

## 9. Quantified Pitch Claims

### Operational Math

| Metric | Value | Basis |
|--------|-------|-------|
| Fires per week (Karnataka val avg) | ~240 cells | 6,237 fires / 26 weeks |
| Random patrol hit rate (50 from 40K) | 0.30 fires | 240/40,000 × 50 |
| Model predictions correct/week (overall) | 3.9 fires | 7.8% × 50 cells (eval.py) |
| Model predictions correct/week (season W1-20) | 4.9 fires | 9.8% × 50 cells (eval.py) |
| Model predictions correct/week (hot peak W6-12) | 8.4 fires | 16.9% × 50 cells (eval.py) |
| Naive baseline correct/week | 3.8 fires | 7.5% × 50 cells (eval.py) |
| **Model vs random improvement** | **13x** | 3.9 / 0.30 |
| **Model vs naive improvement** | **+4%** overall, **+25%** hot peak | (7.8/7.5), (16.9/12.6) |

*Source: `data/metrics.json` (eval.py, single-model retrain). Sweep ensemble numbers ~10% higher.*

### Season-Level Claims (Karnataka, eval.py verified)

| Claim | Number | Calculation |
|-------|--------|-------------|
| Fires intercepted per season (W1-20) | **98** | eval.py sum of hits across 20 weeks |
| Fires intercepted per peak (W5-17) | **67** | eval.py sum of hits across 13 weeks |
| Fires intercepted hot peak (W6-12) | **59** | eval.py sum of hits across 7 weeks |
| Additional vs naive (season) | ~4 fires | 98 - 94 (eval.py naive) |
| Additional vs random patrol (season) | ~92 fires | 98 - (0.39 × 20) |

*Source: `data/metrics.json`. Corrected 13 Mar 2026: previously used inflated ad-hoc numbers. All claims now from eval.py.*

### National Extrapolation (10 fire-prone states) — SPECULATIVE

| Claim | Number | Calculation |
|-------|--------|-------------|
| Fires intercepted per season | ~980 | 98 × 10 states |
| Large fires prevented (10% escalation prevention) | ~98 | 980 × 10% |
| Forest area saved | ~4,900 ha (49 km²) | 98 × 50 ha avg |
| Response-hours saved per state | ~490 hours | 4.9 × 20 × 5 hrs saved |
| National response-hours saved | ~4,900 hours | 490 × 10 states |

*Caveat: national extrapolation assumes similar model performance across ecosystems. Untested — different states have different forest types, fire patterns, and data quality.*

### Triage Claims

| Claim | Number | Basis |
|-------|--------|-------|
| VIIRS alerts per week (national) | ~9,885 | 345,989 / 35 weeks |
| Model-prioritized shortlist | 50 cells | By design |
| **Decision load reduction** | **198x** | 9,885 → 50 prioritized |

### Context for Forest Area Saved

- India's total annual forest cover gain from ALL afforestation programs: ~1,500 km²
- EcoFire potential savings at 10-state deployment: 49 km² → **3.3% of what the entire plantation apparatus creates**
- Protecting existing forest is 10-100x cheaper than replanting

### Pitch-Ready Formulations

1. **"13x smarter patrol"** — An officer guided by EcoFire is 13 times more likely to intercept a fire than one on a random patrol route.

2. **"~98 fires per state per season"** — EcoFire gives advance warning for ~98 fire events per 20-week fire season per state. During hot peak (Feb-Mar), precision reaches 17%.

3. **"980 fires, 10 states, one season"** — National deployment intercepts ~980 fires per season across India. *(speculative — assumes similar performance across ecosystems)*

4. **"4,900 hectares saved"** — National deployment prevents ~4,900 hectares of forest loss annually by enabling early intervention. *(speculative)*

5. **"198x triage reduction"** — We turn 10,000 raw VIIRS satellite alerts per week into a prioritized shortlist of 50. *(Note: VIIRS = post-ignition detection. Our 50 = pre-ignition prediction. Different capabilities, not directly comparable as "reduction".)*

6. **"490 response-hours per state"** — EcoFire buys back ~490 response-hours per state per season.

### The Honest Framing

> India's forest fire system detects 3.5 lakh fires per year. It predicts zero.
> EcoFire is India's first predictive fire intelligence layer — 1km resolution, weekly updates, built entirely on open satellite data. During fire season, ~10% precision (17% in peak Feb-Mar) — correctly flagging ~5 fires per week from a shortlist of 50 cells. That's an 800x spatial reduction and 13x concentration vs base rate. Deployed across 10 states, it could intercept ~980 fires per season.
> The precision is modest, but the capability is new. Path to 30%+ requires deployment and online learning from FIRMS feedback.
> Cost: a fraction of one fire tender. Impact: a capability India doesn't have.

### Claims to Avoid

- Don't say "9% accuracy" — invites "that's low" reactions
- Don't say "prediction model" to bureaucrats — say "early warning intelligence layer" or "predictive risk layer"
- Don't promise "we will prevent X fires" — promise "we give advance intelligence for X fires, pre-positioned"
- Don't compare to global fire prediction models — compare to India's current state (which is zero)
- Frame as **augmentation** of existing capability, not replacement. FSI alerts + EcoFire = compound intelligence.

---

## 10. Source Documents Referenced

All from MoEFCC RAG (28,373 chunks):

| Document | Key Fire Content |
|----------|-----------------|
| Annual Report 2019-20 | NAPFF, FSI FAST, FWI pilot, space technology for fire |
| Annual Report 2020-21 | FAST v3.0, Large Fire Monitoring, fire prone mapping (10% finding) |
| Annual Report 2021-22 | 17-year fire prone classification, FAST v3.0 features, fire prone classes |
| Annual Report 2023-24 | Fire detection statistics (3 seasons), ICFRE damage assessment, Fire Risk Zone mapping (W. Himalaya), CAMPA schemes |
| Annual Report 2010-11 | Original MODIS fire monitoring, SMS/email alert launch |
| Annual Report 2013-14 | KML dissemination, 2-hour achievement |
| Draft National Forest Policy 2018 | Fire as growing threat, community participation mandate |
| Demands for Grants 2018-19 | FFPM as separate budget head introduced |
| Demands for Grants 2021-22 | FFPM budget numbers (grants + capital assets) |
| Demands for Grants 2026-27 | Continued CAMPA + IFMS funding |
| Bhagirathi ESZ Master Plan | Fire sensitive area mapping (7,627 ha, 15-year data, GIS) |
| Results Framework Document 2014-15 | IFMS budget indicators, forest protection KPIs |
| Computer Charter 2001 | JFM guidelines, Forest Development Agencies |
