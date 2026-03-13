# 11 — Adjacent Opportunities: What Follows Fire

> After EcoFire proves the stack, what else can this predict?
> The platform argument: EcoFire is not a fire model — it's a spatial prediction engine where fire is the first label.
> Created 11 Mar 2026.

---

## The Reusable Stack

EcoFire's tech isn't "fire ML." It's a general-purpose **spatial-temporal prediction platform** built on open satellite data. Here's what transfers to every adjacent problem:

| Component | What It Is | Reusable? |
|-----------|-----------|-----------|
| 1km grid system | India-wide cell tessellation with terrain, land use, settlements | 100% — same grid, different labels |
| ERA5-Land weather pipeline | 9km temp, humidity, precip, wind, soil moisture, LAI | 100% — weather drives everything |
| SMAP soil moisture | 9km daily surface moisture | 100% — critical for drought, floods, landslides |
| Sentinel-2 NDVI/LSWI | 10m vegetation health, fuel moisture | 100% — vegetation stress is universal signal |
| SRTM terrain | 30m elevation, slope, aspect | 100% — terrain is terrain |
| ESA WorldCover | 10m land use classification | 100% — same base layer |
| SHRUG settlements | Village-level population, distance to settlements, nightlights | 100% — human proximity matters everywhere |
| CEMS FWI | Fire danger indices | Fire-specific — but components (drought code, duff moisture) transfer to drought |
| Two-stage ranking | Filter by prior, re-rank with ML | Architecture transfers — swap prior + labels |
| Online learning pipeline | Weekly retrain with satellite ground truth | Transfers to any satellite-labeled problem |
| Thompson sampling exploration | Bandit-style cell selection | Transfers directly |
| Counterfactual learning | Causal correction under intervention | Transfers to any prediction-intervention loop |
| Modal deployment | GPU sweep infra | 100% reusable |

**To build a new prediction product:** swap the LABELS (ground truth source) and add 1-2 domain-specific features. The other 90% of the pipeline stays identical.

---

## Tier 1: Same Ministry, Same Data, New Labels

These opportunities use the exact same MoEFCC/forest department relationships and nearly identical satellite data. They're the natural next products after fire.

### 1. Deforestation Prediction (Where Will Forest Loss Happen Next?)

**The problem:** FSI maps forest cover biennially (State of Forest Report). They detect loss AFTER it happens. No one predicts WHERE the next clearing will occur.

**Why it fits:**
- Same 1km grid, same satellite data
- Labels: Compare successive Sentinel-2 images → forest-to-non-forest transition cells
- Features: NDVI decline rate, proximity to roads/settlements (SHRUG), terrain accessibility (slope), historical encroachment patterns, nightlight intensity change (urbanization proxy)
- Same customer: Forest Protection Division, same officers, same patrol routes

**Ground truth:** Sentinel-2 monthly composites — automatically detect tree cover loss. No manual labeling needed. Same zero-cost feedback loop as fire.

**Why MoEFCC cares:** Forest Protection Division handles encroachment AND fire. Same division, same budget, same officers. "We already predict fire for you — here's the deforestation layer on top."

**Market signal from RAG:** Draft National Forest Policy 2018 explicitly identifies deforestation and encroachment as top threats. FSI's forest cover mapping is the ministry's most visible output — giving it predictive capability is a natural upgrade.

**Technical delta from EcoFire:** Minimal. Replace FIRMS labels with Sentinel-2 change detection. Add road network proximity feature. Everything else stays.

---

### 2. Human-Wildlife Conflict Prediction (Where Will the Next Elephant Raid Happen?)

**The problem:** India has 30,000+ wild elephants across 110,000 km² of habitat. 500+ people die annually from elephant conflict. 100+ elephants die from electrocution/poisoning. Compensation claims take months. Conflict is seasonal and spatial — but the current system is purely reactive.

**Why it fits:**
- Same grid system (elephant range states overlap heavily with fire-prone states: Karnataka, Kerala, TN, Assam, WB, Odisha, Jharkhand, Chhattisgarh)
- Labels: State compensation claim records (geo-referenced crop damage + human casualty), WildSeve-type platforms
- Features: NDVI (crop ripeness attracts elephants), proximity to forest edge (SHRUG + WorldCover), elevation/terrain corridors, seasonal patterns (harvest = conflict peak), historical conflict hotspots
- Same officers: Range Forest Officers handle both fire AND conflict

**Ground truth:** Harder than fire — needs structured conflict reporting (not satellite-visible). But MoEFCC 2019-20 annual report mentions "Decision Support System (DSS) Software for Human Elephant Conflict" being developed — this is the prediction layer it lacks.

**From RAG:** M-STrIPES exists for tiger patrol monitoring (launched 2010). 88 elephant corridors prioritized. NTCA wants "intelligence networking." All signals pointing to: they want spatial prediction for wildlife, they just don't have it.

**Domain advantage:** Deep understanding of HWC field operations — how conflict reporting, compensation claims, and ground-level wildlife management actually work in India.

**Technical delta:** Replace FIRMS with conflict report database. Add crop calendar features (from GEE or agriculture department). Rest of pipeline identical.

---

### 3. Invasive Species Spread Prediction (Where Will Lantana/Prosopis Expand Next?)

**The problem:** Lantana camara has invaded 40% of India's tiger habitat. Prosopis juliflora dominates arid grasslands. These invasive species degrade habitat, displace native vegetation, and alter fire regimes. MoEFCC acknowledges the threat; ICFRE has compiled APFIS (Asia Pacific Forest Invasive Species) data. But nobody predicts where invasion fronts will advance.

**Why it fits:**
- Same grid, same satellite data
- Labels: Sentinel-2 spectral signatures for Lantana/Prosopis (distinct from native vegetation — detectable with NDVI + SWIR bands). Research papers exist for India-specific spectral indices.
- Features: Disturbance history (fire!), canopy gaps (from EcoFire's forest fraction), proximity to existing invasion fronts (contagion — same as fire contagion!), soil moisture (SMAP), terrain
- **Fire and invasive species are linked:** Fire creates canopy gaps → Lantana colonizes → Lantana increases fire risk → positive feedback loop. Predicting both together is more powerful than either alone.

**Ground truth:** Sentinel-2 spectral classification. Semi-automated — needs initial training data from field surveys but can then propagate.

**Technical delta:** Add spectral classification layer to Sentinel-2 pipeline. Invasion spread model is structurally identical to fire contagion model.

---

### 4. Post-Fire Recovery Monitoring (Is the Forest Coming Back?)

**The problem:** After fires burn, FSI and ICFRE are "encouraged" to assess burnt areas. Few states do. Nobody tracks whether burned areas RECOVER or degrade permanently.

**Why it fits:**
- Directly extends EcoFire's existing data
- Labels: NDVI recovery trajectory post-fire (from existing Sentinel-2 pipeline)
- Features: Fire severity (from FIRMS confidence + estimated area), terrain, soil moisture, proximity to seed sources (intact forest patches), rainfall
- Same cells we already predict and monitor

**Ground truth:** NDVI time series comparison — pre-fire vs. 3/6/12 months post-fire. Automatic.

**Why it matters:** This is the IMPACT MEASUREMENT for fire response. "We predicted fire here. Officers intervened. Did the forest recover faster than where they didn't intervene?" Closes the full loop from prediction → intervention → outcome.

**Technical delta:** Near zero. Just a different analytical mode on existing data.

---

## Tier 2: Adjacent Ministries, Same Data Stack

These use the same satellite data but serve different government customers. The grid, weather, terrain, and vegetation layers transfer directly.

### 5. Landslide Prediction (Himalayan States + Western Ghats)

**The problem:** Uttarakhand, HP, J&K, NE states, Kerala — annual landslide disasters killing hundreds. NDMA has guidelines but no spatial prediction. From RAG: "frequency & intensity of disasters in Uttarakhand has consistently been increasing. Deforestation has rendered the soil loose."

**Why it fits:**
- Same data stack: SRTM (slope is THE primary signal), SMAP soil moisture (saturation triggers slides), ERA5-Land rainfall, NDVI (root systems stabilize slopes), SHRUG (settlement exposure)
- Labels: Geological Survey of India landslide inventory (geo-referenced, historical) + ISRO's NRSC database
- Grid: Same 1km system, restricted to hilly terrain (slope > X°)

**Ground truth:** Post-event satellite imagery (visible scars) + GSI/NRSC databases. Slower than FIRMS but available.

**Customer:** NDMA (National Disaster Management Authority), state SDMAs, BRO (Border Roads Organization), NHIDCL (National Highways and Infrastructure Development Corporation)

**Technical delta:** Soil saturation model (SMAP + ERA5 rainfall accumulation). Geological substrate layer (lithology from GSI). Rest transfers.

---

### 6. Drought/Crop Stress Prediction (District-Level Agricultural Early Warning)

**The problem:** India loses Rs 50,000+ Cr annually to drought. Crop insurance (PMFBY) payouts are reactive — triggered after harvest failure. No spatial prediction of which districts/blocks will face crop stress in the coming weeks.

**Why it fits:**
- NDVI decline = crop stress (same signal, different vegetation)
- SMAP soil moisture = water availability
- ERA5-Land: rainfall deficit, temperature stress, evapotranspiration
- SHRUG: irrigation infrastructure, population density
- Grid: Same 1km, or aggregate to block/district for agricultural reporting

**Labels:** PMFBY crop cutting experiments (yield estimates), state agriculture department reports, NDVI anomaly thresholds.

**Ground truth:** Crop yields (post-harvest, seasonal). Slower feedback loop (annual not weekly), but NDVI anomaly detection is near-real-time.

**Customer:** Ministry of Agriculture (PMFBY), State Agriculture Departments, NABARD, insurance companies

**From RAG:** MoEFCC's COP27 submission: "India has low adaptive capacity to withstand adverse impacts of climate change" + "projected change in rice yield is in range of –35 to +35%." The prediction gap is enormous.

**Technical delta:** Crop calendar integration (sowing/harvest dates by district). Irrigation infrastructure layer. Rest of satellite stack identical.

---

### 7. Flood Inundation Prediction (Where Will Water Accumulate?)

**The problem:** IMD predicts rainfall. CWC monitors river levels. But nobody predicts which CELLS will flood given a rainfall forecast. The topographic + soil saturation model exists in our stack.

**Why it fits:**
- SRTM: Flow accumulation, drainage basins, low-lying areas
- SMAP: Antecedent soil moisture (saturated soil = all rain becomes runoff)
- ERA5-Land: Rainfall forecast + soil moisture state
- SHRUG: Settlement exposure in flood zones
- Grid: Same 1km cells

**Labels:** Sentinel-1 SAR (sees through clouds, detects water surface). Automatic flood extent mapping every 6-12 days.

**Ground truth:** Sentinel-1 SAR + CWC gauge readings. Automatic detection of inundated cells.

**Customer:** NDMA, CWC (Central Water Commission), state disaster management authorities, district collectors

**Technical delta:** Sentinel-1 SAR processing pipeline (new). Hydrological flow accumulation model (from SRTM). Rest transfers.

---

## Tier 3: Cross-Domain Platform Extensions

Bigger leaps, but the core prediction infrastructure still applies.

### 8. Carbon Stock Change Prediction

**The problem:** India committed to 2.5-3 billion tonnes additional carbon sink by 2030 (Paris Agreement). FSI's Centre for Forest Carbon Assessment (CFCA, est. 2019) assesses carbon stocks. But assessment is retrospective — nobody predicts WHERE carbon stocks are declining or growing.

**Why it fits:**
- NDVI trajectory = biomass proxy (direct from existing pipeline)
- Forest fraction change = canopy density change
- Fire prediction feeds directly — fire = carbon release
- Deforestation prediction feeds directly — clearing = carbon loss

**Why it matters commercially:** Carbon credit markets. If you can predict which forest patches are at risk of carbon loss, you can prioritize protection (REDD+) and sell verified avoidance credits.

**From RAG:** India's forests = 24,000 Mt CO2 sink, valued at US$120 billion at $5/tonne. Incremental carbon under India's scenario = US$1.2 billion/year. There's real money here.

---

### 9. Urban Heat Island Prediction

**The problem:** Indian cities are heating faster than rural areas. Heat waves kill thousands. Nobody predicts which NEIGHBORHOODS will be hottest next week.

**Why it fits:**
- ERA5-Land temperature + same weather stack
- Sentinel-2 NDVI (urban greenery = cooling)
- WorldCover (impervious surface fraction)
- SHRUG (population density, building density proxy from nightlights)
- Same 1km grid, restricted to urban areas

**Customer:** Smart Cities Mission, NDMA (heat action plans), municipal corporations

---

### 10. Air Quality Prediction (PM2.5 from Fires + Stubble)

**The problem:** Fire IS a primary source of PM2.5 in rural and peri-urban India. EcoFire already predicts where fires will occur. Coupling with wind transport models = predict WHERE smoke will go.

**Why it fits:**
- EcoFire provides fire locations (source)
- ERA5-Land provides wind speed/direction (transport)
- SHRUG provides population exposure (impact)
- Sentinel-5P provides observed AOD/PM2.5 (validation)

**Customer:** CPCB, SAFAR, state pollution control boards, NDMA

---

## Sequencing: The 3-Year Product Roadmap

| Year | Product | Customer | Label Source | New Data Needed | Revenue Model |
|------|---------|----------|-------------|-----------------|---------------|
| **Y1** | **EcoFire** (forest fire) | MoEFCC / State Forest Depts | FIRMS (free, automatic) | None — all acquired | Per-state subscription |
| **Y1.5** | **Post-fire recovery** | Same as above | Sentinel-2 NDVI (free) | None | Bundled with EcoFire |
| **Y2 Q1** | **Deforestation prediction** | Forest Protection Division | Sentinel-2 change detection (free) | Road network layer | Per-state subscription |
| **Y2 Q2** | **HWC prediction** | NTCA, Project Elephant, State WL Wings | Conflict claim records (state-held) | Crop calendar, conflict database | Per-state / per-reserve |
| **Y2 Q3** | **Landslide prediction** | NDMA, SDMAs, BRO | GSI inventory + SAR | Lithology layer, Sentinel-1 SAR | Per-state subscription |
| **Y2 Q4** | **Invasive species** | ICFRE, Tiger reserves | Sentinel-2 spectral (semi-auto) | Spectral training data | Research partnership initially |
| **Y3** | **Drought/crop stress** | MoA, PMFBY, insurance | PMFBY yield data, NDVI anomaly | Crop calendar, irrigation | Per-district / insurance SaaS |
| **Y3** | **Carbon stock risk** | CAMPA, REDD+ developers | NDVI + fire + deforestation (own) | Biomass allometry | Carbon credit partnership |

---

## The Platform Pitch

### To Government (MoEFCC / NDMA)

> "EcoFire proves the architecture. Same satellite data, same grid, same learning system — but instead of predicting fire, predict deforestation. Or landslides. Or conflict.
>
> You don't buy 5 separate AI systems from 5 vendors. You buy one spatial intelligence platform that adds a new prediction layer every quarter. Fire in Q1, deforestation in Q2, conflict in Q3. Same dashboard, same officers, same patrol app.
>
> The cost of each new layer is marginal — we've already built the data pipeline, the grid, the learning system. The first product costs Rs X. The second costs Rs X/5. By the fifth, it's nearly free."

### To Investors / Grant Bodies

> "EcoFire is not a fire company. It's a spatial prediction platform for environmental intelligence. Fire is our wedge — it has the cleanest feedback loop (weekly satellite ground truth), the most urgent government need (zero existing prediction), and the simplest deployment (PDF to forest officer).
>
> But the real business is: once the grid, pipeline, and learning system exist, every new environmental prediction problem costs 10-20% of the first. The TAM isn't forest fire — it's the entire $2B Indian environmental compliance and disaster management market."

### The Moat Compounds Across Products

| Product | Training Data Generated | Benefits |
|---------|----------------------|----------|
| Fire | 40K cells × 52 weeks × N states | Weather-vegetation-fire relationships |
| + Deforestation | Same cells, forest change labels | Land use change patterns |
| + HWC | Conflict + crop + animal movement | Human-wildlife interface dynamics |
| + Landslide | Slope stability under saturation | Terrain-hydrology relationships |
| **Combined** | **Multi-hazard risk model** | **Cells with fire risk + deforestation pressure + conflict history + landslide susceptibility = comprehensive environmental risk score** |

The end state is a **multi-hazard environmental risk platform** where each prediction product improves every other product through shared features and cross-label transfer learning.

Fire cells that burn and don't recover → deforestation risk goes up.
Deforestation cells near elephant corridors → HWC risk goes up.
Heavy rainfall on fire-scarred slopes → landslide risk goes up.
The predictions become **correlated** — and modeling them together beats modeling them separately.

---

## Competitive Landscape for Adjacent Products

| Product | Who's Doing This in India? | Status |
|---------|--------------------------|--------|
| Fire prediction | **Nobody** (EcoFire is first) | Greenfield |
| Deforestation prediction | Global Forest Watch (WRI) does DETECTION, not prediction. No India-specific prediction system. | Greenfield for prediction |
| HWC prediction | WildSeve (Nikhil built it) does REPORTING. IISc has some spatial analysis. No operational prediction. | Near-greenfield |
| Landslide prediction | GSI does susceptibility MAPPING (static). ISRO NRSC does post-event. No weekly prediction. | Greenfield for dynamic prediction |
| Drought prediction | ICAR does crop weather advisories. No spatial prediction at 1km. | Greenfield at resolution |
| Invasive species prediction | ICFRE/APFIS does inventory. No spread prediction. | Completely greenfield |
| Carbon stock risk | FSI CFCA does assessment. No predictive layer. | Greenfield |

**Pattern:** Every single adjacent domain has the same structure as fire — detection/mapping/assessment exists, PREDICTION does not. EcoFire's architecture directly addresses this gap across all of them.

---

## Key References from MoEFCC RAG

- **Deforestation:** Draft NFP 2018 identifies it as top threat. FSI biennial mapping = DETECTION not prediction.
- **HWC:** MoEFCC 2019-20 mentions "DSS Software for Human Elephant Conflict" development. M-STrIPES for tiger patrols (2010). 88 elephant corridors prioritized. All monitoring, no prediction.
- **Landslide:** Uttarakhand comments note "frequency & intensity increasing, deforestation rendered soil loose." NHIDCL tracks major slides. No prediction system.
- **Carbon:** FSI CFCA established 2019. India's Long-Term Low Carbon Strategy (COP27) values forests at Rs 6 lakh Cr. Assessment exists, prediction doesn't.
- **Invasive species:** ICFRE compiles APFIS data. Fourth National Report to CBD identifies invasive alien species as key threat. No spread prediction.
- **Drought:** Western Ghats High Level Working Group identifies climate-crop vulnerability. No spatial prediction at 1km.
