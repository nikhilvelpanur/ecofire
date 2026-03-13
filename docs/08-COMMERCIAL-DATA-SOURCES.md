# Commercial & Premium Data Sources for Fire Prediction

**Date:** 2026-03-11
**Context:** EcoFire is at 9% Precision@50 using free data. Bottlenecks: (1) ERA5 weather at 30km, (2) NDVI monthly only, (3) no fuel moisture data.
**Study area:** ~40,000 cells at 1km resolution across Karnataka's forests, 72 months (2020-2025).

---

## Executive Summary

The highest-impact upgrades are not the most expensive ones. Before spending on commercial data, there are **three free datasets we are NOT yet using** that could meaningfully move the needle:

| Priority | Data Source | Cost | Expected Impact | Effort |
|----------|-----------|------|----------------|--------|
| 1 | **ERA5-Land** (9km weather, FREE) | $0 | HIGH -- 3x resolution upgrade from 30km to 9km | Low -- drop-in replacement |
| 2 | **SMAP 1km soil moisture** (FREE) | $0 | HIGH -- direct fuel moisture proxy | Medium |
| 3 | **Copernicus CEMS FWI** (8km, FREE) | $0 | MEDIUM -- pre-computed fire danger indices | Low |
| 4 | **ECOSTRESS** water stress (30-70m, FREE) | $0 | MEDIUM -- vegetation moisture stress | Medium -- irregular revisit |
| 5 | **HLS weekly NDVI** (30m, FREE) | $0 | MEDIUM -- upgrade from monthly to ~weekly | Medium |
| 6 | **IMD gridded weather** (25km, FREE) | $0 | LOW-MEDIUM -- ground-truth calibrated for India | Medium |
| 7 | **NCMRWF IMDAA** (12km reanalysis, FREE) | $0 | MEDIUM -- India-specific high-res reanalysis | Medium |
| 8 | Tomorrow.io API (1-3km weather) | ~$300-1000/yr | MEDIUM -- finer weather, fire index | Low |
| 9 | Open-Meteo (9km weather API) | $0-350/yr | LOW -- same as ERA5-Land but via API | Low |
| 10 | Planet Planetary Variables (soil moisture 100m) | ~$5K-50K/yr | HIGH -- but expensive | Medium |
| 11 | Pixxel hyperspectral (5m, 150+ bands) | $10K-100K+/yr | HIGH potential -- fuel moisture from SWIR | High |
| 12 | OroraTech thermal fire detection | ~$600-5000+/yr | LOW for prediction, HIGH for validation | Low |

**Recommendation:** Exhaust free options first (items 1-7), which could plausibly push from 9% to 15-20% Precision@50. Then evaluate Tomorrow.io ($300-1K/yr) as the cheapest commercial upgrade. Planet and Pixxel only if grant-funded.

---

## TIER 1: FREE DATA WE SHOULD ADD IMMEDIATELY

### 1. ERA5-Land (Copernicus/ECMWF) -- TOP PRIORITY

**What:** High-resolution land surface reanalysis -- same family as ERA5 but at 9km instead of 30km.
**Resolution:** ~9km spatial, hourly temporal
**Coverage:** Global, 1950-present (5-day latency)
**Variables:** 50+ variables including temperature, soil moisture (4 layers), snow, radiation, heat fluxes, evaporation, runoff, wind, precipitation, dewpoint, surface pressure
**Cost:** FREE via Copernicus Climate Data Store (CDS)
**API:** Yes -- CDS API (`cdsapi` Python package), also available on Google Earth Engine
**India coverage:** Full

**Why this matters for us:**
- We are currently using ERA5 at ~30km, which means each weather "pixel" covers ~900 km2 -- roughly 900 of our 1km cells share identical weather values. ERA5-Land at 9km means ~81 km2 per pixel, giving each cell more distinctive weather features.
- Includes **4-layer soil moisture** (7cm, 28cm, 100cm, 289cm depths) -- a direct proxy for fuel moisture that we completely lack.
- Includes **soil temperature** at 4 levels -- related to fire spread.
- Includes **leaf area index** (both high and low vegetation) -- a vegetation state variable.
- This is a drop-in replacement: same CDS API, same NetCDF format, same variable structure.

**Estimated impact:** HIGH. The 3x resolution improvement alone addresses our #1 bottleneck. The soil moisture layers address bottleneck #3. This single free upgrade could be worth more than any commercial product.

**How to get it:**
```python
# Same CDS API we already use for ERA5
import cdsapi
c = cdsapi.Client()
c.retrieve('reanalysis-era5-land', {...})
```

Sources:
- [ERA5-Land | ECMWF](https://www.ecmwf.int/en/era5-land)
- [ERA5-Land on Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

---

### 2. SMAP Downscaled 1km Soil Moisture (NASA) -- HIGH PRIORITY

**What:** Global daily surface soil moisture at 1km, derived from SMAP L-band radiometer downscaled with MODIS thermal data.
**Resolution:** 1km spatial, daily temporal
**Coverage:** Global (land), available through mid-2024. The base 9km SMAP product continues to present.
**Variables:** Surface soil moisture (top 5cm)
**Cost:** FREE via NASA Earthdata
**API:** Yes -- NASA Earthdata CMR API, also on GEE
**India coverage:** Full (between ~8N and ~37N latitude for Indian subcontinent)

**Why this matters:**
- 1km soil moisture is EXACTLY what we need -- maps directly to our grid cells.
- Soil moisture is the single best proxy for dead fuel moisture content, which is the #1 physical driver of fire ignition probability.
- Available daily, so we can compute weekly statistics (mean, min, trend).
- Even the base 9km SMAP product (which continues to present and is on GEE) would be valuable.

**Estimated impact:** HIGH. Directly addresses bottleneck #3 (no fuel moisture data). This is the variable most correlated with fire ignition in the literature.

**How to get it:**
- NSIDC DAAC: https://nsidc.org/data/nsidc-0779/versions/1
- GEE: `NASA/SMAP/SPL3SMP_E/006` (9km version, currently available through Oct 2025)

Sources:
- [SMAP 1km Downscaled Product](https://nsidc.org/data/nsidc-0779/versions/1)
- [SMAP on GEE](https://developers.google.com/earth-engine/datasets/catalog/NASA_SMAP_SPL3SMP_E_006)

---

### 3. Copernicus Emergency Management Service -- Fire Danger Indices (FREE)

**What:** Pre-computed fire weather indices (FWI system, NFDRS, McArthur) derived from ECMWF weather models. These are the STANDARD fire danger metrics used by fire agencies worldwide.
**Resolution:** ~8km (ECMWF model) and ~10km (MeteoFrance model)
**Coverage:** Global, 1940-present for historical; 1-9 day forecasts
**Variables:** FWI, FFMC (Fine Fuel Moisture Code), DMC (Duff Moisture Code), DC (Drought Code), ISI (Initial Spread Index), BUI (Build Up Index)
**Cost:** FREE via Copernicus Climate Data Store
**API:** Yes -- CDS API (`cdsapi`)
**India coverage:** Full (via GWIS - Global Wildfire Information System)

**Why this matters:**
- These are EXPERT-DESIGNED fire danger features. FFMC estimates the moisture content of litter and fine fuels. DMC tracks moderate duff layer drying. DC tracks deep duff drought.
- We are currently trying to learn fire danger from raw weather variables (temp, humidity, wind, precip). These indices encode decades of fire science knowledge into composite features.
- At 8km resolution, these are BETTER than our current 30km ERA5 weather.
- The Canadian FWI system is specifically designed as a daily fire danger rating -- adding it as a feature should help our model directly.

**Estimated impact:** MEDIUM-HIGH. Provides pre-engineered features that encode fire science. The FFMC and DC components are especially relevant -- they track fuel dryness at different timescales.

**How to get it:**
```python
c.retrieve('cems-fire-historical-v1', {
    'variable': ['fire_weather_index', 'fine_fuel_moisture_code', ...],
    'product_type': 'reanalysis',
    ...
})
```

Sources:
- [EFFIS Fire Danger Forecast](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/fire-danger-forecast)
- [CEMS Fire Danger Indices](https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1)
- [GWIS Global](https://gwis.jrc.ec.europa.eu/about-gwis/technical-background/fire-danger-forecast)

---

### 4. ECOSTRESS Water Stress / Evaporative Stress Index (NASA, FREE)

**What:** Space-based thermal infrared measurement of plant water stress. The Evaporative Stress Index (ESI) is a LEADING drought indicator -- it detects vegetation stress BEFORE visible wilting, making it predictive rather than reactive.
**Resolution:** 30-70m spatial, irregular temporal (ISS orbit, not sun-synchronous)
**Coverage:** Global between 52N and 52S latitude
**Variables:** Evapotranspiration (ET), Evaporative Stress Index (ESI), Land Surface Temperature (LST), Water Use Efficiency (WUE)
**Cost:** FREE via NASA Earthdata
**API:** Yes -- NASA LP DAAC
**India coverage:** Yes (within 52N/52S -- all of India covered)

**Why this matters:**
- Research from 2024 showed ECOSTRESS data can predict >90% of wildfire occurrences one week in advance when combined with other datasets.
- ESI detects pre-fire drought stress that NDVI cannot -- plants can be green (high NDVI) but moisture-stressed (low ESI).
- At 30-70m resolution, this is far finer than our 1km grid -- we can extract robust cell-level statistics.

**Caveats:**
- ISS orbit means irregular revisit -- not daily/weekly guaranteed observations.
- Coverage gaps are common. Would need temporal gap-filling or composite strategy.
- Data requires processing (cloud masking, quality filtering).

**Estimated impact:** MEDIUM. Powerful signal but unreliable temporal coverage. Best used as an additional feature when available, with gap-filling.

Sources:
- [ECOSTRESS Data Products](https://ecostress.jpl.nasa.gov/data)
- [ECOSTRESS for Wildfire Prediction](https://www.earthdata.nasa.gov/learn/data-in-action/ecostress-data-offer-significant-potential-wildfire-prediction-analysis)

---

### 5. Harmonized Landsat-Sentinel (HLS) for Weekly NDVI (NASA, FREE)

**What:** Analysis-ready surface reflectance combining Landsat 8/9 and Sentinel-2A/B/C, providing observations every ~2-3 days at 30m resolution.
**Resolution:** 30m spatial, ~2-3 day revisit (combined constellation)
**Coverage:** Global land
**Variables:** Surface reflectance in multiple bands, plus derived NDVI, EVI, NDMI, NBR, etc.
**Cost:** FREE via NASA Earthdata, also on GEE
**API:** Yes -- NASA CMR, GEE

**Why this matters:**
- We currently have MONTHLY NDVI from Sentinel-2 alone. HLS gives us observations every 2-3 days by combining Landsat + Sentinel-2.
- This enables TRUE WEEKLY NDVI composites aligned with our prediction timestep.
- The NDMI (Normalized Difference Moisture Index) band is available and directly relates to vegetation moisture.
- 30m resolution vs our 10m Sentinel-2, but the temporal improvement from monthly to weekly far outweighs the spatial downgrade.

**Estimated impact:** MEDIUM. Directly addresses bottleneck #2 (monthly NDVI). Weekly vegetation dynamics capture rapid drying events that monthly data misses entirely.

Sources:
- [HLS Project at NASA](https://www.earthdata.nasa.gov/data/projects/hls)
- [HLS on GEE](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002)

---

### 6. IMD Gridded Weather Data (India Met Department, FREE)

**What:** India-specific gridded daily rainfall at 0.25-degree (~25km) and temperature at 1-degree resolution, derived from GROUND STATION observations.
**Resolution:** 0.25 degree (~25km) for rainfall, 1 degree for temperature
**Coverage:** India only, 1901-present
**Variables:** Daily rainfall, max/min temperature
**Cost:** FREE via IMD Climate Data Portal
**API:** Yes -- IMD CDSP portal, also `imdlib` Python package

**Why this matters:**
- This is GROUND-TRUTH weather for India, calibrated from actual rain gauges. ERA5 is a model reanalysis -- it can be systematically biased for Indian conditions.
- Karnataka has significant orographic rainfall effects (Western Ghats) that coarse reanalysis can miss.
- Could be used as calibration or additional feature alongside ERA5-Land.

**Estimated impact:** LOW-MEDIUM. Resolution is similar to ERA5. Main value is as ground-truth calibration. The `imdlib` Python library makes integration easy.

Sources:
- [IMD Gridded Data Download](https://www.imdpune.gov.in/Clim_Pred_LRF_New/Grided_Data_Download.html)
- [IMDLIB Python Package](https://imdlib.readthedocs.io/en/latest/)

---

### 7. NCMRWF IMDAA Reanalysis (India, FREE)

**What:** Indian Monsoon Data Assimilation and Analysis -- India-specific high-resolution reanalysis at 12km, produced by India's National Centre for Medium Range Weather Forecasting.
**Resolution:** 12km spatial, hourly temporal
**Coverage:** Indian domain, 1979-present
**Variables:** Full atmospheric state (temperature, humidity, wind, pressure, precipitation, radiation, soil moisture, etc.)
**Cost:** FREE via NCMRWF data portal
**API:** Via NCMRWF Reanalysis Data Services portal (registration required)

**Why this matters:**
- This is the HIGHEST-RESOLUTION FREE reanalysis available for India, specifically tuned for the Indian domain.
- 12km is better than ERA5's 30km, though slightly coarser than ERA5-Land's 9km.
- Being India-specific, it assimilates Indian surface observations that global reanalysis may miss.
- NCMRWF also runs a 4km regional model (NCUM-R) -- worth investigating for near-real-time use.

**Estimated impact:** MEDIUM. Could complement ERA5-Land, especially for precipitation (which is poorly resolved in global reanalysis over India's Western Ghats).

Sources:
- [NCMRWF Data Portal](https://www.ncmrwf.gov.in/data/)
- [NCMRWF RDS](https://rds.ncmrwf.gov.in/)

---

## TIER 2: LOW-COST COMMERCIAL DATA ($100-$1,000/yr)

### 8. Tomorrow.io Weather API

**What:** Commercial weather API with real-time, forecast, and historical data. Includes Fosberg Fire Weather Index.
**Resolution:** 2.5-3km spatial, hourly temporal, 15-day forecast
**Variables:** 80+ data fields including temperature, wind, precipitation, humidity, fire index (Fosberg FWI), plus their own satellite constellation data
**Cost:**
  - Free tier: 500 calls/day (good for testing)
  - Paid: Contact sales. Based on API call volume. Likely ~$100-300/month for our volume.
**API:** Yes -- REST API, well-documented
**India coverage:** Global including India

**Fire-specific:** Provides `fireIndex` (Fosberg FWI, 0-100 scale).
  - Free tier: -6 hours to +15 days
  - Paid: -7 days historical to +15 days forecast

**Why this matters:**
- 2.5-3km resolution is better than ERA5 (30km) and ERA5-Land (9km) for weather.
- Built-in fire weather index saves us computing it ourselves.
- For historical data reconstruction (our training data), we'd need their historical API which is paid.

**Estimated impact:** MEDIUM. The resolution improvement is real but incremental over ERA5-Land (9km). The main advantage is convenience (API, fire index built-in). Not worth it if ERA5-Land + CEMS FWI covers the gap.

**Key question:** Does their historical API cover 2020-2025 at 3km for India? This is critical for training data. If only forecast-forward, limited utility.

Sources:
- [Tomorrow.io Weather API](https://www.tomorrow.io/weather-api/)
- [Tomorrow.io Fire Data Layer](https://docs.tomorrow.io/reference/data-layers-fire)
- [Tomorrow.io Pricing](https://support.tomorrow.io/hc/en-us/articles/23554984091156)

---

### 9. Open-Meteo API

**What:** Open-source weather API aggregating multiple national weather models. Free for non-commercial, cheap for commercial.
**Resolution:** 1-11km depending on model and region. India likely gets 9-11km from ECMWF IFS.
**Variables:** Temperature, precipitation, humidity, wind, solar radiation, soil moisture, soil temperature, 80+ years of historical data
**Cost:**
  - Free: Non-commercial, <10,000 calls/day
  - Standard: $29/month (1M calls/month)
  - Professional: $99/month (5M calls/month, includes historical API)
**API:** Yes -- excellent REST API, Python client available
**India coverage:** Global

**Why this matters:**
- At $0-99/month, this is the cheapest way to get a clean weather API.
- The underlying data is mostly ECMWF (same as ERA5), so the resolution improvement over downloading ERA5 ourselves is minimal.
- Main value: convenience and speed of integration. Historical Weather API requires Professional plan ($99/mo).

**Estimated impact:** LOW. The data is largely what we can get free from ERA5-Land/CDS. Pay only if API convenience is worth $1,200/year over direct CDS downloads.

Sources:
- [Open-Meteo Pricing](https://open-meteo.com/en/pricing)
- [Open-Meteo Historical API](https://open-meteo.com/en/docs/historical-weather-api)

---

### 10. OroraTech Wildfire Detection Platform

**What:** Thermal satellite constellation specifically for wildfire detection. 8 CubeSats with thermal infrared sensors, detecting fires as small as 10x10m.
**Resolution:** Detections at 10m level, global coverage
**Coverage:** Global, real-time alerts
**Variables:** Fire detection, fire location, thermal intensity
**Cost:** Starting at ~EUR 50/month (~$600/year). Enterprise/government pricing on request.
**API:** Yes -- API and platform access
**India coverage:** Global (India included)

**Why this matters for us:**
- NOT useful for prediction (detects fires after they start), but extremely useful for VALIDATION of our predictions.
- Could supplement VIIRS FIRMS data with faster detection and smaller fire size sensitivity.
- Their 25+ satellite network provides more frequent revisits than VIIRS alone.

**Estimated impact on prediction:** LOW (doesn't help predict, only validate). But at EUR 50/month, it's cheap insurance for operational validation.

Sources:
- [OroraTech Wildfire Solution](https://ororatech.com/all-products/wildfire-solution)
- [OroraTech Technology](https://ororatech.com/company/technology)

---

## TIER 3: MEDIUM-COST COMMERCIAL DATA ($1,000-$10,000/yr)

### 11. Spire Weather (High-Resolution Forecasts)

**What:** Space-based weather data company with its own satellite constellation (radio occultation + microwave). Provides high-resolution weather forecasts.
**Resolution:** 3km (US, Europe, SE Asia), customizable down to 1km for specific regions
**Variables:** Full weather suite: temperature, humidity, wind, precipitation, pressure, etc. Hourly forecasts up to 6 days.
**Cost:** Enterprise pricing, likely ~$3,000-10,000/year for regional API access
**API:** Yes -- REST API
**India coverage:** Global. SE Asia at 3km may extend to parts of India; otherwise likely 11km global.

**Why this matters:**
- If they offer 3km or 1km over India, this would be a significant upgrade.
- Their radio occultation data provides atmospheric profiles that improve weather model accuracy over data-sparse regions (relevant for India).

**Estimated impact:** MEDIUM-HIGH if 1-3km India coverage is available. Need to confirm coverage area.

Sources:
- [Spire High-Resolution Forecast](https://spire.com/weather-climate/high-resolution-weather-forecast/)
- [Spire Weather API](https://spire.com/weather-climate/weather-api-data-solutions/)

---

### 12. SatSure Soil Moisture & Vegetation (India-specific)

**What:** Indian company providing farm-level soil moisture and vegetation analytics derived from satellite imagery, specifically designed for Indian conditions.
**Resolution:** Farm-level (~field scale, likely 10-30m)
**Variables:** Soil moisture, vegetation indices, crop health, land use
**Cost:** Not publicly listed. As an Indian startup focused on agriculture/insurance, likely willing to do research partnerships. Estimate $2,000-10,000/year for API access.
**API:** Yes -- SatSure Sparta platform with API
**India coverage:** India-focused (their primary market)

**Why this matters:**
- Being India-specific, their models are calibrated for Indian soils, monsoon patterns, and crop types.
- They have existing relationships with Indian government agencies.
- Could be a PARTNERSHIP opportunity -- fire prediction in forests is adjacent to their agriculture analytics.

**Estimated impact:** MEDIUM. Their products are agriculture-focused, not forest/fire-focused, but the underlying soil moisture data would transfer.

**Research/startup discount:** As a fellow Indian startup, there may be partnership/research collaboration potential. They work with government agencies and could be a natural partner for a forest fire system.

Sources:
- [SatSure](https://www.satsure.co/)
- [SatSure Soil Moisture Launch](https://www.prnewswire.com/in/news-releases/satsure-launches-farm-level-soil-moisture-amp-india-cropland-data-using-satellite-imagery-and-artificial-intelligence-868507806.html)

---

## TIER 4: HIGH-COST COMMERCIAL DATA ($10,000+/yr)

### 13. Planet Labs -- PlanetScope Daily Imagery + Planetary Variables

**What:** Daily 3-5m optical imagery of the entire globe, plus derived "Planetary Variables" (soil moisture at 100m, land surface temperature, crop biomass).

**PlanetScope Imagery:**
- Resolution: 3m spatial, daily temporal
- Bands: Blue, Green, Red, NIR (4 bands), or 8-band SuperDove
- Pricing: "Hectares Under Management" model. NOT publicly listed. Ballpark:
  - Min purchase: 100 hectares (1 km2)
  - Three pricing tiers by country (India likely Tier 2 or 3)
  - Community estimates: EUR 8-15 per km2 per year via Sentinel Hub
  - For our area: 40,000 km2 x ~$10/km2/yr = ~$400,000/year (PROHIBITIVE)

**Planetary Variables (from VanderSat acquisition):**
- Soil Water Content: 20m, 100m, or 1000m resolution; near-daily
- Land Surface Temperature: 100m or 1000m; near-daily
- Crop Biomass: 10m; based on optical + radar fusion
- Pricing: Not public. Sales only. Likely $10,000-50,000/year for regional coverage.

**Research/Education Program:**
- Free 3,000 km2/month for accredited university researchers
- Requires university email (.edu equivalent)
- India: Possible through E&R program if we have a university partner
- NOT available for startups or nonprofits directly

**NICFI Tropical Forest Program:**
- Planet provides free monthly basemaps (4.77m) of tropical forests (30N-30S)
- Karnataka is within coverage area
- Program ended April 2025, new phase expected but not yet launched
- If renewed, this would be FREE monthly NDVI at ~5m resolution

**How to estimate cost for our use case:**
- We need daily NDVI across ~40K cells (covering ~35,000 km2 of Karnataka forest)
- At ~$10/km2/yr: $350,000/year (way too expensive)
- Planetary Variables (soil moisture at 1km): More realistic, maybe $5,000-20,000/year
- Research program: Free but limited to 3,000 km2/month and requires university affiliation

**Estimated impact:** HIGH for daily NDVI, VERY HIGH for soil moisture at 100m. But cost-prohibitive for imagery. Planetary Variables (SWC) is the realistic product to pursue.

Sources:
- [Planet Pricing](https://www.planet.com/pricing/)
- [Planet Science Programs](https://www.planet.com/science/)
- [Planet NICFI Program](https://www.planet.com/nicfi/)
- [Planet Planetary Variables -- Soil Water Content](https://developers.planet.com/docs/planetary-variables/soil-water-content/)
- [Sentinel Hub PlanetScope Pricing](https://www.sentinel-hub.com/faq/how-much-will-an-image-cost/)

---

### 14. Pixxel Hyperspectral Imagery (Indian Company)

**What:** India's first private satellite constellation. 6 operational Firefly satellites capturing hyperspectral imagery at 5m resolution with 150+ spectral bands.
**Resolution:** 5m spatial, 40km swath width
**Bands:** 150+ bands across VNIR and SWIR (400-2500nm range)
**Cost:** Not publicly disclosed. Aurora platform has "per km2" pricing with 100 km2 minimum order.
**API:** Yes -- Aurora platform with API access
**India coverage:** Global, but India is home market

**Why this matters for fire:**
- Hyperspectral SWIR bands can directly estimate LIVE FUEL MOISTURE CONTENT (LFMC) -- the holy grail for fire prediction.
- 150+ bands capture subtle moisture signatures invisible to multispectral sensors like Sentinel-2 (which has only 13 bands).
- Being Indian, there's partnership/discount potential and government alignment.
- Selected by IN-SPACe to build India's national EO constellation (with SatSure, Dhruva Space, PierSight).

**Caveats:**
- Constellation is new (first light March 2025). Data archive is limited.
- Revisit rate with 6 satellites is not daily -- maybe weekly at best for a specific area.
- Hyperspectral processing requires specialized expertise.
- Cost unknown but likely $50-200/km2 for tasking, $10K-100K+ annually.

**Estimated impact:** VERY HIGH potential for LFMC estimation. But new, expensive, and processing-heavy. Better as a research collaboration than a purchased data product.

**Best approach:** Contact Pixxel about a research partnership. An Indian startup working on forest fire prediction using their data would be excellent PR for them. NASA CSDA also provides Pixxel data to NASA-funded researchers.

Sources:
- [Pixxel Hyperspectral Imagery](https://www.pixxel.space/hyperspectral-imagery)
- [Pixxel Aurora Platform](https://www.pixxel.space/aurora)
- [Pixxel on NASA CSDA](https://www.earthdata.nasa.gov/learn/webinars/nasa-csda-program-vendor-focus-pixxel)

---

### 15. Maxar / Airbus -- Very High Resolution Optical

**What:** VHR satellite imagery (30-50cm resolution) from WorldView, Pleiades, and SPOT constellations.
**Resolution:** 30cm-1.5m (Maxar WorldView), 50cm (Airbus Pleiades), 1.5m (SPOT)
**Pricing:**
  - Archive: $15-30/km2 (Maxar), EUR 3.80-18/km2 (Airbus, depending on resolution)
  - New tasking: $40-100+/km2
  - Minimum order: 25-100 km2
**API:** Yes -- various platforms (Maxar ARD, UP42, etc.)
**India coverage:** Global archive, tasking available

**Why this is NOT relevant for us:**
- VHR imagery is overkill for 1km grid fire prediction. We don't need 30cm pixels.
- Cost for 35,000 km2 would be $500K-1M+ per acquisition
- These products are for damage assessment AFTER fires, not prediction BEFORE

**Estimated impact:** NONE for our use case. Do not pursue.

---

### 16. Descartes Labs / EarthDaily Analytics

**What:** ML-processed Earth observation data platform. Acquired by EarthDaily in 2024. Provides analysis-ready data and compute platform.
**Products:** Cloud-cleared composites, analytics-ready imagery stacks, Python API
**Cost:** Enterprise pricing, likely $10,000-50,000+/year
**API:** Yes -- Python SDK, Jupyter notebooks
**India coverage:** Global

**Status:** Being integrated into EarthDaily post-acquisition. Their EarthDaily constellation (launching 2025) will provide daily 5m multispectral imagery -- potentially more cost-effective than Planet for large-area monitoring.

**Estimated impact:** LOW priority now. Wait for EarthDaily constellation data availability and pricing.

Sources:
- [EarthDaily / Descartes Labs](https://earthdaily.com/blog/the-descartes-labs-platform)

---

## TIER 5: LIVE FUEL MOISTURE CONTENT (LFMC) -- SPECIAL FOCUS

LFMC is the most important variable we're missing. Here's the landscape:

### No commercial LFMC product exists globally as of 2026.

The state of LFMC estimation:

| Approach | Source | Resolution | Status | Cost |
|----------|--------|-----------|--------|------|
| MODIS-derived LFMC (deep learning) | [GitHub: LFMC_from_MODIS](https://github.com/lynn-miller/LFMC_from_MODIS) | ~500m-1km | Research code, open-source | FREE |
| UCAR Fuel Moisture Content Retrievals | [UCAR RAL](https://ral.ucar.edu/tool/fuel-moisture-content-retrievals) | GOES/VIIRS-based | Operational for US | FREE (US only) |
| Globe-LFMC database | Published dataset | Point samples | Historical ground truth | FREE |
| Sentinel-2 LFMC estimation | Multiple papers | 10-20m | Research | FREE (compute cost) |
| Copernicus CEMS FFMC/DMC/DC | CDS | 8km | Operational | FREE |
| Planet SWC as proxy | Planetary Variables | 100m-1km | Operational | $5K-50K/yr |
| Pixxel SWIR-derived LFMC | Hyperspectral | 5m | Potential | Unknown |

**Recommended approach:**
1. Use Copernicus CEMS FFMC/DMC/DC as immediate fire fuel proxies (FREE)
2. Use SMAP 1km soil moisture as surface moisture proxy (FREE)
3. Use ERA5-Land soil moisture (4 layers) as subsurface moisture proxy (FREE)
4. Build our own LFMC estimator using the MODIS deep learning approach (FREE, requires compute)
5. If funded: Get Planet SWC at 100m for ground-truth calibration

---

## TIER 6: FREE DATASETS WE MIGHT HAVE MISSED

### On AWS Registry of Open Data

| Dataset | What | Relevance |
|---------|------|-----------|
| ECMWF real-time forecasts | IFS HRES at 9km | Same as Open-Meteo source, free on S3 |
| Sentinel-2 Cloud-Optimized GeoTIFFs | Analysis-ready S2 on AWS | Could speed up our NDVI pipeline |
| Capella SAR | All-weather synthetic aperture radar | Could penetrate clouds, estimate biomass moisture |
| NOAA GOES-16/17 | Geostationary satellite, 5-min thermal | Sub-daily fire detection, land surface temperature |
| Copernicus DEM 30m | Digital elevation model | We already have SRTM, but this is newer/better |

### On Google Earth Engine (FREE for research)

| Dataset | What | Relevance |
|---------|------|-----------|
| MODIS Daily NDVI (MOD13A1) | 500m, 16-day composite | Coarser than S2 but higher temporal frequency |
| MODIS LST (MOD11A1) | 1km, daily land surface temperature | Fire risk indicator |
| CHIRPS Daily Precipitation | 5km, daily, 1981-present | Alternative/complement to ERA5 precip for India |
| TerraClimate | 4km monthly | Precipitation, temperature, VPD, soil moisture, AET |
| GLDAS (Global Land Data Assimilation) | 25km, 3-hourly | Soil moisture, ET, snow, runoff |

### Other Free Resources

| Dataset | What | Relevance |
|---------|------|-----------|
| Global Fire Weather Database (GFWED) | NASA GISS, 0.5 degree | Pre-computed FWI from reanalysis |
| GRIDMET (if US analogue exists for India) | 4km daily weather + fire indices | US only, but methodology is transferable |
| India MOSDAC | INSAT satellite products for India | 1-4km LST, cloud, precipitation |

---

## GOOGLE EARTH ENGINE -- Free vs Paid

| Feature | Community (Free) | Basic ($500/mo) | Professional ($2000/mo) |
|---------|------------------|-----------------|------------------------|
| Monthly batch compute | Limited (TBD April 2026) | 100 EECU-hours | 500 EECU-hours |
| Online compute | Limited | 33 EECU-hours | 166 EECU-hours |
| Storage | Limited | 100 GB | 1 TB |
| Concurrent tasks | Subject to availability | Up to 8 | Up to 20 |
| Data catalog | Same | Same | Same |
| SLA | No | No | Yes |

**Key:** GEE paid tier does NOT give you access to additional datasets. It only gives more compute and storage. The data catalog is identical across all tiers. For us, the Community tier should suffice for NDVI extraction and data processing.

**Important change:** Starting April 27, 2026, GEE will enforce quotas on non-commercial projects. You'll need to select a tier. Community tier will have limited compute.

Sources:
- [GEE Pricing](https://cloud.google.com/earth-engine/pricing)
- [GEE Noncommercial Tiers](https://developers.google.com/earth-engine/guides/noncommercial_tiers)

---

## COPERNICUS -- Free vs Paid

Copernicus is and will remain FREE. There are no "premium" paid Copernicus products. All Copernicus services (C3S, CAMS, CEMS) provide data at no cost through the Climate Data Store and Data Space Ecosystem.

What you pay for:
- **Processing/compute** on Copernicus Data Space Ecosystem (their cloud platform)
- **Higher API throughput** (faster downloads)

What's free and relevant that we're NOT yet using:
- ERA5-Land (9km weather + soil moisture)
- CEMS Fire Danger Indices (FWI, FFMC, DMC, DC at 8km)
- CAMS air quality data (could indicate smoke/existing fires nearby)

---

## INDIAN COMMERCIAL ECOSYSTEM

### ISRO Commercial Arm (NSIL/Antrix)

- **NSIL** (NewSpace India Limited) sells data from Cartosat, Resourcesat, RISAT, Oceansat
- Resourcesat LISS-III provides 23.5m multispectral imagery -- potentially useful
- **Bhuvan** portal offers free downloads of up to 2.5m imagery for 177 cities, 25m resolution data nationally
- **Bhoonidhi** portal is ISRO's Earth Observation Data services platform
- Pricing: Not publicly listed. Government rates likely very competitive for Indian entities.

### Indian Startups

| Company | Product | Relevance |
|---------|---------|-----------|
| **Pixxel** | Hyperspectral 5m, 150+ bands | LFMC estimation from SWIR (discussed above) |
| **SatSure** | Soil moisture, vegetation analytics | Farm-level data, India-calibrated (discussed above) |
| **GalaxEye** | SAR + optical fusion satellite (Drishti, 2026 launch) | All-weather observation |
| **Dhruva Space** | Satellite platforms, ground stations | Infrastructure, not direct data |
| **Satpalda** | Satellite image processing services | Could be a processing partner |

**Mega-Project:** Pixxel-led consortium (with SatSure, Dhruva Space, PierSight) won IN-SPACe contract to build India's national 12-satellite EO constellation. Rs 1,200 crore investment. Data should become available through NSIL. This could dramatically change data availability for Indian applications in 2-3 years.

Sources:
- [NSIL](https://www.nsilindia.co.in/)
- [Bhoonidhi](https://bhoonidhi.nrsc.gov.in/)
- [Pixxel IN-SPACe Consortium](https://www.pixxel.space/news/pixxel-led-consortium-with-partners-dhruva-space-piersight-and-satsure-wins-in-space-proposal-to-build-indias-national-eo-constellation)

---

## RECOMMENDED ACTION PLAN

### Phase 1: Free Data Upgrades (Week 1-2, $0)

1. **Switch ERA5 to ERA5-Land** (9km). Same CDS API. Add soil moisture layers (4 depths), soil temperature, leaf area index, dewpoint.
2. **Add SMAP soil moisture** to feature set. Use 9km GEE version (SPL3SMP_E) for now.
3. **Add Copernicus CEMS fire danger indices** (FWI, FFMC, DMC, DC). 8km via CDS API.
4. **Upgrade NDVI from monthly to HLS weekly** composites via NASA Earthdata or GEE.

**Expected impact:** These four changes combined could push Precision@50 from 9% to 15-25%. Soil moisture alone might add 3-5 percentage points based on fire science literature.

### Phase 2: Cheap Commercial Test (Month 2, ~$300)

5. **Test Tomorrow.io free tier** (500 calls/day) against ERA5-Land for your validation period. If historical data quality is better at 3km, consider $100-300/month.
6. **Investigate NCMRWF IMDAA** (free, 12km). Register for data portal access.

### Phase 3: Research Partnerships (Month 2-3, $0-minimal)

7. **Contact Pixxel** for research partnership. Pitch: "India's first AI forest fire prediction system using Indian hyperspectral satellite data." Good PR for both parties.
8. **Contact SatSure** about API access for forest soil moisture. They focus on agriculture but the data covers forest regions too.
9. **Apply for Planet E&R program** if you have a university collaborator.

### Phase 4: Grant-Funded Upgrades (Month 3+, $5K-20K)

10. **Planet Planetary Variables** (Soil Water Content at 100m). Budget $5K-20K/year.
11. **Pixxel Aurora** hyperspectral analysis. Budget $10K-50K.
12. These should only be pursued with grant funding (e.g., Mozilla grant, MoEFCC, IndiaAI).

---

## COST-BENEFIT SUMMARY

| Investment | Annual Cost | Expected Precision@50 Gain | $/percentage-point |
|-----------|------------|---------------------------|-------------------|
| ERA5-Land + SMAP + CEMS FWI (free) | $0 | +5-10 points | $0 |
| HLS weekly NDVI (free) | $0 | +2-4 points | $0 |
| ECOSTRESS + MODIS LFMC (free) | $0 | +1-3 points | $0 |
| Tomorrow.io (commercial) | $1,200/yr | +1-2 points | $600-1200 |
| Planet Soil Water Content | $10,000-50,000/yr | +3-5 points | $2K-17K |
| Pixxel hyperspectral LFMC | $10,000-100,000/yr | +5-10 points (speculative) | $1K-20K |
| Spire 1km weather | $3,000-10,000/yr | +1-3 points | $1K-10K |

**Bottom line:** The free upgrades (ERA5-Land, SMAP, CEMS FWI, HLS NDVI) should be implemented immediately. They address all three identified bottlenecks at zero cost. Commercial data should wait until free options are exhausted and we have a clearer picture of remaining performance gaps.
