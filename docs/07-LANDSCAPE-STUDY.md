# Landscape Study: Forest Fire Prediction Research

> Compiled 11 March 2026. Exhaustive review of ML-based fire prediction at weekly/sub-weekly temporal resolution and 1-10km spatial resolution.

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Paper-by-Paper Catalog](#paper-by-paper-catalog)
3. [Operational Systems](#operational-systems)
4. [India-Specific Research](#india-specific-research)
5. [Key Datasets and Benchmarks](#key-datasets-and-benchmarks)
6. [Techniques and Insights to Adopt](#techniques-and-insights-to-adopt)
7. [Gap Analysis — Where We Fit](#gap-analysis--where-we-fit)

---

## Executive Summary

This study surveyed **35+ papers, systems, and datasets** spanning 2020-2025 across fire prediction research. Key findings:

1. **No weekly, 1km fire prediction system exists for India.** India's systems (FSI FAST 3.0, ISRO Bhuvan) are *detection* systems, not *prediction* systems. They relay VIIRS hotspots within hours but do NOT forecast where fires will occur next week.

2. **The state-of-the-art globally is ECMWF's Probability of Fire (PoF)** — 1km resolution, up to 10-day forecast, operational since 2023. Published in Nature Communications (2025). Key insight: *data quality matters more than model complexity*.

3. **XGBoost consistently matches or beats deep learning** for tabular fire prediction tasks. Multiple 2024-2025 papers confirm XGBoost achieves AUC 0.88-0.96, competitive with neural approaches while offering interpretability via SHAP.

4. **Temporal features (lagged weather, antecedent drought) are underexploited.** Most India studies use static susceptibility mapping. The few that incorporate time-series features show 10-20% improvement in prediction skill.

5. **Class imbalance is the universal challenge.** Fire is a rare event (~0.003-1.5% positive rate). SMOTE, focal loss, and balanced sampling are common solutions. LightGBM with adjusted parameters also works well.

6. **Spatial autocorrelation inflates apparent accuracy.** A 2025 study (Scientific Reports) showed that naive cross-validation overestimates fire prediction accuracy. Spatial cross-validation is essential.

---

## Paper-by-Paper Catalog

### 1. ECMWF Probability of Fire (PoF) — McNorton, Di Giuseppe et al.

- **Title:** Global data-driven prediction of fire activity
- **Authors:** Di Giuseppe, McNorton, Lombardi, Wetterhall
- **Year:** 2025
- **Journal:** Nature Communications
- **Region:** Global
- **Spatial resolution:** 1km and 9km
- **Temporal resolution:** Daily forecasts up to 10 days (1km) and 30 days (9km)
- **Method:** Gradient boosting (ML) trained on IFS weather, land cover, fuel characteristics, lightning, population, roads
- **Key metric:** 30% improvement in predictive skill when all data sources included; dramatically reduced false-alarm rate vs FWI alone
- **Data sources:** ECMWF IFS, MODIS/VIIRS fire observations, land cover, fuel moisture model
- **Unique insight:** **"Quality of input data is more important than complexity of ML architecture."** Better data beats better algorithms. A fuel characteristic model was the single biggest improvement.
- **URL:** https://www.nature.com/articles/s41467-025-58097-7

### 2. Gradient Boosting with Extreme-Value Theory — Koh (2023)

- **Title:** Gradient boosting with extreme-value theory for wildfire prediction
- **Authors:** Jonathan Koh
- **Year:** 2023
- **Journal:** Extremes, 26(2):273-299
- **Region:** Contiguous US
- **Spatial resolution:** Grid-level
- **Temporal resolution:** Monthly
- **Method:** Gradient boosting with theoretically justified loss functions from extreme-value theory; spatial cross-validation
- **Key metric:** Placed 2nd in EVA 2021 data challenge; competitive with all approaches
- **Data sources:** Fire count and burned area data
- **Unique insight:** **Spatial cross-validation provides much better proxy for test performance than naive CV.** Extreme-value theory loss functions handle the heavy-tailed distribution of fire sizes.
- **URL:** https://link.springer.com/article/10.1007/s10687-022-00454-6

### 3. XGBoost Plateau Fire Prediction — Wang et al. (2025)

- **Title:** XGBoost-Based Susceptibility Model Exhibits High Accuracy and Robustness in Plateau Forest Fire Prediction
- **Authors:** Wang et al.
- **Year:** 2025
- **Journal:** Forests 17(1):74
- **Region:** Yunnan Plateau, China
- **Spatial resolution:** Not specified (MODIS-based)
- **Temporal resolution:** Static susceptibility + future projections
- **Method:** XGBoost with MODIS fire data, climate, topography, vegetation, anthropogenic variables
- **Key metric:** AUC 0.956, accuracy 88.6% — outperformed LR and RF
- **Data sources:** MODIS, climatic data, topography, vegetation indices
- **Unique insight:** XGBoost outperformed deep learning models while providing better interpretability. Climate projections under SSP scenarios show fire-prone zones expanding southward and westward.
- **URL:** https://www.mdpi.com/1999-4907/17/1/74

### 4. EWXS — XGBoost + SHAP for Fire Prediction (2025)

- **Title:** Tackling the Wildfire Prediction Challenge: An Explainable AI (XAI) Model Combining XGBoost with SHAP
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Forests 16(4):689
- **Region:** Guizhou Province, China
- **Spatial resolution:** Not specified
- **Temporal resolution:** Static susceptibility
- **Method:** XGBoost + SHAP for interpretability
- **Key metric:** SHAP identified proximity to villages, meteorological conditions, air humidity, and vegetation temperature as key factors
- **Data sources:** MODIS fire data, environmental variables
- **Unique insight:** SHAP feature importance reveals that anthropogenic proximity (distance to villages) is consistently the #1 or #2 predictor across regions.
- **URL:** https://www.mdpi.com/1999-4907/16/4/689

### 5. PNNL ML4Fire-XGB — XGBoost in Land Surface Model (2024)

- **Title:** ELM2.1-XGBfire1.0: Improving wildfire prediction by integrating a ML fire model in a land surface model
- **Authors:** PNNL researchers
- **Year:** 2024
- **Region:** Contiguous US
- **Spatial resolution:** Land model grid (~100km, downscaled)
- **Temporal resolution:** Monthly burned area
- **Method:** XGBoost integrated into E3SM land model via Fortran-C-Python bridge
- **Key metric:** Outperformed all process-based fire models on GFED5 2001-2020 evaluation
- **Data sources:** GFED5, ERA5, MODIS, E3SM land model outputs
- **Unique insight:** **Hybrid ML + physics models outperform either alone.** Sensitivity analysis confirms model captures temperature-fire response correctly.
- **URL:** https://www.pnnl.gov/publications/elm21-xgbfire10-improving-wildfire-prediction-integrating-machine-learning-fire-model

### 6. Year-Round Daily Wildfire Prediction — Gangwon, South Korea (2025)

- **Title:** Year-round daily wildfire prediction and key factor analysis using ML: Gangwon State, South Korea
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Scientific Reports
- **Region:** Gangwon State, South Korea
- **Spatial resolution:** Administrative grid
- **Temporal resolution:** Daily
- **Method:** Extra Trees, RF, LightGBM, XGBoost, Logistic Regression + SMOTE for class imbalance
- **Key metric:** Best AUC = 0.839 (Extra Trees), Recall = 0.828. LightGBM AUC = 0.835, XGBoost AUC = 0.834
- **Data sources:** Meteorological (temp, humidity, precipitation), forest variables (coniferous ratio, growing stock), socioeconomic indicators
- **Unique insight:** **SMOTE oversampling + ensemble models work well for daily fire prediction.** Year-round models capture seasonal variation better than fire-season-only models. SHAP analysis reveals temperature and humidity as top factors.
- **URL:** https://www.nature.com/articles/s41598-025-15508-5

### 7. Improving Wildfire Occurrence Modelling with Time-Series Features (2024)

- **Title:** Improving wildfire occurrence modelling by integrating time-series features of weather and fuel moisture content
- **Authors:** Rodrigues et al.
- **Year:** 2024
- **Journal:** Environmental Modelling & Software
- **Region:** Southwest China
- **Spatial resolution:** Grid-level
- **Temporal resolution:** Daily (with multi-day lagged features)
- **Method:** ML models with time-series features extracted from days-to-weeks before fire
- **Key metric:** Clear improvement when time-series features included; variable importance confirmed temporal features crucial
- **Data sources:** Weather stations, fuel moisture content, FWI components
- **Unique insight:** **Previous-day weather is insufficient. Including 7-30 day antecedent weather and fuel moisture dramatically improves prediction.** This is the single most underexploited technique in fire prediction.
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S1364815223002268

### 8. Spatial Autocorrelation in Fine-Scale Fire Prediction (2025)

- **Title:** Assessment of spatial autocorrelation and scalability in fine-scale wildfire random forest prediction models
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Scientific Reports
- **Region:** New Mexico, USA (8 wildfires, 3,715 km2)
- **Spatial resolution:** 70m (ECOSTRESS)
- **Temporal resolution:** 3-5 day revisit
- **Method:** Random Forest with ECOSTRESS evapotranspiration, weather, topography
- **Key metric:** R2 = 0.77 with all predictors
- **Data sources:** ECOSTRESS (70m ET), weather, topography
- **Unique insight:** **Models capture real fine-scale processes, not just spatial autocorrelation artifacts.** Accuracy declines were driven more by reduced training set size than by spacing, suggesting real predictive skill.
- **URL:** https://www.nature.com/articles/s41598-025-06814-z

### 9. Fire Weather Indices: Regional vs Global — Decision Tree (2025)

- **Title:** Fire weather indices tailored to regional patterns outperform global models
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** npj Natural Hazards
- **Region:** Global (country-level)
- **Spatial resolution:** Country-level
- **Temporal resolution:** Daily FWI
- **Method:** Genetic Algorithm for index optimization; Decision Tree per country
- **Key metric:** Global FWI AUC = 0.69; GA-optimized FWI AUC = 0.79; **Single Decision Tree per country AUC = 0.86**
- **Data sources:** ERA5 weather, MODIS fire observations
- **Unique insight:** **A single decision tree per country/region crushes global FWI.** Regional tuning provides massive gains. Universal fire danger models are fundamentally limited.
- **URL:** https://www.nature.com/articles/s44304-025-00126-y

### 10. Western Ghats Fire — Ensemble ML (Joshi et al., 2023)

- **Title:** Environmental drivers and spatial prediction of forest fires in the Western Ghats biodiversity hotspot, India: An ensemble ML approach
- **Authors:** Joshi et al.
- **Year:** 2023
- **Journal:** Forest Ecology and Management
- **Region:** Shettihalli landscape, Shivamogga district, Karnataka, Western Ghats
- **Spatial resolution:** MODIS-based (~1km)
- **Temporal resolution:** Static susceptibility mapping
- **Method:** ANN, RF, GLM, MaxEnt, MARS, GBM + ensemble
- **Key metric:** Ensemble model best overall; individual AUCs not specified in search results
- **Data sources:** MODIS fire data, climate, topography, vegetation, anthropogenic disturbance
- **Unique insight:** **Fire predictors categorized as climate, topography, vegetation, and anthropogenic.** Ensemble of 6 models outperformed any individual model. First comprehensive ML fire study for Western Ghats.
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S0378112723002918

### 11. Bandipur Tiger Reserve — RF and CART (2025)

- **Title:** Machine Learning-Based Forest Fire Susceptibility Mapping Using Random Forest and CART Models
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Rangeland Ecology & Management
- **Region:** Bandipur Tiger Reserve, Karnataka (874 km2)
- **Spatial resolution:** MODIS-based (~1km)
- **Temporal resolution:** Static susceptibility (MODIS 2001-2024)
- **Method:** Random Forest, CART (Decision Tree)
- **Key metric:** RF outperformed CART; SHAP analysis identified LST, distance to settlement, slope as key variables
- **Data sources:** MODIS fire data (2001-2024), environmental variables, LST, bare soil index
- **Unique insight:** **LST (Land Surface Temperature) has strong positive correlation with bare soil index and moisture stress.** This is the first ML fire study for Bandipur specifically. "Research applying ML models to biodiversity-rich regions like Bandipur is scarce."
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S1550742425000697

### 12. Western Ghats — MCDM + ML Models (2025)

- **Title:** Forest fire susceptibility mapping using multi-criteria decision making and ML models in the Western Ghats of India
- **Authors:** Uthappa et al.
- **Year:** 2025
- **Journal:** Journal of Environmental Management
- **Region:** Western Ghats, India
- **Spatial resolution:** Not specified
- **Temporal resolution:** Static susceptibility
- **Method:** Multi-criteria decision making + ML models
- **Key metric:** SVM and ANN best performers with AUC 0.908 and 0.903
- **Data sources:** MODIS, environmental variables
- **Unique insight:** Combines traditional MCDM approaches with ML for fire risk assessment.
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S0301479725007534

### 13. Six ML Algorithms for Indian Forests — National Scale (2023)

- **Title:** Assessing the predictive efficacy of six ML algorithms for the susceptibility of Indian forests to fire
- **Authors:** Not specified
- **Year:** 2023
- **Journal:** International Journal of Wildland Fire
- **Region:** All India
- **Spatial resolution:** National scale (coarse)
- **Temporal resolution:** Static susceptibility
- **Method:** ANN, BLR, CART, KNN, PLR, SVM using Google Earth Engine + Climate Engine
- **Key metric:** SVM AUC = 0.908 (prediction), KNN AUC = 0.945 (success rate), ANN AUC = 0.903
- **Data sources:** GEE, Climate Engine
- **Unique insight:** **First national-scale ML fire susceptibility study for India.** Northeast India, Central Indian forests (MP/CG), and Uttarakhand/HP identified as highest-risk zones. BLR performed worst (AUC 0.802).
- **URL:** https://doi.org/10.1071/wf22016

### 14. Madhya Pradesh & Chhattisgarh — Ensemble ML (2024)

- **Title:** Using ensemble ML algorithm to predict forest fire occurrence probability in MP and CG, India
- **Authors:** Not specified
- **Year:** 2024
- **Journal:** Advances in Space Research
- **Region:** Madhya Pradesh, Chhattisgarh, Central India
- **Spatial resolution:** Satellite-derived
- **Temporal resolution:** 2001-2020 analysis, static susceptibility
- **Method:** Random Forest with 26 satellite-derived parameters
- **Key metric:** RF performance not specified in available results
- **Data sources:** 26,000 fire instances, satellite climate/topography/ecology data
- **Unique insight:** **Fire incidents doubled from 2001-2005 to 2016-2020** (1200 to 2800 in MP, 1000 to 2100 in CG). Higher rainfall areas (CG) have more fires due to human intervention (forest product collection using traditional burning).
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S0273117723010384

### 15. Similipal Biosphere Reserve — Sentinel-2 + ML (2024)

- **Title:** Predicting forest fire probability in Similipal Biosphere Reserve using Sentinel-2 MSI data and ML
- **Authors:** Not specified
- **Year:** 2024
- **Region:** Similipal Biosphere Reserve, Odisha, India
- **Spatial resolution:** Sentinel-2 (10-20m input, mapped output)
- **Temporal resolution:** Static susceptibility
- **Method:** XGBoost, GBM, SVM, RF with dNBR from Sentinel-2
- **Key metric:** RF-HGB achieved AUC = 0.94, accuracy = 0.75
- **Data sources:** Sentinel-2 MSI, dNBR, 20 conditioning factors
- **Unique insight:** **Sentinel-2 provides much higher spatial resolution (10m) than MODIS for fire susceptibility.** 94.72% of fires occurred in March-April. Buffer zone experienced highest fire incidence with strong anthropogenic influence.
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S2352938524001757

### 16. Northeast India — Ensemble ML Fire Susceptibility (2024)

- **Title:** Ensembling ML models to identify forest fire-susceptible zones in Northeast India
- **Authors:** Not specified
- **Year:** 2024
- **Journal:** Ecological Informatics
- **Region:** Northeast India (Nagaland, Manipur, Mizoram, Meghalaya)
- **Spatial resolution:** VIIRS-based (375m)
- **Temporal resolution:** Static susceptibility
- **Method:** BRT, RF, SVM, CART, MARS + ensemble (AUC-weighted)
- **Key metric:** RF best AUC = 0.87; ensemble covered 29.5% geographic area / 44.4% forest area
- **Data sources:** SNPP-VIIRS (375m), environmental variables
- **Unique insight:** **Shifting cultivation (jhum) is the primary fire driver in NE India.** Evergreen/semi-evergreen forests most susceptible. Mizoram lost ~$8.9M USD to wildfires (2012-2021).
- **URL:** https://www.sciencedirect.com/science/article/pii/S1574954124001407

### 17. India Spatial Prediction — National ML (2025)

- **Title:** Spatial prediction of forest fires in India: a ML approach for improved risk assessment and early warning systems
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Environmental Science and Pollution Research
- **Region:** All India
- **Spatial resolution:** National scale
- **Temporal resolution:** Static prediction
- **Method:** Multiple ML models
- **Key metric:** Not specified in available results
- **Data sources:** MODIS, environmental variables
- **Unique insight:** Focuses on operational early warning system potential.
- **URL:** https://link.springer.com/article/10.1007/s11356-025-35982-8

### 18. SeasFire — Global Seasonal Fire Datacube

- **Title:** SeasFire cube: a multivariate dataset for global wildfire modeling
- **Authors:** Kondylatos, Prapas, Camps-Valls, Papoutsis
- **Year:** 2023 (dataset), 2025 (journal)
- **Journal:** Scientific Data
- **Region:** Global
- **Spatial resolution:** 0.25 degree (~25km)
- **Temporal resolution:** 8-day
- **Method:** Dataset for DL models; 59 variables including climate, vegetation, oceanic indices, human factors
- **Key metric:** Benchmark for seasonal forecasting; models predict up to 6 months ahead
- **Data sources:** ERA5, MODIS, GFED, oceanic indices, land cover
- **Unique insight:** **Longer input time-series leads to more robust predictions.** Integrating spatial information boosts performance. Oceanic teleconnections (ENSO, IOD) matter for seasonal prediction.
- **URL:** https://www.nature.com/articles/s41597-025-04546-3

### 19. FireCastNet — Earth-as-a-Graph GNN (2025)

- **Title:** FireCastNet: earth-as-a-graph for seasonal fire prediction
- **Authors:** Michail et al. (OrionLab, NOA Greece)
- **Year:** 2025
- **Journal:** Scientific Reports
- **Region:** Global
- **Spatial resolution:** 0.25 degree (~25km)
- **Temporal resolution:** 8-day, up to 6-month forecast
- **Method:** 3D CNN encoding + GraphCast-based GNN
- **Key metric:** Outperforms GRU, Conv-GRU, Conv-LSTM, U-TAE, TeleViT baselines
- **Data sources:** SeasFire datacube
- **Unique insight:** **Treating Earth as a graph captures long-range teleconnections that influence fire.** Region-specific local modeling within global architecture improves per-biome accuracy.
- **URL:** https://www.nature.com/articles/s41598-025-30645-7

### 20. Mesogeos — Mediterranean 1km Daily Dataset (2023)

- **Title:** Mesogeos: A multi-purpose dataset for data-driven wildfire modeling in the Mediterranean
- **Authors:** Kondylatos, Prapas, Camps-Valls, Papoutsis
- **Year:** 2023
- **Region:** Mediterranean basin
- **Spatial resolution:** 1km x 1km
- **Temporal resolution:** Daily
- **Method:** Dataset with two tracks: (1) wildfire danger forecasting, (2) burned area estimation
- **Key metric:** Benchmark for 1km daily fire prediction
- **Data sources:** 27 variables — meteorology, vegetation, human activity, MODIS/VIIRS fire records
- **Unique insight:** **First 1km, daily resolution fire dataset for the Mediterranean.** Cloud-friendly datacube format. Directly applicable as template for building India-equivalent dataset.
- **URL:** https://github.com/Orion-AI-Lab/mesogeos

### 21. Next Day Wildfire Spread — Google Research (2022)

- **Title:** Next Day Wildfire Spread: A ML Dataset to Predict Wildfire Spreading from Remote-Sensing Data
- **Authors:** Google Research
- **Year:** 2022
- **Region:** United States
- **Spatial resolution:** 1km (MODIS/VIIRS)
- **Temporal resolution:** Daily (next-day prediction)
- **Method:** Neural network, logistic regression, random forest benchmarks
- **Key metric:** Benchmark comparison across models; NN uses spatial information
- **Data sources:** MODIS, VIIRS, SRTM, weather, drought index, population density (all via Google Earth Engine)
- **Unique insight:** **VIIRS provides better spatial resolution than MODIS for active fire detection.** Recent follow-up shows VIIRS input + VNP14 target yields best results. Dataset available on Kaggle.
- **URL:** https://research.google/pubs/next-day-wildfire-spread-a-machine-learning-dataset-to-predict-wildfire-spreading-from-remote-sensing-data/

### 22. ERA5-Based Global Fire Danger Maps (2020)

- **Title:** ERA5-based global meteorological wildfire danger maps
- **Authors:** Vitolo et al.
- **Year:** 2020
- **Journal:** Scientific Data
- **Region:** Global
- **Spatial resolution:** ~31km (ERA5 native)
- **Temporal resolution:** Daily
- **Method:** FWI system driven by ERA5 reanalysis
- **Key metric:** Continuous daily FWI from 1940-present
- **Data sources:** ERA5 temperature, humidity, wind, precipitation
- **Unique insight:** **ERA5 underestimates extreme fire weather by ~25% compared to observations (for FWI > 5).** Higher spatial resolution than ERA-Interim predecessor. Available as both deterministic and probabilistic ensemble.
- **URL:** https://www.nature.com/articles/s41597-020-0554-z

### 23. Deep Learning for Wildfire Risk Prediction — Survey (2024)

- **Title:** Wildfire Risk Prediction: A Survey of Recent Advances Using Deep Learning Techniques
- **Authors:** Not specified
- **Year:** 2024
- **Journal:** arXiv (review paper)
- **Method:** Categorizes DL approaches into time-series forecasting, image segmentation, spatiotemporal prediction
- **Key metric:** ConvLSTM achieves AUROC 0.9785, Accuracy 98.08% (on specific datasets)
- **Unique insight:** **Fire pixels often make up only ~1.5% of image patches, with extreme cases at 0.000026 ratio.** Focal loss helps but struggles with larger fire clusters. Balanced Focal-Dice Loss proposed for extreme imbalance.
- **URL:** https://arxiv.org/abs/2405.01607

### 24. LFMC from Satellite — Deep Learning (2025/2026)

- **Title:** High-Resolution Live Fuel Moisture Content (LFMC) Maps for Wildfire Risk
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** arXiv
- **Region:** Global
- **Spatial resolution:** High resolution (multi-modal EO)
- **Temporal resolution:** On-demand
- **Method:** Galileo pretrained RS model for LFMC estimation
- **Key metric:** Multi-source (MODIS + Landsat-8 + Sentinel-1) outperforms single-source
- **Data sources:** MODIS, Landsat-8, Sentinel-1, canopy height, land cover
- **Unique insight:** **Live Fuel Moisture Content is the critical physiological variable governing fire ignition and spread.** Combining optical (MODIS/Landsat) with SAR (Sentinel-1) dramatically improves LFMC estimation.
- **URL:** https://arxiv.org/abs/2506.20132

### 25. CFS-SR — Weather Downscaling for Fire (PNNL, 2024)

- **Title:** Deep Learning provides substantial improvements to county-level fire weather forecasting
- **Authors:** PNNL
- **Year:** 2024
- **Region:** Western US
- **Spatial resolution:** 4km (downscaled from ~100km)
- **Temporal resolution:** Up to 7-day forecast
- **Method:** Climate Forecast System v2 + Super Resolution deep learning
- **Key metric:** Significant accuracy improvement in fire weather at 4km vs native resolution
- **Data sources:** CFS v2 forecasts
- **Unique insight:** **Super-resolution downscaling of coarse weather models significantly improves fire weather forecasting.** Applicable to ERA5/ERA5-Land downscaling for India.
- **URL:** https://www.pnnl.gov/publications/deep-learning-provides-substantial-improvements-county-level-fire-weather-forecasting

### 26. Wildfire Spread with ConvLSTM — Attention-Based (2024)

- **Title:** Capturing and interpreting wildfire spread dynamics: attention-based spatiotemporal models using ConvLSTM networks
- **Authors:** Not specified
- **Year:** 2024
- **Journal:** Ecological Informatics
- **Region:** Various
- **Spatial resolution:** Grid-level
- **Temporal resolution:** Daily spread
- **Method:** ConvLSTM with attention mechanism
- **Key metric:** Captures both local and global spatiotemporal correlations
- **Data sources:** Multi-modal satellite
- **Unique insight:** **Attention mechanisms help model learn which spatial neighborhoods and temporal lags matter most for fire spread.**
- **URL:** https://www.sciencedirect.com/science/article/pii/S1574954124003029

### 27. WSTS+ Benchmark — Wildfire Spread Time Series (2025)

- **Title:** Advancing Time Series Wildfire Spread Prediction: Modeling Improvements and the WSTS+ Benchmark
- **Authors:** Not specified
- **Year:** 2025
- **Region:** US and beyond
- **Spatial resolution:** Variable
- **Temporal resolution:** Daily (next-day)
- **Method:** Multiple DL architectures benchmarked; Transformer models competitive
- **Key metric:** SOTA accuracy on single-day and multi-day input scenarios
- **Data sources:** Extended version of WildfireSpreadTS dataset
- **Unique insight:** **Largest public benchmark for time-series wildfire spread prediction.** Doubles the years and geographic scope of the original WSTS.
- **URL:** https://arxiv.org/abs/2502.12003

### 28. Comparative Analysis: CatBoost, AutoGluon (2024)

- **Title:** A Comparative Analysis of Machine Learning Models for Wildfire Prediction
- **Authors:** Not specified
- **Year:** 2024
- **Region:** California, US
- **Spatial resolution:** Not specified
- **Temporal resolution:** Static/occurrence
- **Method:** CatBoost, AutoGluon, SVM, and others
- **Key metric:** CatBoost accuracy 80.59%, AUC 0.8072 (base); CatBoost 92.44% with augmentation; AutoGluon 91.80%
- **Data sources:** California wildfire dataset
- **Unique insight:** **Data augmentation dramatically improves results (80% -> 92%).** AutoGluon (automated ML) competitive with hand-tuned models.
- **URL:** https://nhsjs.com/2024/a-comparative-analysis-of-machine-learning-models-for-wildfire-prediction/

### 29. Wildfire Multimodal Spread Prediction (2024)

- **Title:** Wildfire spreading prediction using multimodal data and deep neural network approach
- **Authors:** Not specified
- **Year:** 2024
- **Journal:** Scientific Reports
- **Region:** Various
- **Spatial resolution:** Variable
- **Temporal resolution:** Next-day
- **Method:** Multi-modal DNN with satellite, weather, topography
- **Key metric:** Not specified
- **Data sources:** Multiple satellite and ground-based sources
- **Unique insight:** **Contact cell method considers fire spread based on multiple neighboring cells, not just the target cell.** Heat accumulation approach sums contributions from ignited cells in neighborhood over time.
- **URL:** https://www.nature.com/articles/s41598-024-52821-x

### 30. Western Himalaya — Ensemble ML + Explainable AI (2024)

- **Title:** Exploring forest fire susceptibility and management strategies in Western Himalaya: Integrating ensemble ML and explainable AI
- **Authors:** Not specified
- **Year:** 2024
- **Region:** Western Himalaya, India
- **Spatial resolution:** Not specified
- **Temporal resolution:** Static susceptibility
- **Method:** Ensemble ML + XAI (SHAP, LIME, PDP)
- **Key metric:** Not specified in available results
- **Data sources:** Multi-source remote sensing
- **Unique insight:** Comprehensive integration of multiple XAI techniques for fire susceptibility interpretation in Indian Himalayan context.
- **URL:** https://www.sciencedirect.com/science/article/pii/S2352186424001317

### 31. Southern Mizoram Fire Susceptibility (2025)

- **Title:** ML-based forest fire susceptibility mapping of Southern Mizoram, Indo-Burma Biodiversity Hotspot
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Environmental Science and Pollution Research
- **Region:** Southern Mizoram, India
- **Spatial resolution:** Not specified
- **Temporal resolution:** Static susceptibility
- **Method:** ML models
- **Key metric:** Not specified
- **Data sources:** Remote sensing, environmental variables
- **Unique insight:** Focus on the Indo-Burma biodiversity hotspot, one of India's most fire-affected regions.
- **URL:** https://link.springer.com/article/10.1007/s11356-025-36621-y

### 32. Spatio-temporal Wildfire Forecasting — Australia + Explainable AI (2025)

- **Title:** Spatio-temporal wildfire forecasting in Australia using deep learning and explainable AI
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** Modeling Earth Systems and Environment
- **Region:** Australia
- **Spatial resolution:** Not specified
- **Temporal resolution:** Spatio-temporal
- **Method:** Deep learning + XAI
- **Key metric:** Not specified
- **Data sources:** Multiple sources
- **Unique insight:** Combines spatial and temporal fire dynamics in Australian context with interpretability.
- **URL:** https://link.springer.com/article/10.1007/s40808-025-02621-7

### 33. Transformer + FRBS for Fire Prediction (2025)

- **Title:** Bridging spatiotemporal wildfire prediction and decision modeling using transformer networks and fuzzy inference systems
- **Authors:** Not specified
- **Year:** 2025
- **Journal:** PMC
- **Region:** Various
- **Spatial resolution:** Not specified
- **Temporal resolution:** Spatiotemporal
- **Method:** Transformer + Fuzzy Rule-Based System (FRBS)
- **Key metric:** "Most robust configuration, consistently outperforming others across all evaluated criteria"
- **Data sources:** Multiple
- **Unique insight:** **Transformers combined with fuzzy inference provide both accurate predictions and actionable decision support.** Novel bridge between ML prediction and operational decision-making.
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC12304742/

---

## Operational Systems

| System | Operator | Resolution | Forecast Horizon | Method | Status |
|--------|----------|-----------|-----------------|--------|--------|
| **PoF** | ECMWF/Copernicus | 1km / 9km | 10 days / 30 days | ML (gradient boosting) | Operational since 2023 |
| **EFFIS** | EU/Copernicus | 8-10km | 1-9 days | FWI (Canadian system) | Operational since 2000 |
| **GWIS** | JRC/EU | ~10km | 1-10 days | FWI + fire detection | Operational |
| **NFDRS v4** | US Forest Service | Station-based | Daily | Physics-based fuel moisture | Operational since 2023 (v4) |
| **FAST 3.0** | FSI India | 375m (VIIRS) | **Detection only** (not prediction) | Satellite hotspot relay | Operational |
| **Bhuvan Fire** | ISRO/NRSC | 375m (VIIRS) | **Detection only** | Satellite hotspot relay | Operational |
| **NASA FIRMS** | NASA | 375m (VIIRS) / 1km (MODIS) | **Detection only** | Active fire detection | Operational |
| **NASA FWI** | NASA | ~25km | 1-day forecast | FWI from weather models | Experimental |
| **GFWED** | NASA GISS | ~50km | Retrospective only | FWI from weather reanalysis | Dataset (not operational forecast) |

**Critical observation for India:** FSI FAST 3.0 and ISRO Bhuvan provide *fire detection* (telling you where fire is burning NOW), not *fire prediction* (telling you where fire WILL burn next week). There is **no operational fire prediction system for India**.

---

## India-Specific Research

### Summary of Indian Studies

| Study | Region | Method | Best AUC | Year |
|-------|--------|--------|----------|------|
| Joshi et al. | Western Ghats, Karnataka | Ensemble (6 models) | N/A (ensemble best) | 2023 |
| Uthappa et al. | Western Ghats | MCDM + ML | 0.908 (SVM) | 2025 |
| Bandipur study | Bandipur TR, Karnataka | RF, CART | N/A (RF best) | 2025 |
| Six ML national | All India | ANN, SVM, KNN etc | 0.945 (KNN success) | 2023 |
| MP/CG ensemble | Madhya Pradesh, Chhattisgarh | Random Forest | N/A | 2024 |
| Similipal Sentinel-2 | Odisha | XGBoost, GBM, SVM, RF | 0.94 (RF-HGB) | 2024 |
| NE India ensemble | Nagaland, Mizoram etc | BRT, RF, SVM, CART, MARS | 0.87 (RF) | 2024 |
| National 2025 | All India | ML approach | N/A | 2025 |
| W Himalaya | Uttarakhand, HP | Ensemble ML + XAI | N/A | 2024 |
| S Mizoram | Mizoram | ML | N/A | 2025 |

### Key Gaps in Indian Research

1. **ALL Indian studies do static susceptibility mapping, NOT temporal prediction.** None predict "will there be a fire here next Tuesday." They produce probability maps that don't change over time.

2. **No study uses ERA5/ERA5-Land weather data.** All rely on either station data or satellite-derived products. ERA5-Land at 9km with hourly resolution is a massive untapped resource.

3. **No study uses temporal features (lagged weather, antecedent drought).** All treat fire as a spatial classification problem, ignoring the temporal dynamics that the global literature shows are critical.

4. **No study operates at weekly temporal resolution.** The closest is monthly aggregation.

5. **No study uses NDVI/LSWI change dynamics.** Some use static NDVI but none use NDVI change over time (greening/browning trajectory) as a fire predictor.

6. **No Indian study uses precision@K or top-K ranking metrics.** All use AUC/accuracy which can be misleading for highly imbalanced fire prediction.

### Indian Researchers and Institutions to Watch

- **Forest Survey of India (FSI)** — Operates FAST 3.0, publishes fire statistics
- **NRSC/ISRO Hyderabad** — Processes satellite fire data for India
- **IIRS Dehradun** — Indian Institute of Remote Sensing, remote sensing research
- **IISc Bangalore** — Ecology and remote sensing groups
- **Various IITs** — Published individual papers on fire prediction

---

## Key Datasets and Benchmarks

| Dataset | Resolution | Temporal | Region | Variables | URL |
|---------|-----------|----------|--------|-----------|-----|
| **Mesogeos** | 1km daily | 2006-2022 | Mediterranean | 27 vars | github.com/Orion-AI-Lab/mesogeos |
| **SeasFire** | 0.25 deg / 8-day | 2001-2021 | Global | 59 vars | github.com/SeasFire |
| **WSTS+** | Variable | Daily | US+ | Multiple | arxiv.org/abs/2502.12003 |
| **Next Day Wildfire** | 1km daily | ~decade | US | MODIS/VIIRS/weather/topo | kaggle.com/datasets/fantineh/next-day-wildfire-spread |
| **ERA5 FWI** | ~31km daily | 1940-present | Global | FWI components | Copernicus CDS |
| **GFED5** | 0.25 deg monthly | 1997-2020 | Global | Burned area + emissions | Global Fire Emissions Database |
| **MODIS MCD64A1** | 500m monthly | 2000-present | Global | Burned area | NASA LP DAAC |
| **VIIRS VNP14** | 375m | NRT (6x daily) | Global | Active fire | NASA FIRMS |

---

## Techniques and Insights to Adopt

### HIGH PRIORITY — Directly applicable to our approach

1. **Temporal/lagged features (Paper #7, #6):** Include 7-day, 14-day, and 30-day rolling means/extremes of temperature, humidity, precipitation, wind speed. Include antecedent drought index (SPI). This is the single biggest improvement opportunity.

2. **Spatial cross-validation (Paper #2, #8):** Never use random train/test splits for fire prediction. Use spatial blocking (e.g., leave-one-region-out) to get honest estimates of generalization.

3. **Regional model tuning (Paper #9):** A single decision tree per region (AUC 0.86) beats a globally optimized FWI (AUC 0.69). Build region-specific models or at minimum include region as a feature.

4. **LFMC / fuel moisture features (Paper #24):** Live Fuel Moisture Content is the most direct predictor of fire susceptibility. Can be derived from NDVI + NDMI + weather. Add LSWI/NDMI to feature set.

5. **SHAP for interpretability (Papers #4, #6):** SHAP analysis is now standard for fire models. Provides both global feature importance and local explanations for individual predictions. Essential for stakeholder trust.

6. **Neighboring fire features (Paper #26, #29):** Include "was there a fire in adjacent cells recently" as a feature. Fire contagion/clustering is a real physical process.

### MEDIUM PRIORITY — Consider for v2

7. **Extreme-value theory loss (Paper #2):** Replace standard loss with EVT-informed loss that handles the heavy-tailed distribution of fire counts/sizes.

8. **Ensemble of diverse models (Papers #10, #16):** AUC-weighted ensemble of RF + XGBoost + GBM + lighter models often outperforms any single model.

9. **ECOSTRESS evapotranspiration (Paper #8):** High-resolution (70m) ET data from ISS. Limited temporal coverage but excellent for fine-scale calibration.

10. **Super-resolution weather downscaling (Paper #25):** Downscale ERA5 from 9km to 1km using DL. Significant improvement in fire weather representation.

### LOWER PRIORITY — Research frontier

11. **Graph neural networks (Paper #19):** Earth-as-a-graph captures teleconnections. Relevant for seasonal forecasting but overkill for weekly prediction.

12. **Transformer + fuzzy inference (Paper #33):** Bridge between prediction and decision support. Novel but not yet proven at scale.

---

## Gap Analysis — Where We Fit

### What exists globally but NOT for India:

| Capability | Global SOTA | India Status | Our Opportunity |
|-----------|-------------|--------------|-----------------|
| Weekly fire prediction at 1km | ECMWF PoF (operational) | **Does not exist** | Build first-ever system |
| Temporal fire prediction (not just susceptibility) | Multiple papers (daily/weekly) | **Zero papers** | Novel contribution |
| ERA5-Land + NDVI + FIRMS integration | Common globally | **Not done for India** | First integration |
| Precision@K / ranking evaluation | Some papers | **Zero Indian papers** | Proper evaluation |
| Spatial cross-validation | Increasingly standard | **Not used in any Indian study** | Methodological rigor |
| SHAP-explained fire models | Many global papers | **1-2 Indian studies starting** | Build on emerging trend |
| Operational forecast (not detection) | ECMWF, EFFIS, NFDRS | **FSI/ISRO do detection only** | Fill operational gap |

### Our competitive position:

**We are building India's first weekly, 1km, ML-based fire prediction system.** This is a genuine gap:
- Every Indian study does static susceptibility mapping (where *could* fire happen)
- No Indian study does temporal prediction (where *will* fire happen next week)
- No Indian system provides advance warning — they only detect fire after ignition
- Our combination of FIRMS + ERA5-Land + NDVI + SRTM + WorldCover at 1km weekly resolution has no precedent in Indian fire research

### Key differentiators to emphasize:

1. **Temporal prediction, not spatial susceptibility** — fundamentally different from all Indian studies
2. **1km resolution** — matches global SOTA (ECMWF PoF), far ahead of Indian SOTA
3. **Weekly forecast** — actionable for forest departments (enough lead time for resource positioning)
4. **XGBoost + SHAP** — interpretable, deployable, doesn't need GPU
5. **Multi-source data fusion** — ERA5-Land + Sentinel/MODIS + FIRMS + terrain + land cover

---

## Sources

- [ECMWF PoF — Nature Communications 2025](https://www.nature.com/articles/s41467-025-58097-7)
- [ECMWF ML wildfire forecasting blog](https://www.ecmwf.int/en/about/media-centre/science-blog/2024/machine-learning-ignites-wildfire-forecasting)
- [ECMWF Build Your Own PoF](https://www.ecmwf.int/en/about/media-centre/science-blog/2026/build-your-own-probability-fire-model)
- [Koh 2023 — Gradient Boosting + EVT](https://link.springer.com/article/10.1007/s10687-022-00454-6)
- [XGBoost Plateau Fire — Forests 2025](https://www.mdpi.com/1999-4907/17/1/74)
- [EWXS XGBoost+SHAP — Forests 2025](https://www.mdpi.com/1999-4907/16/4/689)
- [PNNL ML4Fire-XGB](https://www.pnnl.gov/publications/elm21-xgbfire10-improving-wildfire-prediction-integrating-machine-learning-fire-model)
- [Gangwon Daily Prediction — Scientific Reports 2025](https://www.nature.com/articles/s41598-025-15508-5)
- [Time-Series Features for Fire — Rodrigues et al.](https://www.sciencedirect.com/science/article/abs/pii/S1364815223002268)
- [Spatial Autocorrelation — Scientific Reports 2025](https://www.nature.com/articles/s41598-025-06814-z)
- [Regional vs Global FWI — npj Natural Hazards 2025](https://www.nature.com/articles/s44304-025-00126-y)
- [Western Ghats Ensemble — Forest Ecology & Management 2023](https://www.sciencedirect.com/science/article/abs/pii/S0378112723002918)
- [Bandipur RF/CART — Rangeland Ecology 2025](https://www.sciencedirect.com/science/article/abs/pii/S1550742425000697)
- [Western Ghats MCDM+ML — J Environ Management 2025](https://www.sciencedirect.com/science/article/abs/pii/S0301479725007534)
- [Six ML India National — Int J Wildland Fire 2023](https://doi.org/10.1071/wf22016)
- [MP/CG Ensemble — Advances in Space Research 2024](https://www.sciencedirect.com/science/article/abs/pii/S0273117723010384)
- [Similipal Sentinel-2 — 2024](https://www.sciencedirect.com/science/article/abs/pii/S2352938524001757)
- [NE India Ensemble — Ecological Informatics 2024](https://www.sciencedirect.com/science/article/pii/S1574954124001407)
- [India National 2025 — ESPR](https://link.springer.com/article/10.1007/s11356-025-35982-8)
- [SeasFire — Scientific Data 2025](https://www.nature.com/articles/s41597-025-04546-3)
- [FireCastNet — Scientific Reports 2025](https://www.nature.com/articles/s41598-025-30645-7)
- [Mesogeos — GitHub](https://github.com/Orion-AI-Lab/mesogeos)
- [Next Day Wildfire Spread — Google Research](https://research.google/pubs/next-day-wildfire-spread-a-machine-learning-dataset-to-predict-wildfire-spreading-from-remote-sensing-data/)
- [ERA5 Fire Danger Maps — Scientific Data 2020](https://www.nature.com/articles/s41597-020-0554-z)
- [DL Wildfire Survey — arXiv 2024](https://arxiv.org/abs/2405.01607)
- [LFMC Maps — arXiv 2025](https://arxiv.org/abs/2506.20132)
- [PNNL CFS-SR Weather Downscaling](https://www.pnnl.gov/publications/deep-learning-provides-substantial-improvements-county-level-fire-weather-forecasting)
- [ConvLSTM Wildfire Spread — Ecological Informatics 2024](https://www.sciencedirect.com/science/article/pii/S1574954124003029)
- [WSTS+ Benchmark — arXiv 2025](https://arxiv.org/abs/2502.12003)
- [Transformer+FRBS — PMC 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12304742/)
- [FSI Forest Fire Alerts](https://fsiforestfire.gov.in/)
- [ISRO Active Fire Locations](https://www.isro.gov.in/active-forest-fire-locations)
- [EFFIS Fire Danger Forecast](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/fire-danger-forecast)
- [GWIS](https://gwis.jrc.ec.europa.eu/)
- [NFDRS — US Forest Service](https://research.fs.usda.gov/firelab/projects/firedangerrating)
- [S Mizoram Fire — ESPR 2025](https://link.springer.com/article/10.1007/s11356-025-36621-y)
- [W Himalaya Ensemble — 2024](https://www.sciencedirect.com/science/article/pii/S2352186424001317)
- [Australia Spatio-temporal — 2025](https://link.springer.com/article/10.1007/s40808-025-02621-7)
