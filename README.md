# Hidden urban pond loss in Rajshahi, Bangladesh, 2000 to 2048

Data and code for the manuscript "Hidden urban pond loss in Rajshahi, Bangladesh, 2000 to 2048: sample-based estimates from free high-resolution imagery and selection of a suitable cellular automata model".

Authors: Saad Mustakim Mayaz, MD Ubaidullah, Talha Tanim Kabir, Md Mahfujur Rahman, Muhaiminul Islam and Md. Arshadul Islam (Department of Urban and Regional Planning, Rajshahi University of Engineering & Technology; Muhaiminul Islam also at Iowa State University).

Contact: Muhaiminul Islam, muhaiminul@urp.ruet.ac.bd

## What the study does

The study maps land cover in Rajshahi City Corporation (RCC) for 2000, 2014 and 2024 from pan-sharpened Landsat (15 m) and Sentinel-2 (10 m) imagery, checks the maps against a stratified sample of 430 points interpreted on 0.5 m WorldView-2 imagery, and estimates area-adjusted pond change with 95% confidence intervals. It then compares four cellular automata models (artificial neural network, Random Forest, logistic regression and gradient boosting) in an independent validation against 2024 and projects land cover to 2034 and 2048 under business as usual and pond protection scenarios.

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | Processing scripts, numbered in the order they were run |
| `gee/` | Inputs exported from Google Earth Engine: dry-season image composites, Random Forest classifications, automatic training labels, DEM, JRC water occurrence, GAIA, WorldPop |
| `data/` | RCC boundary and wards, OpenStreetMap roads |
| `ref/` | Reference sample: point locations, strata, pixel counts per stratum and the interpreted reference labels |
| `maps/` | Final land cover maps, 2024 validation simulations, 2034 and 2048 projections for each model and scenario, and the model agreement map for pond loss |
| `res/` | Result tables: accuracy and area-adjusted estimates, change, transitions, pond patches, drivers, model validation and projected areas |
| `figs/` | Figures 1 to 8 and Supplementary Figures S2 and S3 |

## Main files

- `ref/reference_points_labelled.csv`: the 430 reference points. `stratum` is the sampling stratum (1 persistent water, 2 water to built-up, 3 water to other land, 4 new water, 5 persistent built-up, 6 persistent other land, 7 other changes); `ref2000`, `ref2014` and `ref2024` are the interpreted reference classes (W water, B built-up, V vegetation, S bare soil); `lon` and `lat` are WGS 84 coordinates; `x` and `y` are UTM zone 45N coordinates.
- `ref/strata_counts.json`: number of 15 m pixels in each stratum, used as stratum weights.
- `res/accuracy_area_adjusted.csv`: user's, producer's and overall accuracy with standard errors, mapped area and area-adjusted area with 95% confidence intervals.
- `res/change_area_adjusted.csv`: area-adjusted pond and river water change.
- `res/model_validation_all.csv` and `res/model_comparison.csv`: figure of merit, Kappa, quantity and allocation disagreement and AUC for each model.
- `maps/lulc2048_BAU_RF.tif` and similar: projected land cover by year, scenario (BAU or WaterProtection) and model.
- `maps/pondloss2048_model_agreement.tif`: number of models (0 to 4) that project the loss of each 2024 pond cell by 2048.

## Raster conventions

All rasters are GeoTIFF in WGS 84 / UTM zone 45N (EPSG:32645) on a 15 m grid unless the file name says 10 m.

- `maps/lulc*.tif` and `maps/sim2024_*.tif`: 0 water, 1 built-up, 2 vegetation, 3 bare soil, 255 outside RCC.
- `gee/cls*.tif`: 1 water, 2 built-up, 3 and 4 vegetation, 5 bare soil.
- `res/riverzone.npy`: the Padma River zone (largest JRC water body buffered by 60 m), excluded from pond figures.

## Reproducing the results

```
pip install -r requirements.txt
python scripts/06_accuracy_area_estimation.py
python scripts/07_change_drivers_ca_models.py
python scripts/08_figures.py
```

`06_accuracy_area_estimation.py` reproduces `res/accuracy_area_adjusted.csv` from the reference sample and the classified maps. `07_change_drivers_ca_models.py` builds the final maps, change statistics, driver analysis, the four cellular automata models, their validation and the projections. Scripts 01 to 05 document how the inputs in `gee/`, `ref/` and `data/` were produced; script 01 needs a Google Earth Engine account (set your own project name in the script). Run every script from the repository root.

The 0.5 m WorldView-2 image chips used for interpretation came from Esri World Imagery Wayback (releases 10 and 3692) and are not redistributed here; script 04 lists the releases.

## Data sources

Landsat 7, 8 and 9 Collection 2 Level 2 (USGS); Sentinel-2 surface reflectance with Cloud Score+ (Copernicus); JRC Global Surface Water; GAIA impervious area; ESA WorldCover; Copernicus DEM GLO-30; WorldPop; OpenStreetMap; Esri World Imagery Wayback.

## Licence

Code is released under the MIT License and the data and figures under CC BY 4.0. Third-party data keep their own terms; see `LICENSE`.
