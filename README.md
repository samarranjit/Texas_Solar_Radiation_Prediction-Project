# Estimating Daily Solar Radiation Across Texas

CS 4347 machine-learning project by **Samar Ranjit** and **Amul Poudel**.

## Project overview

This project estimates daily surface shortwave radiation across Texas from routinely available weather variables and solar geometry. It compares Ridge Regression, Random Forest, XGBoost, and a neural network using four evaluation strategies: a random pixel-day split, a chronological holdout, leave-one-year-out testing, and an unseen-location test.

The reference target is ERA5 `shortwave_radiation_sum` obtained through the Open-Meteo Historical Weather API. The reported accuracy therefore measures agreement with ERA5 rather than with independent ground measurements.

## Dataset

- **Source:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), using the ERA5 model
- **Period:** January 1, 2020 through December 31, 2024
- **Texas observations:** 1,911,042 location-days
- **Spatial coverage:** 1,046 grid locations inside the Texas boundary
- **Temporal coverage:** 1,827 days, with exactly 1,046 observations per day
- **Size:** approximately 24.8 million numeric values
- **Data quality:** no missing values or duplicate location-date records in the organized Texas dataset

The rectangular download surrounding Texas was divided into four regions because of API constraints. Monthly regional files were merged, identical overlap records were removed, and grid centers outside Texas were excluded using the [2024 U.S. Census Bureau state boundary](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html).

### Target

`shortwave_radiation_sum` — daily surface shortwave radiation in MJ/m²/day.

### Final predictors

1. Mean temperature at 2 m
2. Daily temperature range
3. Mean cloud cover
4. Mean relative humidity at 2 m
5. Mean surface pressure
6. Extraterrestrial radiation

Extraterrestrial radiation was calculated from latitude and day of year using the FAO-56 equations. Sunshine duration was excluded from the final models because Open-Meteo derives it from modeled irradiance, which would provide target-related information.

## Modeling and evaluation

- **Untuned baselines:** Ordinary Linear Regression, Random Forest, XGBoost, and a one-hidden-layer neural network
- **Improved models:** Ridge Regression, tuned Random Forest, tuned XGBoost, and a tuned PyTorch neural network
- **Hyperparameter tuning:** Optuna using sampled training and validation rows only
- **Feature selection:** correlation analysis and validation-set feature ablation
- **Metrics:** MAE, RMSE, and R²

The evaluation tests were:

1. **Random 60/20/20 split:** interpolation within the same overall period
2. **Chronological split:** train on 2020–2022, validate on 2023, and test on 2024
3. **Leave-one-year-out:** hold out each year once to measure year-to-year robustness
4. **Unseen locations:** hold out complete 1° × 1° spatial blocks and test those locations in 2024

## Main results

| Evaluation | Best model | RMSE (MJ/m²/day) | R² |
| --- | --- | ---: | ---: |
| Random split | XGBoost | 1.454 | 0.957 |
| Chronological 2024 | XGBoost | 2.253 | 0.892 |
| LOYO mean | XGBoost | 2.296 | 0.892 |
| Unseen locations | Neural Network | 2.214 | 0.899 |

The three nonlinear models performed almost identically on unseen years and locations. Extraterrestrial radiation and cloud cover were the most important predictors. The substantially better random-split result shows that random row splitting is optimistic for spatial-temporal data.

## Project files

- [Final project report](Texas_Solar_Radiation_Estimation_Project_Report.md)
- [Final report PDF](Texas_Solar_Radiation_Estimation_Project_Report.pdf)
- [Complete code notebook](Texas_Solar_Radiation_Estimation_Code_v2.ipynb)
- [Project presentation](ProjectPresentation.pptx)
- [GitHub repository](https://github.com/samarranjit/Texas_Solar_Radiation_Prediction-Project)

Supporting data, saved results, and figures are stored in the parent project folders:

```text
Project/
├── data/
│   ├── texas_region_2020_2024.csv
│   ├── texas_boundary/
│   ├── models_final/
│   └── models_nn/
├── image/
│   ├── eda/
│   ├── models_final/
│   └── models_nn/
└── Final Report/
    ├── README.md
    ├── Texas_Solar_Radiation_Estimation_Code_v2.ipynb
    ├── Texas_Solar_Radiation_Estimation_Project_Report.md
    ├── Texas_Solar_Radiation_Estimation_Project_Report.pdf
    └── ProjectPresentation.pptx
```

## Environment

The project uses Python 3.11 and the following main packages:

- pandas and NumPy
- GeoPandas
- Matplotlib and Seaborn
- scikit-learn
- XGBoost
- Optuna
- PyTorch
- openmeteo-requests, requests-cache, and retry-requests
- Jupyter

One possible installation command is:

```bash
python -m venv .venv
source .venv/bin/activate
pip install jupyter pandas numpy geopandas matplotlib seaborn scikit-learn xgboost optuna torch openmeteo-requests requests-cache retry-requests
```

## Using the notebook

Open `Texas_Solar_Radiation_Estimation_Code_v2.ipynb` from either the project directory or the `Final Report` directory. The notebook handles both working-directory locations.

The submitted notebook already contains the outputs used in the report. **Do not use Run All unless the complete data download and model training need to be reproduced.** The download section makes many API requests, and the Optuna and final-training sections are computationally expensive. If the dataset and saved result files are already present, review the preserved outputs or run only the required section.

The first download cells are intentionally unexecuted in the submitted notebook because the complete dataset had already been downloaded. Some execution numbers are nonsequential because the final notebook combines preserved outputs from the completed analysis and model-training notebooks.

## Limitations and future work

- The target and predictors come from ERA5, so validation against independent Texas ground stations is still needed.
- Additional predictors containing new atmospheric information, such as aerosol optical depth or precipitable water, may reduce the remaining error.
- Random splitting is optimistic for this spatial-temporal dataset; the chronological and unseen-location results are more realistic.

## Team contributions

- **Samar Ranjit:** Open-Meteo download workflow, derived variables, classical model development, Optuna tuning, evaluation experiments, result generation, and report support
- **Amul Poudel:** data merging and quality checks, Texas boundary filtering, EDA, baseline analysis, neural-network development and testing, and report support

## Submission note

Each team member must upload the final report PDF, complete code notebook, presentation, and required support files individually to Canvas.
