# Estimating Daily Solar Radiation Across Texas

**CS 4347 Project Report**
**Team Members:** Samar Ranjit and Amul Poudel
**Code repository:** https://github.com/samarranjit/Texas_Solar_Radiation_Prediction-Project

## 1. Abstract

Accurate radiation estimates are useful for solar-energy planning and environmental analysis, particularly where long-term ground measurements are unavailable. Our study aims to estimate daily surface solar radiation across Texas from routinely recorded weather variables and solar geometry, using machine learning models and ERA5 data obtained through Open-Meteo. We collected and processed daily observations from 1,046 grid locations across Texas for 2020–2024. We compared Ridge Regression, Random Forest, XGBoost, and a neural network using random, chronological, leave-one-year-out, and unseen-location tests, Optuna hyperparameter tuning, and ablation-based feature selection. Sunshine duration was excluded because it is derived from the modeled radiation. On the 2024 test, XGBoost achieved an R² of 0.892 and RMSE of 2.253 MJ/m²/day. Random Forest and the neural network performed almost identically, and across the five leave-one-year-out tests XGBoost had the lowest mean RMSE (2.296 ± 0.067 MJ/m²/day). Accuracy was unchanged at locations excluded from training (RMSE 2.219). Feature analysis identified extraterrestrial radiation and cloud cover as the most important predictors.

## 2. Problem Statement and Literature Review

Surface solar radiation is measured by pyranometers, which are far less common than instruments for temperature, humidity, pressure, and cloud cover. Our task is to estimate daily surface radiation from these routinely recorded weather variables and solar geometry, for days and locations where radiation itself is not available.

Because Texas ground stations do not provide a complete multi-year radiation record, ERA5 reanalysis radiation (Hersbach et al., 2020) serves as a spatially complete reference target. The results therefore measure agreement with ERA5 rather than with ground measurements. Linear (Ridge) Regression, Random Forest, XGBoost, and a neural network are compared on held-out years and on held-out locations.

Song, Cao, and Yang (2024) compared Random Forest, XGBoost, LightGBM, and CatBoost using observations from 50 sites across five climate zones in China. Their candidate variables included sunshine duration, mean, maximum, and minimum temperature, air pressure, relative humidity, cloud cover, extraterrestrial radiation, and maximum possible sunshine duration. XGBoost performed best overall, and SHAP analysis identified sunshine duration as an important predictor. The authors also found that extraterrestrial radiation and maximum possible sunshine duration provided overlapping information. Their study motivated our selection of weather and solar predictors, comparison of linear and tree-based models, and use of multiple evaluation strategies.

Our study differs in two important ways. First, it uses ERA5 gridded data rather than ground-station observations. Second, Open-Meteo sunshine duration is calculated from modeled irradiance (Open-Meteo, 2026), while the paper used independently observed sunshine duration. We therefore exclude sunshine duration from our models (Section 3.5) and only show its effect in a separate comparison (Section 5.7). Besides, the paper only compares classical machine learning approaches whereas we have tried to compare those approaches against newer approaches using neural networks.

## 3. Dataset Exploration

### 3.1 Data source and collection

Daily data were downloaded from the Open-Meteo Historical Weather API (Open-Meteo, 2026) with the ERA5 reanalysis (Hersbach et al., 2020) selected as the data model. The rectangular area surrounding Texas was divided into Northwest, Northeast, Southwest, and Southeast download regions due to API constraints on the downloading of data on free tier. Data were requested one month at a time from January 2020 through December 2024. The regional files were merged with Python scripts, identical overlapping records were removed, and complete daily coverage was verified.

The full rectangular download contains 4,260,564 rows from 2,332 grid locations. A 2024 U.S. Census Bureau state-boundary shapefile (U.S. Census Bureau, 2024) was used to retain only grid centers inside Texas. The final Texas dataset contains:

- 1,911,042 location-day observations
- 1,046 Texas grid locations
- 1,827 days from January 1, 2020 through December 31, 2024
- Exactly 1,046 observations per day
- No missing values or duplicate location-date records remained after data organization

The final Texas dataset contains approximately 24.8 million numeric values (1,911,042 observations × 13 numeric variables), exceeding the course requirement of 10 million values.

### 3.2 Variables


| Variable                     | Description                                               |
| ------------------------------ | ----------------------------------------------------------- |
| `date`                       | Observation date                                          |
| `latitude`, `longitude`      | Grid-center coordinates                                   |
| `temperature_2m_mean`        | Daily mean air temperature at 2 m                         |
| `temperature_2m_max`         | Daily maximum air temperature at 2 m                      |
| `temperature_2m_min`         | Daily minimum air temperature at 2 m                      |
| `cloud_cover_mean`           | Daily mean cloud cover (%)                                |
| `relative_humidity_2m_mean`  | Daily mean relative humidity at 2 m (%)                   |
| `surface_pressure_mean`      | Daily mean surface pressure (hPa)                         |
| `sunshine_duration`          | Daily sunshine duration (seconds)                         |
| `sunshine_hours`             | Sunshine duration converted to hours                      |
| `shortwave_radiation_sum`    | Daily surface shortwave radiation target (MJ/m²/day)     |
| `extraterrestrial_radiation` | Daily radiation at the top of the atmosphere (MJ/m²/day) |
| `maximum_sunshine_hours`     | Maximum possible daylight duration (hours/day)            |

### 3.3 Data Preprocessing

Extraterrestrial radiation and maximum possible sunshine duration were calculated from latitude and day of year using the FAO-56 equations (Allen et al., 1998). Sunshine duration was converted from seconds to hours. Sunshine duration was excluded from all model inputs because of potential information leakage (Section 3.5). The remaining candidate predictors were the three temperature variables, cloud cover, relative humidity, surface pressure, extraterrestrial radiation, and maximum possible sunshine duration. The feature ablation in Section 4.5 reduced these to six final predictors: mean temperature, daily temperature range, cloud cover, relative humidity, surface pressure, and extraterrestrial radiation.

We also created the following variables from the downloaded data:

**Extraterrestrial radiation (`extraterrestrial_radiation`).** This represents daily solar radiation reaching the top of the atmosphere, expressed in MJ/m²/day. We calculated it using latitude and day of year following the FAO-56 method (Allen et al., 1998, Chapter 3, Equations 21–25):

$$
R_a = \frac{24 \times 60}{\pi}G_{sc}d_r
\left[\omega_s\sin(\phi)\sin(\delta)
+\cos(\phi)\cos(\delta)\sin(\omega_s)\right]

$$

The intermediate quantities were calculated as:

$$
d_r = 1 + 0.033\cos\left(\frac{2\pi J}{365}\right)

$$

$$
\delta = 0.409\sin\left(\frac{2\pi J}{365}-1.39\right)

$$

$$
\omega_s = \arccos\left(-\tan(\phi)\tan(\delta)\right)

$$

Here, $J$ is the day of year, $\phi$ is latitude converted to radians, $d_r$ is the inverse relative Earth–Sun distance factor, $\delta$ is solar declination, and $\omega_s$ is the sunset hour angle. The solar constant is $G_{sc}=0.0820$ MJ/m²/min. All angular calculations use radians. The implementation uses 365 in these expressions for all years and clips the argument of $\arccos$ to the interval $[-1,1]$ for numerical stability.

**Maximum sunshine hours (`maximum_sunshine_hours`).** This represents the maximum possible daylight duration for a location and day, calculated from the sunset hour angle (Allen et al., 1998, Chapter 3, Equation 34):

$$
N = \frac{24}{\pi}\omega_s

$$

**Sunshine hours (`sunshine_hours`).** The downloaded sunshine duration was converted from seconds to hours:

$$
\text{sunshine\_hours} = \frac{\text{sunshine\_duration}}{3600}

$$

**Daily temperature range (`temperature_range`).** This engineered feature is the difference between the daily maximum and minimum temperature. Clear days usually heat up more during the day and cool more at night, so a large range indicates high radiation.

$$
T_{range} = T_{max} - T_{min}

$$

The original sunshine duration and its converted version contain the same information. Both are kept in the exploratory analysis but excluded from the models, as explained in Section 3.5.

### 3.4 Data quality and descriptive results

No rows failed the physical-validity checks for nonfinite values, temperature ordering, cloud and humidity percentages, pressure, radiation, sunshine duration, or daylight duration. The target radiation variable has mean 18.50 MJ/m²/day, standard deviation 7.01, and range 0.68-33.29 MJ/m²/day.

A conservative monthly 3 x IQR rule fitted on 2020 flagged 122,611 rows (6.42%), mainly because of unusually low sunshine duration. These records can represent genuine cloudy or severe-weather conditions. They were reviewed during EDA but retained for model training and testing so that difficult real observations were not removed from the evaluation.

![Daily solar radiation across the Texas grid](../image/eda/texas_radiation_map.png)

*Figure 1. Daily surface shortwave radiation across Texas on June 21, 2024.*

![Texas mean daily solar radiation](../image/eda/texas_daily_radiation.png)

*Figure 2. Texas-wide mean daily surface shortwave radiation from 2020 through 2024.*

The statewide series shows the expected seasonal cycle, with higher radiation during spring and summer and lower radiation during winter. Because every date contains the same 1,046 locations, the changes are not caused by varying spatial coverage.

![Variable distributions](../image/eda/variable_distributions.png)

*Figure 3. Distributions of the weather, solar, and target variables.*

![Outlier review](../image/eda/outliers_before.png)

*Figure 4. Variable ranges before any optional EDA outlier removal.*

### 3.5 Correlation findings

Sunshine hours has the strongest Pearson correlation with surface radiation (r = 0.884). Extraterrestrial radiation (r = 0.722), maximum possible sunshine duration (r = 0.726), and maximum temperature (r = 0.667) also have strong positive relationships. Cloud cover (r = -0.520) and relative humidity (r = -0.478) have the strongest negative relationships.

![Correlation matrix](../image/eda/correlation_matrix.png)

*Figure 5. Pearson correlations among the candidate predictors and target after physical-validity checks.*

The three temperature variables are highly correlated with one another (r = 0.88-0.97), and extraterrestrial radiation is strongly related to maximum possible sunshine duration. These relationships motivated the completed feature-ablation experiment (Section 4.5), which tested whether the correlated temperature variables could be reduced, and the use of regularization for the tuned linear model.

**Sunshine duration and information leakage.** Sunshine duration has the strongest correlation with surface radiation (r = 0.884), so we examined how this variable is produced. Open-Meteo does not measure sunshine duration. Its documentation states that "the number of seconds of sunshine per day is determined by calculating direct normalized irradiance exceeding 120 W/m², following the WMO definition" (Open-Meteo, 2026). In the Historical Weather API this irradiance comes from the ERA5 reanalysis model (Hersbach et al., 2020), the same model that produces our target, `shortwave_radiation_sum`. We therefore conclude that using sunshine duration as a predictor would give the models information derived from the modeled radiation itself, a form of information leakage, and the variable would not be available in practice wherever surface radiation is unknown. This differs from Song et al. (2024), who used sunshine duration recorded independently at weather stations. We therefore removed sunshine duration from all model inputs. The high correlation is consistent with this concern but is not the reason for the removal; the reason is how the variable is constructed. A short comparison with a model that includes sunshine duration is given in Section 5.7 to show how much it would change the scores.

## 4. Methodology

### 4.1 Untuned baseline models

The first experiment trained basic versions of four algorithms:

- Ordinary Linear Regression
- Random Forest with default model hyperparameters
- XGBoost with default model hyperparameters
- Neural network with one hidden layer of 100 neurons, learning rate 0.001, and early stopping on 60,000 validation rows

To keep the baseline run computationally safe, each baseline was fitted on 100,000 rows sampled only from the corresponding training partition. The same untuned baselines were first used for the feature ablation in Section 4.5, where they were scored on the validation partition. After the final predictor set was chosen, the baselines were refitted with that set and evaluated on the complete test partition, so that the baseline and tuned models use the same inputs.

### 4.2 Evaluation strategies

Four evaluation strategies were used.

**Random pixel-day split (60/20/20).** Individual location-day observations were randomly divided into 60% training, 20% validation, and 20% testing. This measures interpolation within the same overall period. Because nearby locations and dates can occur in different partitions, it can produce optimistic results.

**Chronological split.** The models were trained on 2020-2022, validated on 2023, and tested on 2024, which is about a 60/20/20 split in time order. After tuning, the final models were refitted on 2020-2023 and evaluated on the untouched 2024 test year. This is an out-of-time holdout test and is the primary result. All inputs are same-day values, so the task is estimation for an unseen year, not forecasting.

**Leave-one-year-out (LOYO).** Each year from 2020 to 2024 was held out once as the test set, the previous year was used for validation (2021 when 2020 was tested), and the remaining three years were used for training. Each test year was tuned separately, and the final models were refitted on the training and validation years. LOYO 2024 is identical to the chronological split; the other years show how stable performance is across years. Because earlier test years are predicted from later training years, LOYO measures year-to-year robustness rather than pure forecasting.

**Unseen locations.** To test estimation at sites without radiation data, grid cells were grouped into 1° × 1° blocks and 20% of the blocks were held out. Models were trained on 2020-2023 either at all locations or only outside the held-out blocks, and both versions were tested on the held-out locations in 2024, using the chronological hyperparameters. As in its chronological test, the neural network was trained on 2020-2022 with early stopping on 2023. Holding out whole blocks rather than single cells prevents a test cell from being predicted by its immediate neighbors.

### 4.3 Information leakage checks

- **Target-derived predictor.** Sunshine duration is computed from ERA5 irradiance and was excluded from all models (Section 3.5).
- **Temporal leakage.** The chronological, LOYO, and unseen-location tests keep every day of a test year out of training, so neighboring days cannot appear on both sides of the split. The random split does not, and is reported only as an optimistic reference.
- **Spatial leakage.** The unseen-location test holds out whole 1° blocks, so nearby grid cells on the same day are not used to predict each other.
- **Selection and tuning.** Feature selection, hyperparameter tuning, early stopping, and input standardization used training or validation rows only. Each test set was used once, for the final evaluation.
- **Remaining limitation.** The predictors and the target all come from the same reanalysis model; for example, ERA5 cloud cover and radiation are produced by the same model physics. The scores may therefore be higher than they would be with independently observed weather data.

### 4.4 Hyperparameter tuning and final training

All tuned models use the six predictors selected in Section 4.5. For each of the seven experiments, Optuna's TPE sampler minimized validation RMSE on 120,000 sampled training rows and 60,000 sampled validation rows; test rows were never used. Each final model was then refitted on the full training and validation partitions (about 1.53 million rows) and evaluated once on the full test partition.

The neural network was implemented in PyTorch and trained on the GPU (Apple MPS). It used ReLU activations, the Adam optimizer, and standardized inputs and target, and stopped when the validation RMSE did not improve for 8 epochs (maximum 100), keeping the best epoch. Because the validation set is needed for early stopping, the final network was trained on the full training partition and stopped on the full validation partition, rather than refitted on both.

**Selected hyperparameters.** LOYO values are the most frequent choice across the five test years, or the mean when the values differed.


| Model          | Random split                                                                                          | Chronological split                                                                                  | LOYO (5 years)                                                                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Ridge          | α = 142                                                                                              | α = 861                                                                                             | α = 861 (3 of 5 years)                                                                                                                 |
| Random Forest  | 100 trees, depth 14, leaf 10, features 0.93, rows 0.66                                                | 150 trees, depth 16, leaf 22, features 0.43, rows 0.66                                               | mean 170 trees, depth 12 (3 of 5), mean leaf 17, features 0.68, rows 0.64                                                               |
| XGBoost        | 1,998 trees, learning rate 0.046, depth 10, child weight 14, subsample 0.86, colsample 0.86, λ = 5.1 | 1,882 trees, learning rate 0.025, depth 3, child weight 1.0, subsample 0.70, colsample 0.79, λ = 78 | mean 738 trees (119-1,882), learning rate 0.030, depth 5.6, child weight 5.8, subsample 0.70, colsample 0.88, λ = 50                   |
| Neural network | layers 256-128-64, learning rate 0.0022, weight decay 1.0×10⁻⁵, batch 1,024                        | layers 256-128-64, learning rate 0.00022, weight decay 1.8×10⁻⁶, batch 1,024                      | layers 256-128-64 or 128-64 (2 of 5 each), mean learning rate 0.0014, mean weight decay 2.1×10⁻⁶, batch 1,024 or 2,048 (2 of 5 each) |

### 4.5 Feature selection by ablation

After sunshine duration was excluded (Section 3.5), eight candidate predictors remained. They contain two highly correlated groups: the three temperature variables (r = 0.88-0.97), and extraterrestrial radiation and maximum sunshine duration (r ≈ 0.99), which are both calculated from latitude and day of year. We tested removing or replacing variables in these groups and adding an engineered feature: the daily temperature range. The tests used the untuned baseline models trained on 100,000 rows and scored on the full validation sets; the test sets were not used.

A change in RMSE was treated as meaningful only if it exceeded the noise level, measured as the standard deviation of validation RMSE when the models were refitted on five different training samples (about 0.011 for the tree models on the chronological split). Linear Regression varied by only 0.001, so for it changes under 1% were treated as negligible. A predictor was removed when removing it did not increase RMSE beyond the noise, and decisions were based on the chronological split, the primary evaluation.


| Feature set                           | Chrono. Linear | Chrono. Forest | Chrono. XGBoost | Random Linear | Random Forest | Random XGBoost |
| --------------------------------------- | ---------------: | ---------------: | ----------------: | --------------: | --------------: | ---------------: |
| All eight candidates (RMSE)           |          2.608 |          2.391 |           2.349 |         2.709 |         1.879 |          2.082 |
| Without mean temperature              |         +0.017 |         +0.021 |          +0.050 |        +0.024 |        +0.028 |         +0.042 |
| Without maximum temperature           |        −0.003 |         +0.032 |         −0.005 |         0.000 |        +0.033 |         +0.023 |
| Without minimum temperature           |         +0.035 |         +0.045 |          +0.074 |        +0.042 |        +0.049 |         +0.061 |
| Without all temperatures              |         +0.074 |         +0.196 |          +0.163 |        +0.066 |        +0.295 |         +0.223 |
| **Mean temperature + range**          |         +0.011 |    **−0.031** |     **−0.021** |        +0.020 |       −0.005 |         +0.013 |
| **Without maximum sunshine duration** |         +0.004 |    **−0.027** |     **−0.030** |        +0.001 |        +0.046 |         +0.017 |
| Without extraterrestrial radiation    |         +0.011 |         +0.017 |         −0.026 |        +0.039 |        +0.051 |         +0.027 |
| Without both solar variables          |         +1.371 |         +1.421 |          +1.370 |        +1.369 |        +1.441 |         +1.381 |
| All + temperature range               |          0.000 |        −0.033 |         −0.026 |         0.000 |       −0.018 |        −0.015 |

*Change in validation RMSE (MJ/m²/day) compared with all eight candidates; positive values are worse.*

**Decisions we made:**

- **Keep extraterrestrial radiation, remove maximum sunshine duration.** Solar geometry is essential (removing both raised RMSE by about 1.4), but the two variables are redundant, and removing maximum sunshine duration cost less than removing extraterrestrial radiation in all six model-split combinations.
- **Replace maximum and minimum temperature with the daily temperature range.** The temperatures are jointly informative (removing all three raised RMSE by 0.07-0.30), but mean temperature plus range lowered chronological RMSE for Random Forest (−0.031) and XGBoost (−0.021) and changed Linear Regression by less than 1%, with less collinearity.
- **Sunshine duration (reference).** Adding it would lower RMSE by 0.59-0.94, far more than any other change, which is consistent with it being derived from the target.

**Final predictor set.** Mean temperature, daily temperature range, cloud cover, relative humidity, surface pressure, and extraterrestrial radiation.

## 5. Experimental Results and Comparative Analysis

All results in this section use the six final predictors and the complete test partitions, and all models are the tuned versions unless stated otherwise. Errors are in MJ/m²/day; for reference, the mean daily radiation is 18.50 MJ/m²/day. The best value in each table column is shown in bold. The four tests are presented in the order of Section 4.2, from the least to the most demanding.

### 5.1 Test 1: random split


| Model            |       MAE |      RMSE |       R² |
| ------------------ | ----------: | ----------: | ----------: |
| Ridge Regression |     2.027 |     2.734 |     0.848 |
| Random Forest    |     1.222 |     1.835 |     0.932 |
| XGBoost          | **0.962** | **1.454** | **0.957** |
| Neural Network   |     1.251 |     1.835 |     0.932 |

On the random split, XGBoost was clearly the most accurate model (RMSE 1.454, R² 0.957), followed by Random Forest and the neural network (both RMSE 1.835), with Ridge regression last (2.734). In this test, the training data contain the same locations on neighboring days and neighboring locations on the same day as the test rows. Because daily weather is strongly correlated in space and time, the models can partly predict a test row from very similar training rows. The tuned XGBoost model, with deep trees (depth 10) and almost 2,000 boosting rounds, benefits most from this similarity. The random split therefore measures interpolation within the observed period and gives an optimistic estimate of accuracy.

### 5.2 Test 2: chronological split (test year 2024)

The models were trained on 2020-2023 and tested once on 2024, a full year that was not used for training, tuning, or feature selection.


| Model            |       MAE |      RMSE |       R² |
| ------------------ | ----------: | ----------: | ----------: |
| Ridge Regression |     1.975 |     2.683 |     0.847 |
| Random Forest    | **1.487** |     2.254 | **0.892** |
| XGBoost          |     1.500 | **2.253** | **0.892** |
| Neural Network   |     1.506 |     2.259 | **0.892** |

On the unseen year, the three nonlinear models performed almost identically: RMSE 2.253-2.259, R² 0.892, and MAE about 1.5 MJ/m²/day, which is about 8% of the mean daily radiation. Ridge regression had a clearly higher error (RMSE 2.683, R² 0.847). This indicates that the relationship between the predictors and radiation is partly nonlinear; for example, cloud cover reduces radiation by a fraction of the available solar energy, so its effect depends on extraterrestrial radiation, which a linear model cannot represent.

Comparing Tests 1 and 2 shows how optimistic the random split is. XGBoost's RMSE increased from 1.454 to 2.253 (55%) when the test rows came from an unseen year, and its clear advantage over Random Forest and the neural network disappeared. Its advantage on the random split therefore came from similar neighboring rows rather than from a better general relationship. For this reason, the chronological test is our primary result.

### 5.3 Test 3: leave-one-year-out

Each year was held out once as the test year. The 2024 results are identical to the chronological test because the partitions are the same.


| Test year | Model            |       MAE |      RMSE |       R² |
| ----------: | ------------------ | ----------: | ----------: | ----------: |
|      2020 | Ridge Regression |     2.129 |     2.806 |     0.851 |
|      2020 | Random Forest    |     1.611 |     2.364 |     0.894 |
|      2020 | XGBoost          |     1.595 |     2.335 |     0.897 |
|      2020 | Neural Network   | **1.581** | **2.323** | **0.898** |
|      2021 | Ridge Regression |     2.142 |     2.926 |     0.804 |
|      2021 | Random Forest    |     1.620 |     2.399 |     0.868 |
|      2021 | XGBoost          |     1.606 | **2.381** | **0.870** |
|      2021 | Neural Network   | **1.605** |     2.392 |     0.869 |
|      2022 | Ridge Regression |     1.941 |     2.634 |     0.862 |
|      2022 | Random Forest    |     1.494 |     2.324 |     0.892 |
|      2022 | XGBoost          | **1.483** | **2.300** | **0.895** |
|      2022 | Neural Network   |     1.506 |     2.335 |     0.891 |
|      2023 | Ridge Regression |     1.963 |     2.624 |     0.866 |
|      2023 | Random Forest    |     1.544 |     2.250 |     0.901 |
|      2023 | XGBoost          |     1.519 | **2.211** | **0.905** |
|      2023 | Neural Network   | **1.517** |     2.222 |     0.904 |
|      2024 | Ridge Regression |     1.975 |     2.683 |     0.847 |
|      2024 | Random Forest    | **1.487** |     2.254 | **0.892** |
|      2024 | XGBoost          |     1.500 | **2.253** | **0.892** |
|      2024 | Neural Network   |     1.506 |     2.259 | **0.892** |

Across the five test years, the average results were:


| Model            |  Mean MAE | Mean RMSE | RMSE standard deviation |  Mean R² |
| ------------------ | ----------: | ----------: | ------------------------: | ----------: |
| Ridge Regression |     2.030 |     2.735 |                   0.129 |     0.846 |
| Random Forest    |     1.551 |     2.318 |               **0.066** |     0.890 |
| XGBoost          | **1.541** | **2.296** |                   0.067 | **0.892** |
| Neural Network   |     1.543 |     2.306 |                   0.067 |     0.891 |

![LOYO RMSE of all models](../image/models_nn/loyo_test_rmse_all_models.png)

*Figure 6. Leave-one-year-out test RMSE of all four tuned models.*

The leave-one-year-out results confirm the chronological result for every year. The three nonlinear models were within about 1% of one another on average: XGBoost had the lowest mean RMSE (2.296), followed by the neural network (2.306) and Random Forest (2.318). XGBoost had the lowest RMSE in four of the five years, and the neural network in 2020 (2.323 versus 2.335). Ridge regression had the highest error in every year.

The results were stable across years. For the nonlinear models, the RMSE standard deviation across years was about 0.067, or about 3% of the mean, compared with 0.129 for Ridge regression. 2021 was the most difficult year and 2023 the easiest for every model, so the differences between years come from the weather in those years rather than from a particular model. Because three very different nonlinear models reach the same error in every year, the remaining error appears to be limited by the information in the six predictors rather than by the choice of model.

### 5.4 Test 4: unseen locations

The 1° block split held out 16 of 82 blocks (218 grid locations, 79,788 test rows in 2024). Each model was trained twice with its chronological hyperparameters, once with these locations and once without them, and both versions were tested on the same held-out locations in 2024. Ridge regression, Random Forest, and XGBoost were trained on 2020-2023; the neural network was trained on 2020-2022 with early stopping on 2023, as in its chronological test.


| Model            | RMSE, locations seen in training | RMSE, locations unseen | Change | MAE, unseen | R², unseen |
| ------------------ | ---------------------------------: | -----------------------: | -------: | ------------: | ------------: |
| Ridge Regression |                            2.647 |                  2.653 |  +0.2% |       1.945 |       0.855 |
| Random Forest    |                            2.217 |                  2.218 | +0.04% |   **1.442** |   **0.899** |
| XGBoost          |                        **2.210** |                  2.219 |  +0.4% |       1.451 |   **0.899** |
| Neural Network   |                            2.217 |              **2.214** | −0.1% |       1.448 |   **0.899** |

Removing the test locations from training changed RMSE by less than 0.5% for every model, and the three nonlinear models remained practically tied (RMSE 2.214-2.219, R² 0.899). The neural network had the lowest unseen-location RMSE (2.214), and its error was slightly lower without the held-out locations than with them, which is within the run-to-run variation of training. The models therefore transfer to locations that have no radiation history, which is the situation the task describes. This is expected because the six predictors describe local weather and solar geometry rather than the identity of a location, so the models learn a relationship that applies across Texas.

### 5.5 Untuned baseline and tuned models


| Test               | Model            | Untuned RMSE | Tuned RMSE |  Change |
| -------------------- | ------------------ | -------------: | -----------: | --------: |
| Random             | Ridge Regression |        2.734 |      2.734 |    0.0% |
| Random             | Random Forest    |        1.930 |      1.835 |  −4.9% |
| Random             | XGBoost          |        2.139 |      1.454 | −32.0% |
| Random             | Neural Network   |        2.224 |      1.835 | −17.5% |
| Chronological 2024 | Ridge Regression |        2.683 |      2.683 |    0.0% |
| Chronological 2024 | Random Forest    |        2.353 |      2.254 |  −4.2% |
| Chronological 2024 | XGBoost          |        2.335 |      2.253 |  −3.5% |
| Chronological 2024 | Neural Network   |        2.279 |      2.259 |  −0.9% |
| LOYO mean          | Ridge Regression |        2.734 |      2.735 |    0.0% |
| LOYO mean          | Random Forest    |        2.402 |      2.318 |  −3.5% |
| LOYO mean          | XGBoost          |        2.392 |      2.296 |  −4.0% |
| LOYO mean          | Neural Network   |        2.302 |      2.306 |   +0.2% |

![Baseline and tuned comparison](../image/models_final/baseline_vs_tuned_rmse.png)

*Figure 7. Untuned baseline and final tuned-model RMSE of Ridge regression, Random Forest, and XGBoost for the random and chronological tests.*

The untuned baselines were trained on 100,000 rows with default settings, and the tuned models used Optuna settings and the full training data. On the unseen-year tests, tuning reduced RMSE by about 4% for Random Forest and XGBoost and changed the neural network by less than 1%, so the default network was already close to its best. On the random split, the gains were much larger for XGBoost (32%) and the neural network (17%), because more capacity mainly helps these models match similar neighboring rows. Ridge regularization made no measurable difference to the linear model (changes below 0.1%), which shows that its error comes from the linear form of the model rather than from overfitting.

### 5.6 Feature importance

![Feature importance](../image/models_final/feature_importance.png)

*Figure 8. Feature importance of the tuned Random Forest and XGBoost models on the chronological split.*

Extraterrestrial radiation was the most important predictor in both models (0.42 for Random Forest and 0.46 for XGBoost), because it sets the seasonal and latitudinal upper limit of surface radiation. Cloud cover was second (0.19 and 0.22), as it controls how much of that radiation reaches the ground. Mean temperature (0.18 and 0.10), temperature range (0.10 and 0.09), and relative humidity (0.10 for both) contributed moderately, and surface pressure contributed little (0.02). This ordering matches the physical process: solar geometry sets the available energy and the weather variables describe how much of it is blocked.

### 5.7 Effect of adding sunshine duration

To show how much the excluded sunshine duration variable would change the results, it was added to the six final predictors and the models were retrained with the same tuned hyperparameters on the random and chronological splits. These models are not part of the final results.


| Split         | Model            | RMSE without sunshine | RMSE with sunshine | R² without sunshine | R² with sunshine |
| --------------- | ------------------ | ----------------------: | -------------------: | ---------------------: | ------------------: |
| Random        | Ridge Regression |                 2.734 |              1.804 |                0.848 |             0.934 |
| Random        | Random Forest    |                 1.835 |              1.269 |                0.932 |             0.967 |
| Random        | XGBoost          |                 1.454 |              0.990 |                0.957 |             0.980 |
| Chronological | Ridge Regression |                 2.683 |              1.818 |                0.847 |             0.930 |
| Chronological | Random Forest    |                 2.254 |              1.452 |                0.892 |             0.955 |
| Chronological | XGBoost          |                 2.253 |              1.450 |                0.892 |             0.955 |

![Effect of sunshine duration](../image/models_final/sunshine_comparison.png)

*Figure 9. Test RMSE of the final models with and without sunshine duration.*

Adding sunshine duration lowered test RMSE by 31-36% for all three models and raised the chronological R² of the tree models from 0.892 to 0.955. A single added variable producing a larger improvement than all of the model tuning is consistent with sunshine duration being derived from the target radiation. Models with sunshine duration would therefore look more accurate, but much of that accuracy would come from information that is not available when radiation itself is unknown. This supports our decision to exclude it. The neural network was not retrained for this comparison.

## 6. Conclusions

- **Random splitting is optimistic.** XGBoost's random-split RMSE (1.454) was 35% lower than on the unseen year 2024 (2.253), and its advantage over the other nonlinear models disappeared on unseen years.
- **On an unseen year, the nonlinear models reach an RMSE of about 2.25 MJ/m²/day** (R² 0.892), while Ridge regression reaches 2.683 (R² 0.847), so the relationship is partly nonlinear.
- **The three nonlinear models are nearly equal.** XGBoost had the lowest mean LOYO RMSE (2.296), followed by the neural network (2.306) and Random Forest (2.318), a difference of about 1%. XGBoost is the most consistent choice, but the predictors, not the model type, limit further gains.
- **Performance is stable across years**, with an RMSE standard deviation of about 3% of the mean for the nonlinear models.
- **The models transfer to unseen locations.** For grid cells held out in whole 1° blocks, RMSE changed by less than 0.5%, so the models can estimate radiation where no radiation history exists.
- **Solar geometry and cloud cover drive the predictions.** Sunshine duration would inflate the scores through target-derived information, so it was excluded.

## 7. Team Contributions


| Name         | Contribution                                                                 | Sections authored / tasks completed                                                                                                                                                                                        |
| -------------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Samar Ranjit | Data collection, model development, hyperparameter tuning, result generation | Open-Meteo download workflow, derived variables, Linear/Ridge, Random Forest and XGBoost training, Optuna tuning, random/chronological/LOYO evaluation, report and presentation support                                    |
| Amul Poudel  | Data collection, cleaning, EDA, baseline development, reporting              | Dataset merging and quality checks, Texas boundary filtering support, exploratory plots, outlier and correlation analysis, baseline analysis, neural network training, tuning and testing, report and presentation support |

## 8. Future Steps

1. Add more features as required, since all nonlinear models reached the same error with the current predictors.
2. Validate against Texas ground-station measurements.

## 9. Code Availability

All code, the report, and the presentation are available at https://github.com/samarranjit/Texas_Solar_Radiation_Prediction-Project.

The notebook `Texas_Solar_Radiation_Estimation_Code_v2.ipynb` contains the complete workflow in five sections: data download and preparation, exploratory data analysis, feature selection and the classical models, the neural network, and a summary that rebuilds every table and figure in this report from the saved results. The notebook runs from top to bottom; the ERA5 data are downloaded from the Open-Meteo Historical Weather API in its first section, and the neural network uses a GPU (CUDA or Apple MPS) when one is available.

Software used: Python, pandas, NumPy, GeoPandas, Matplotlib, Seaborn, scikit-learn, XGBoost, PyTorch, and Optuna.

## 10. References and Links

Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper No. 56). Food and Agriculture Organization of the United Nations.

Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999-2049. https://doi.org/10.1002/qj.3803

Open-Meteo. (2026). *Historical Weather API* (Daily Parameter Definition: sunshine_duration). Retrieved November 26, 2026, from https://open-meteo.com/en/docs/historical-weather-api

Song, Z., Cao, S., & Yang, H. (2024). An interpretable framework for modeling global solar radiation using tree-based ensemble machine learning and Shapley additive explanations methods. *Applied Energy, 364*, 123238. https://doi.org/10.1016/j.apenergy.2024.123238

U.S. Census Bureau. (2024). *Cartographic boundary files - states, 1:500,000*. https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html
