# Air Quality Forecasting and CO Estimation

A machine-learning investigation of hourly carbon monoxide (CO) concentrations using environmental sensor and meteorological data collected at an Italian monitoring site. It compares estimates of current CO with forecasts one, six and 24 hours ahead.

## Source data

The original CSV is retained at `Predicting CO Concentration/AirQuality.csv`. Source: De Vito, S., [Air Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality). The original file contains 9,357 hourly records from 10 March 2004 to 4 April 2005, with no duplicate or missing timestamps. CO has 1,672 missing reference readings; each of the eight sensor and meteorological predictors has 366 missing readings. The missing-value code -200 is converted to missing data. Reference targets are never imputed.

## Method

Sensor measurements at issue time, historical lags, trailing averages and cyclical calendar features are used to estimate or forecast CO. The split is chronological (70/15/15) with a horizon-aware embargo on target timestamps. Median, ridge and histogram gradient boosting models are compared on validation MAE, after which the selected model is refitted on training and validation data and evaluated on the held-out period. A persistence comparator is reported on common eligible rows where the current reference CO reading is available. The fitted models themselves do not use ground-truth pollutant measurements as predictors.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_forecast
python forecast.py
```

The workflow generates input fingerprints, validation and test metrics, timestamp-aligned predictions and forecast charts in `results/`. Existing coursework scripts and notebooks remain in their original locations.

## Measured results

The [original-data validation](https://github.com/LeonardLeo/Air-Quality-Forecasting-and-CO-Estimation/actions/runs/47778807159) used a chronological test period starting 5 February 2005. The selected configuration for each horizon was chosen by validation MAE.

| Horizon | Selected model | Test rows | MAE (mg/m³) | RMSE (mg/m³) | R² | Median baseline MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Same hour | Ridge | 1,298 | 0.2893 | 0.4197 | 0.8897 | 0.9745 |
| 1 hour | Ridge | 1,297 | 0.4453 | 0.6198 | 0.7590 | 0.9736 |
| 6 hours | Histogram gradient boosting | 1,292 | 0.7102 | 0.9679 | 0.4081 | 0.9681 |
| 24 hours | Ridge | 1,274 | 0.7634 | 0.9885 | 0.3747 | 0.9608 |

![Held-out model comparison](docs/horizon-comparison.svg)

On the subset with contemporaneous reference CO measurements, persistence MAE was 0.5074, 1.3421 and 0.7391 for the 1-, 6- and 24-hour horizons, respectively. Corresponding sensor-model MAE was 0.4476, 0.7097 and 0.7651. At 24 hours the sensor model reduced RMSE but did not beat persistence on MAE. This is an important limitation for future model development.

The analysis used the original CSV with SHA-256 `5827716f86b079533ddc335b557aa6f447730d9f1874b50a7f25c1de2b0d27fa`.

## Interpretation

Same-hour estimation is not forecasting. The experimental AQI categories in the original coursework are not an official regulatory index or health guidance. Results from one historical monitoring site cannot establish accuracy in other cities or on modern sensors.
