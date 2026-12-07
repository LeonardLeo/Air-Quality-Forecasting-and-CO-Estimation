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

## Interpretation

Same-hour estimation is not forecasting. The experimental AQI categories in the original coursework are not an official regulatory index or health guidance. Results from one historical monitoring site cannot establish accuracy in other cities or on modern sensors.
