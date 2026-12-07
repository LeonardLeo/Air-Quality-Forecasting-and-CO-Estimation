# Air Quality Forecasting and CO Estimation

I originally worked on this project to estimate carbon monoxide concentrations from air quality sensor readings. I also developed an experimental air quality index and explored how binning the data affected the models.

I returned to the CO problem to see how far ahead I could make a useful prediction. The current analysis compares estimates for the same hour with forecasts made one, six and 24 hours in advance.

## Forecasting CO concentrations

![One-hour CO forecast for 19 to 25 February 2005](docs/screenshots/report_desktop_1h.jpg)

The report lets you select a seven-day period and change the forecast horizon. The top plot shows the measured CO concentration and the model's predictions. The plot underneath shows the difference between the two. I kept the scales fixed so that the forecasts can be compared without the axes changing.

For the week of 19 February 2005, the one-hour forecast had a mean absolute error of 0.392 mg/m³. For the same week, the 24-hour forecast had an error of 0.723 mg/m³. Both had 166 eligible target hours.

![24-hour CO forecast for the same week](docs/screenshots/report_desktop_24h.jpg)

The longer forecast misses several of the higher peaks that the one-hour model follows more closely.

### Mobile

<p align="center">
  <img src="docs/screenshots/report_mobile_1h.jpg" alt="One-hour forecast on mobile" width="290" />
  <img src="docs/screenshots/report_mobile_24h.jpg" alt="24-hour forecast on mobile" width="290" />
</p>

## Model performance

I compared a median baseline, ridge regression and histogram gradient boosting. The model with the lowest validation MAE was selected for each forecast horizon and then tested on the final portion of the dataset.

![Mean absolute error by forecast horizon](docs/figures/horizon-comparison.jpg)

| Horizon | Selected model | Test hours | MAE (mg/m³) | RMSE (mg/m³) | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| Same hour | Ridge | 1,298 | 0.2893 | 0.4197 | 0.8897 |
| 1 hour | Ridge | 1,297 | 0.4453 | 0.6198 | 0.7590 |
| 6 hours | Histogram gradient boosting | 1,292 | 0.7102 | 0.9679 | 0.4081 |
| 24 hours | Ridge | 1,274 | 0.7634 | 0.9885 | 0.3747 |

The selected model beat the median baseline at each horizon. I also wanted to know whether the forecasts were better than simply carrying forward the reference CO reading at the time the prediction was made, when that reading was available. This is known as persistence.

| Horizon | Matched test hours | Sensor model MAE | Persistence MAE |
| --- | ---: | ---: | ---: |
| 1 hour | 1,276 | 0.4476 | 0.5074 |
| 6 hours | 1,263 | 0.7097 | 1.3421 |
| 24 hours | 1,252 | 0.7651 | 0.7391 |

Both methods are compared on the same hours in this table. The six-hour forecast reduced MAE by about 47% compared with persistence, but the 24-hour model had a slightly higher MAE than persistence. Its RMSE was lower, so the result also depends on how forecast errors are measured.

![Daily differences between sensor model and persistence errors](docs/figures/daily-persistence.jpg)

The chart shows which method had the lower daily MAE. At six hours, the sensor model performs better on most of the displayed days. At 24 hours, the advantage varies much more.

## Data preparation

I used the [UCI Air Quality dataset](https://archive.ics.uci.edu/dataset/360/air+quality), collected at an Italian monitoring site. The [CSV](Predicting%20CO%20Concentration/AirQuality.csv) contains 9,357 hourly records from 10 March 2004 to 4 April 2005.

The dataset uses -200 to represent missing readings. I converted these values to missing data. Reference CO is missing in 1,672 records, while each of the eight sensor and weather predictors has 366 missing values. I did not fill in missing reference CO targets.

![Forecasts for the first seven test days](docs/figures/forecast_examples.jpg)

The gaps in the first week's plots are periods without eligible observations. The forecasts are aligned with their target times, including the shift for longer horizons.

## Training and testing

The features include the sensor and weather readings available when a forecast is made, lagged readings, trailing six-hour averages and calendar variables. The measured reference CO value is used as the target and is not passed to the fitted models as an input.

I split the data chronologically into training, validation and test periods (70%, 15% and 15%). For each horizon, training and validation rows are excluded if their target timestamps reach the following period. Model selection uses validation MAE; the chosen model is refitted using the eligible training and validation rows. The test period starts on 5 February 2005.

The original notebooks and coursework scripts, including the experimental AQI classification work, are retained in their respective folders. The coursework index is not an official air quality index. The current results are based on one historical site and do not establish how well these models would work elsewhere.

## Run the analysis

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_forecast
python forecast.py
python forecast_report.py
```

Open `results/report.html` in a browser. The report works offline. The results folder also contains the timestamped predictions, model metrics and three analytical figures.

The [automated validation run](https://github.com/LeonardLeo/Air-Quality-Forecasting-and-CO-Estimation/actions/runs/47916131673) checks the data, time splits, prediction exports, report calculations and desktop and mobile interactions. All four tests and browser checks passed. The seven images above were generated in that run.

Data source: S. De Vito, [Air Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality).
