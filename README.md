# Sri Lanka Dengue Prediction

A machine learning project to predict weekly dengue cases by area in Sri Lanka.

**Status:** in progress. The data, model and application are done and run locally; the data card is still to come.

## Goal

Predict dengue cases in each area two weeks ahead, using recent cases, season and weather, and make the predictions available through a simple application.

## Data

The starting data is `srilanka_weekly_data` from the R package [denguedatahub](https://cran.r-project.org/package=denguedatahub) 4.1.0 by Thiyanga S. Talagala (GPL-3). The package credits the Weekly Epidemiological Reports of the Epidemiology Unit, Ministry of Health, Sri Lanka.

- 25,766 weekly records from 12/23/06 to 12/19/25
- 26 areas: the 25 districts, plus Kalmunai as a separate health area

Weekly rainfall, temperature and humidity come from [NASA POWER](https://power.larc.nasa.gov/), using one point (the main town) per area. The grid is coarse, so some neighbouring areas share the same weather values.

### Cleaning

502 records (1.9%) look like reporting errors. They are kept in `cases_reported`, left blank in `cases`, and labelled in `quality_flag`:

| Flag | Records | Meaning |
|---|---|---|
| `incomplete_week` | 312 | 15 or more areas reported zero in the same week (from 2010 on) |
| `repeated_week` | 104 | At least 90.0% of areas repeat the previous week's count |
| `unlikely_zero` | 86 | A zero in an area whose usual level is 10 or more cases a week |

These rules are judgement calls and the counts have not been checked against the original reports.

## Model

The main model is LightGBM. It predicts the change from the current level of cases, on a log scale, using an absolute-error objective.

- **Tuning:** 60 Optuna trials, scored on 2019, 2020, 2021 and 2022, each trained only on earlier weeks.
- **Check:** 2023, not used to choose settings.
- **Test:** 2024-2025 (2,626 area-weeks), scored once after the settings were fixed.

| Model | 2023 MAE | Test MAE | Test RMSE | Test R2 |
|---|---|---|---|---|
| Same as this week | 21.50 | 10.98 | 21.10 | 0.878 |
| Linear regression | 21.55 | 9.80 | 20.34 | 0.886 |
| LightGBM, tuned | 20.86 | 9.08 | 16.91 | 0.921 |

MAE is the average error in cases per area per week. On the test years LightGBM's error is 17.3% lower than assuming no change and 7.4% lower than linear regression. In 2023 the gain over no change was only 3.0%.

Limitations: it under-predicts the busiest weeks by 6.0% on average, linear regression is slightly better in 10 of 26 areas, and records flagged as suspect are not scored.

## Application

A Streamlit app. Choose an area, optionally edit its last four weeks of cases and weather, and it shows the expected cases two weeks ahead, a risk level, the typical error for that area and a chart.

The risk level compares the forecast with the area's own past weeks: Low is below 50.0% of them, Moderate is 50.0% or more, Elevated is 75.0% or more, and High is 90.0% or more. This is a project definition, not an official threshold.

The app's model uses the tuned settings refitted on all weeks to 12/19/25. The test scores above come from a model that saw nothing after 2023.

## Run it

On macOS, LightGBM also needs `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open http://localhost:8501. The data and trained model are included. To rebuild them:

```bash
.venv/bin/python src/clean_dengue.py
.venv/bin/python src/fetch_weather.py
.venv/bin/python src/train_baseline.py
.venv/bin/python src/tune_model.py 60
.venv/bin/python src/evaluate_test.py
.venv/bin/python src/train_final.py
```

## Planned work

- [x] Clean the dengue data
- [x] Add weather data
- [ ] Publish the final dataset with a data card
- [x] Train baselines
- [x] Train and tune an ensemble model
- [x] Build and run the application locally

The dataset link will be added once it is published.
