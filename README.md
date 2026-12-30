# Sri Lanka Dengue Prediction

A machine learning project to predict weekly dengue cases by area in Sri Lanka.

**Status:** in progress. Data cleaning, weather and baselines are done; the main model and the application are still to come.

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

## Baselines

Scored on 2023 only. The 2024-2025 test period is held back for the final model.

| Baseline | Mean absolute error | RMSE | R2 |
|---|---|---|---|
| Same as this week | 21.50 | 48.93 | 0.655 |
| Linear regression | 21.55 | 49.51 | 0.646 |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/clean_dengue.py
.venv/bin/python src/fetch_weather.py
.venv/bin/python src/train_baseline.py
```

## Planned work

- [x] Clean the dengue data
- [x] Add weather data
- [ ] Publish the final dataset with a data card
- [x] Train baselines
- [ ] Train and tune an ensemble model
- [ ] Build and run the application locally

The dataset link will be added once it is published.
