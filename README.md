# Sri Lanka Dengue Prediction

A machine learning project to predict weekly dengue cases by area in Sri Lanka.

**Status:** in progress. The data has been selected and checked; cleaning, modelling and the application are still to come.

## Goal

Predict dengue cases in each area ahead of time, using recent cases, season and weather, and make the predictions available through a simple application.

## Data

The starting data is `srilanka_weekly_data` from the R package [denguedatahub](https://cran.r-project.org/package=denguedatahub) 4.1.0 by Thiyanga S. Talagala (GPL-3). The package credits the Weekly Epidemiological Reports of the Epidemiology Unit, Ministry of Health, Sri Lanka.

- 25,766 weekly records from 12/23/06 to 12/19/25
- 26 areas: the 25 districts, plus Kalmunai as a separate health area

Known issues to handle during cleaning:

- The week of 09/10/22 has zero cases in 23 of 26 areas, which may be a reporting gap.
- The weeks starting 01/21/12, 12/18/21 and 02/08/25 repeat the previous week's numbers exactly.

## Planned work

- [ ] Clean the dengue data
- [ ] Add weather data
- [ ] Publish the final dataset with a data card
- [ ] Train a baseline and an ensemble model
- [ ] Build and run the application locally

Dataset link and setup instructions will be added as each part is completed.
