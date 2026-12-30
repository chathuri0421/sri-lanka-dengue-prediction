# Data card: weekly dengue cases and weather by area, Sri Lanka

Weekly reported dengue cases for 26 areas of Sri Lanka, with quality flags and matching weekly weather.

| | |
|---|---|
| **Main file** | [`data/processed/dengue_weather.csv`](data/processed/dengue_weather.csv) |
| **Records** | 25,766 (26 areas x 991 weeks, no missing weeks) |
| **Period** | 12/23/06 to 12/19/25 |
| **One row is** | One area in one week |
| **Areas** | The 25 districts, plus Kalmunai as a separate health area |
| **Licence** | GPL-3, the same as the source dengue data (see [`LICENSE`](LICENSE)) |

`data/processed/dengue_clean.csv` holds the same rows without the three weather columns.

## Sources

- **Dengue cases:** `srilanka_weekly_data` in the R package [denguedatahub](https://cran.r-project.org/package=denguedatahub) 4.1.0, by Thiyanga S. Talagala (GPL-3, [doi:10.32614/CRAN.package.denguedatahub](https://doi.org/10.32614/CRAN.package.denguedatahub)). The package credits the Weekly Epidemiological Reports of the Epidemiology Unit, Ministry of Health, Sri Lanka.
- **Weather:** daily values from the [NASA POWER](https://power.larc.nasa.gov/) project, NASA Langley Research Center, totalled or averaged over each reporting week. One point, the main town, stands for each area.

## Columns

| Column | Description | Range |
|---|---|---|
| `week_start`, `week_end` | First and last day of the reporting week, stored as year-month-day | 12/23/06 to 12/19/25 |
| `year`, `week` | Reporting year and week number given by the source | 2006 to 2025, 1 to 53 |
| `area` | District or health area | 26 names |
| `cases_reported` | Dengue cases exactly as in the source | 0 to 2,631 |
| `quality_flag` | `ok`, or the reason a count is suspect | 4 values |
| `cases` | Same as `cases_reported`, but blank where the count is suspect | 0 to 2,631 |
| `rain_mm` | Total rainfall in the week (mm) | 0.0 to 637.6 |
| `temp_c` | Average temperature in the week (°C) | 18.8 to 31.8 |
| `humidity_pct` | Average relative humidity in the week | 53.7% to 95.8% |

## Changes made to the source

Two area names were corrected ("Kalmune" to "Kalmunai", "NuwaraEliya" to "Nuwara Eliya"). Suspect counts were flagged and left blank in `cases`. No values were estimated or filled in.

| Flag | Records | Share | Rule |
|---|---|---|---|
| `ok` | 25,264 | 98.1% | |
| `incomplete_week` | 312 | 1.2% | 15 or more areas report zero in the same week, from 2010 on |
| `repeated_week` | 104 | 0.4% | At least 90.0% of areas repeat the previous week's count |
| `unlikely_zero` | 86 | 0.3% | A zero in an area whose usual level is 10 or more cases a week |

## Known limitations

- Counts are lower than published yearly totals: 76.4% of the total in 2009, 76.0% in 2011, 63.8% in 2016 and 93.9% in 2017 ([Tissera et al., 2020](https://wwwnc.cdc.gov/eid/article/26/4/19-0435_article)). Late reporting is a likely reason. The 2017 peak week agrees.
- Individual weeks have not been checked against the original Epidemiology Unit reports.
- The flags are judgement calls. Some real values may be flagged and some errors missed.
- These are reported cases, not all infections. Reporting may differ between areas and years, and zeros are much more common before 2010.
- Counts are not adjusted for population, so they do not show which area has the highest risk per person.
- The weather grid is coarse. These areas share identical weather: Colombo and Gampaha; Kandy, Kegalle, Kurunegala and Matale; Ampara, Batticaloa and Kalmunai; Badulla and Monaragala; Kilinochchi and Mullaitivu.
- One town cannot represent a whole district, especially in the hill country.
- 2017 was an exceptional epidemic year and strongly affects averages.

## Suitable use

Teaching, research and forecasting practice. It holds weekly totals only, with no information about individuals. It should not be used for medical or public health decisions.
