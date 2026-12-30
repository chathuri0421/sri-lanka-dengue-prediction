"""Fetch daily weather from NASA POWER and total it over each dengue week.

One point (the main town) stands for each area. The rainfall grid is about
50 km wide, so neighbouring areas can share the same values.
"""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/weather"
API = "https://power.larc.nasa.gov/api/temporal/daily/point"
START, END = "20060901", "20251219"
TOWNS = {  # latitude, longitude
    "Ampara": (7.30, 81.67), "Anuradhapura": (8.31, 80.40), "Badulla": (6.99, 81.06),
    "Batticaloa": (7.72, 81.69), "Colombo": (6.93, 79.86), "Galle": (6.05, 80.22),
    "Gampaha": (7.09, 80.00), "Hambanthota": (6.12, 81.12), "Jaffna": (9.66, 80.02),
    "Kalmunai": (7.41, 81.83), "Kalutara": (6.58, 79.96), "Kandy": (7.29, 80.63),
    "Kegalle": (7.25, 80.35), "Kilinochchi": (9.40, 80.40), "Kurunegala": (7.49, 80.36),
    "Mannar": (8.98, 79.90), "Matale": (7.47, 80.62), "Matara": (5.95, 80.54),
    "Monaragala": (6.87, 81.35), "Mullaitivu": (9.27, 80.81), "Nuwara Eliya": (6.97, 80.77),
    "Polonnaruwa": (7.94, 81.00), "Puttalam": (8.03, 79.83), "Ratnapura": (6.68, 80.40),
    "Trincomalee": (8.57, 81.23), "Vavuniya": (8.75, 80.50),
}


def fetch(area):
    path = RAW / f"{area.replace(' ', '_')}.csv"
    if not path.exists():
        lat, lon = TOWNS[area]
        r = requests.get(API, timeout=50, params={
            "parameters": "PRECTOTCORR,T2M,RH2M", "community": "AG", "latitude": lat,
            "longitude": lon, "start": START, "end": END, "format": "CSV"})
        r.raise_for_status()
        path.write_text(r.text)
    text = path.read_text()
    d = pd.read_csv(io.StringIO(text.split("-END HEADER-")[1].strip()), na_values=[-999])
    d["date"] = pd.to_datetime(d.YEAR.astype(str) + d.DOY.astype(str).str.zfill(3), format="%Y%j")
    return d.assign(area=area)


def weekly(daily, weeks):
    """Assign each day to the dengue week it falls in."""
    d = pd.merge_asof(daily.sort_values("date"), weeks.sort_values("week_start"),
                      left_on="date", right_on="week_start")
    d = d[d.date <= d.week_end]
    return d.groupby(["area", "week_start"], as_index=False).agg(
        rain_mm=("PRECTOTCORR", lambda s: s.sum(min_count=6)),
        temp_c=("T2M", "mean"), humidity_pct=("RH2M", "mean"), days=("date", "size"))


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    dengue = pd.read_csv(ROOT / "data/processed/dengue_clean.csv", parse_dates=["week_start", "week_end"])
    assert set(dengue.area) == set(TOWNS)
    with ThreadPoolExecutor(4) as pool:
        daily = pd.concat(pool.map(fetch, TOWNS))
    w = weekly(daily, dengue[["week_start", "week_end"]].drop_duplicates())
    out = dengue.merge(w.drop(columns="days"), on=["area", "week_start"], how="left", validate="1:1")
    assert len(out) == len(dengue)
    out[["rain_mm", "temp_c", "humidity_pct"]] = out[["rain_mm", "temp_c", "humidity_pct"]].round(2)
    out.to_csv(ROOT / "data/processed/dengue_weather.csv", index=False)
    print(out.isna().sum(), w.days.value_counts(), sep="\n")
    print(out.groupby("area")[["rain_mm", "temp_c", "humidity_pct"]].mean().round(1))
    print("areas sharing identical weather:", 26 - out.pivot(index="week_start", columns="area", values="rain_mm").T.drop_duplicates().shape[0])
