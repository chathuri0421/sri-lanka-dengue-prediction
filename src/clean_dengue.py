"""Download and clean the weekly Sri Lankan dengue counts.

Suspect values are never replaced with guesses. The reported number is kept in
`cases_reported`; `cases` is left blank and `quality_flag` says why.
"""
import hashlib
import tarfile
import warnings
from pathlib import Path

import pandas as pd
import rdata
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://cran.r-project.org/src/contrib/denguedatahub_4.1.0.tar.gz"
SHA256 = "0ab33390b9fdd7145c20adcb6115b21b270e3d64ca9f5c1f86a181f536a2269f"
ARCHIVE = ROOT / "data/raw/denguedatahub_4.1.0.tar.gz"
MEMBER = "denguedatahub/data/srilanka_weekly_data.rda"
OUT = ROOT / "data/processed/dengue_clean.csv"
NAMES = {"Kalmune": "Kalmunai", "NuwaraEliya": "Nuwara Eliya"}

REPEAT_SHARE = 0.9     # share of areas with the same count as the week before
WEEK_ZERO_AREAS = 15   # zero areas that make a whole week suspect...
WEEK_RULE_FROM = "2010-01-01"  # ...but only once zeros had become uncommon
AREA_MEDIAN = 10       # a zero is suspect if the area's usual level is this high
AREA_WINDOW = 53       # weeks, centred, used for that usual level


def load_raw():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        ARCHIVE.write_bytes(r.content)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected archive contents")
    with tarfile.open(ARCHIVE) as tar, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = rdata.read_rda(tar.extractfile(MEMBER))
    return pd.DataFrame(raw["srilanka_weekly_data"])


def clean(raw):
    df = pd.DataFrame({
        "week_start": pd.to_datetime(raw["start.date"], format="%m/%d/%Y"),
        "week_end": pd.to_datetime(raw["end.date"], format="%m/%d/%Y"),
        "year": raw["year"].astype(int),
        "week": raw["week"].astype(int),
        "area": raw["district"].astype(str).replace(NAMES),
        "cases_reported": raw["cases"].astype(int),
    })
    wide = df.pivot(index="week_start", columns="area", values="cases_reported")

    repeated = wide.eq(wide.shift()).mean(axis=1) >= REPEAT_SHARE
    many_zeros = (wide.eq(0).sum(axis=1) >= WEEK_ZERO_AREAS) & (wide.index >= WEEK_RULE_FROM)
    usual = wide.rolling(AREA_WINDOW, center=True, min_periods=20).median()
    area_zero = wide.eq(0) & (usual >= AREA_MEDIAN)

    flag = pd.DataFrame("ok", index=wide.index, columns=wide.columns)
    flag = flag.mask(area_zero, "unlikely_zero")
    flag.loc[many_zeros] = "incomplete_week"
    flag.loc[repeated] = "repeated_week"

    df = df.merge(flag.stack().rename("quality_flag").reset_index(), on=["week_start", "area"])
    df["cases"] = df["cases_reported"].where(df["quality_flag"] == "ok").astype("Int64")
    return df.sort_values(["area", "week_start"]).reset_index(drop=True)


if __name__ == "__main__":
    df = clean(load_raw())
    assert len(df) == 25766 and not df.duplicated(["area", "week_start"]).any()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df["quality_flag"].value_counts())
    for f in ("repeated_week", "incomplete_week"):
        print(f, sorted(df.loc[df.quality_flag == f, "week_start"].dt.strftime("%m/%d/%y").unique()))
    z = df[df.quality_flag == "unlikely_zero"]
    print(z.groupby(["area", "year"]).size())
