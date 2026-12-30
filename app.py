"""Streamlit app: dengue cases two weeks ahead for one area of Sri Lanka."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from features import load  # noqa: E402
from forecast import EDITABLE, forecast, load_model, risk_level  # noqa: E402

DATE = "%m/%d/%y"
ICONS = {"Low": "🟢", "Moderate": "🟡", "Elevated": "🟠", "High": "🔴"}
LINE, POINT, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="Sri Lanka dengue forecast", page_icon="🦟", layout="wide")


@st.cache_data
def get_data():
    errors = pd.read_csv(ROOT / "results/test_by_area.csv", index_col="area")["lightgbm_tuned"]
    return load(), errors


@st.cache_resource
def get_model():
    return load_model()


def cases_chart(history, predicted, week):
    line = history.reset_index()[["week_start", "cases"]].assign(kind="Recent weeks")
    end = line.dropna().tail(1)
    point = pd.DataFrame({"week_start": [week], "cases": [predicted], "kind": ["Forecast"]})
    x = alt.X("week_start:T", title=None, axis=alt.Axis(format=DATE, labelAngle=0, tickCount=8, grid=False))
    y = alt.Y("cases:Q", title="Cases per week", scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=5, format=",.0f"))
    color = alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Recent weeks", "Forecast"], range=[LINE, POINT]),
                      legend=alt.Legend(orient="top"))
    tip = [alt.Tooltip("kind:N", title="Type"), alt.Tooltip("week_start:T", title="Week starting", format=DATE),
           alt.Tooltip("cases:Q", title="Cases", format=",.0f")]
    base = alt.Chart(line).encode(x=x, y=y)
    near = alt.selection_point(on="pointerover", nearest=True, fields=["week_start"], empty=False)
    layers = [
        base.mark_line(strokeWidth=2).encode(color=color),
        base.mark_point(size=80, filled=True).encode(
            color=color, tooltip=tip, opacity=alt.condition(near, alt.value(1), alt.value(0))).add_params(near),
        alt.Chart(pd.concat([end, point])).mark_line(strokeDash=[4, 4], strokeWidth=2, color=POINT).encode(x=x, y=y),
        alt.Chart(point).mark_point(size=110, filled=True, opacity=1).encode(x=x, y=y, color=color, tooltip=tip),
        alt.Chart(point).mark_text(dy=-14, color=INK, fontSize=13, fontWeight="bold").encode(
            x=x, y=y, text=alt.Text("cases:Q", format=",.0f")),
    ]
    return (alt.layer(*layers).properties(height=320, padding={"right": 24})
            .configure_axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED, domainColor="#c2c2c2")
            .configure_view(stroke=None))


data, typical_error = get_data()
booster, meta = get_model()
last_end = data["week_end"].max()

st.title("Sri Lanka dengue forecast")
st.write("Estimates the number of dengue cases an area will report two weeks ahead, "
         "from its recent cases, the season and the weather.")

area = st.selectbox("Area", meta["areas"], index=meta["areas"].index("Colombo"))
history = data[data["area"] == area].set_index("week_start")
latest = history[EDITABLE].tail(4).astype(float)
latest.index.name = "Week starting"

st.subheader("Last four weeks")
st.caption(f"Filled in with the latest data, which ends {last_end:{DATE}}. "
           "To test a different situation, double-click a number, change it and press Enter.")
number = st.column_config.NumberColumn
edited = st.data_editor(
    latest, key=f"weeks_{area}", width="stretch",
    column_config={
        "Week starting": st.column_config.DateColumn(format="MM/DD/YY", disabled=True),
        "cases": number("Dengue cases", min_value=0, max_value=5000, step=1, format="localized"),
        "rain_mm": number("Rainfall (mm in the week)", min_value=0.0, max_value=1500.0, format="%.1f"),
        "temp_c": number("Average temperature (°C)", min_value=10.0, max_value=40.0, format="%.1f"),
        "humidity_pct": number("Average humidity (%)", min_value=0.0, max_value=100.0, format="%.1f"),
    })
if edited.isna().any().any():
    st.warning("Fill in every box in the table to get a forecast.")
    st.stop()

predicted, week = forecast(booster, meta, data, area, edited)
level, share = risk_level(predicted, history["cases"])
now = edited["cases"].iloc[-1]
change = predicted - now

st.subheader(f"Forecast for {area}, week starting {week:{DATE}}")
a, b, c = st.columns(3)
a.metric("Expected cases", f"{predicted:,.0f}", f"{change:+,.0f} from the latest week", delta_color="inverse")
b.metric("Risk level", f"{ICONS[level]} {level}")
b.caption(f"Higher than {share:.1f}% of past weeks in {area}")
c.metric("Typical error", f"± {typical_error[area]:,.0f} cases")
c.caption("Average miss for this area when tested on 2024–2025")

if not edited.equals(latest):
    st.info("You changed the numbers above, so this is a what-if result, not a forecast from the reported data.")
if now > history["cases"].max():
    st.warning(f"{now:,.0f} cases is more than {area} has ever reported in this data, so the result is less reliable.")

recent = history[["cases"]].tail(52).astype(float)
recent.loc[edited.index, "cases"] = edited["cases"]
st.markdown(f"**Weekly dengue cases in {area}, past year and forecast**")
st.altair_chart(cases_chart(recent, predicted, week), use_container_width=True)
if recent["cases"].isna().any():
    st.caption("Gaps are weeks left out because the reported numbers looked wrong.")
with st.expander("Show the numbers"):
    table = recent.iloc[::-1].reset_index()
    table["week_start"] = table["week_start"].dt.strftime(DATE)
    st.dataframe(table.rename(columns={"week_start": "Week starting", "cases": "Dengue cases"}),
                 hide_index=True, width="stretch")

with st.expander("About this forecast"):
    st.markdown(f"""
- **Model:** LightGBM, trained on weekly records for 26 areas since 12/23/06.
- **Risk level:** compares the forecast with the same area's past weeks. Low is below 50.0% of them, Moderate is
  50.0% or more, Elevated is 75.0% or more and High is 90.0% or more. This is a project definition, not an official
  health threshold.
- **Limits:** the data ends {last_end:{DATE}}. The model tends to predict too low in the busiest weeks. Some
  neighbouring areas share the same weather values.
- **Sources:** Epidemiology Unit weekly reports through the denguedatahub R package, and NASA POWER weather.

This is a student project. Do not use it for medical or public health decisions.
""")
