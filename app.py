"""Streamlit dashboard for the Smart Energy Monitor.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from energy import analysis, forecast, generate

DATA_PATH = Path(__file__).resolve().parent / "data" / "energy.csv"

st.set_page_config(page_title="Smart Energy Monitor", page_icon="⚡", layout="wide")


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        generate.save_csv(generate.generate_series(), path)
    return analysis.load_readings(path)


st.title("⚡ Smart Energy Monitor")
st.caption("Analyse household electricity usage, spot anomalies and forecast the next 24 hours.")

df = load_data(DATA_PATH)
s = analysis.summary(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total", f"{s['total_kwh']} kWh")
c2.metric("Average / hour", f"{s['avg_kwh']} kWh")
c3.metric("Peak hour", f"{s['peak_kwh']} kWh")
c4.metric("Readings", s["readings"])

st.subheader("Daily usage")
daily = analysis.daily_total(df)
st.altair_chart(
    alt.Chart(daily).mark_bar().encode(x="timestamp:T", y="kwh:Q").properties(height=240),
    use_container_width=True,
)

left, right = st.columns(2)

with left:
    st.subheader("Average day (by hour)")
    profile = analysis.hourly_profile(df)
    st.altair_chart(
        alt.Chart(profile).mark_line(point=True).encode(x="hour:O", y="kwh:Q").properties(height=240),
        use_container_width=True,
    )

with right:
    st.subheader("Next 24 hours (forecast)")
    result = forecast.train_and_forecast(df, horizon=24)
    st.caption(f"Backtest MAE {result.mae} · RMSE {result.rmse}")
    st.altair_chart(
        alt.Chart(result.predictions)
        .mark_area(opacity=0.6)
        .encode(x="timestamp:T", y="predicted_kwh:Q")
        .properties(height=210),
        use_container_width=True,
    )

st.subheader("Anomalies")
z = st.slider("Sensitivity (z-score threshold)", 2.0, 5.0, 3.0, 0.5)
anomalies = analysis.detect_anomalies(df, z_thresh=z)
st.write(f"Found **{len(anomalies)}** unusual readings.")
st.dataframe(anomalies, use_container_width=True)
