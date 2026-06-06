"""Load and summarise energy data, and flag unusual readings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_readings(path: str | Path) -> pd.DataFrame:
    """Read a CSV with ``timestamp,kwh`` into a sorted, typed DataFrame."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def daily_total(df: pd.DataFrame) -> pd.DataFrame:
    """Total kWh per calendar day."""
    out = (
        df.set_index("timestamp")
        .resample("D")["kwh"]
        .sum()
        .round(3)
        .reset_index()
    )
    return out


def hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Average kWh for each hour of the day (0-23)."""
    profile = df.groupby(df["timestamp"].dt.hour)["kwh"].mean().round(3)
    profile.index.name = "hour"
    return profile.reset_index()


def summary(df: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard / CLI."""
    return {
        "readings": int(len(df)),
        "total_kwh": round(float(df["kwh"].sum()), 2),
        "avg_kwh": round(float(df["kwh"].mean()), 3),
        "peak_kwh": round(float(df["kwh"].max()), 3),
        "from": str(df["timestamp"].min()),
        "to": str(df["timestamp"].max()),
    }


def detect_anomalies(df: pd.DataFrame, window: int = 24, z_thresh: float = 3.0) -> pd.DataFrame:
    """Flag readings that sit far from their local rolling average.

    Uses a rolling mean and standard deviation over ``window`` hours and keeps
    points whose absolute z-score is at least ``z_thresh``.
    """
    out = df.copy()
    roll = out["kwh"].rolling(window=window, min_periods=window)
    mean = roll.mean()
    std = roll.std()
    out["zscore"] = (out["kwh"] - mean) / std
    anomalies = out[out["zscore"].abs() >= z_thresh].dropna(subset=["zscore"])
    return anomalies[["timestamp", "kwh", "zscore"]].reset_index(drop=True)
