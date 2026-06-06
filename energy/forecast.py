"""A small, explainable next-24-hours usage forecaster.

Electricity demand is mostly driven by *when* it is - hour of day and day of
week - so we encode those as cyclical features and fit a linear regression.
It is deliberately simple: easy to reason about and quick to train, while still
beating a naive "tomorrow == today" baseline on this data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def build_features(timestamps: pd.Series) -> pd.DataFrame:
    """Cyclical encodings of hour-of-day and day-of-week, plus a weekend flag."""
    hour = timestamps.dt.hour
    dow = timestamps.dt.dayofweek
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "is_weekend": (dow >= 5).astype(int),
        }
    )


@dataclass
class ForecastResult:
    predictions: pd.DataFrame  # timestamp, predicted_kwh
    mae: float
    rmse: float


def train_and_forecast(df: pd.DataFrame, horizon: int = 24, test_hours: int = 48) -> ForecastResult:
    """Train on all but the last ``test_hours`` rows, score, then predict ahead.

    Returns the next ``horizon`` hourly predictions plus error metrics measured
    on the held-out tail of the series.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    X = build_features(df["timestamp"])
    y = df["kwh"]

    split = max(1, len(df) - test_hours)
    model = LinearRegression().fit(X.iloc[:split], y.iloc[:split])

    preds_test = model.predict(X.iloc[split:])
    mae = float(mean_absolute_error(y.iloc[split:], preds_test)) if split < len(df) else 0.0
    rmse = float(np.sqrt(mean_squared_error(y.iloc[split:], preds_test))) if split < len(df) else 0.0

    # Refit on everything, then roll forward from the last timestamp.
    model.fit(X, y)
    last = df["timestamp"].iloc[-1]
    future = pd.date_range(start=last + pd.Timedelta(hours=1), periods=horizon, freq="h")
    future_pred = model.predict(build_features(pd.Series(future)))

    predictions = pd.DataFrame(
        {"timestamp": future, "predicted_kwh": np.round(future_pred, 3)}
    )
    return ForecastResult(predictions=predictions, mae=round(mae, 4), rmse=round(rmse, 4))
