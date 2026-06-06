"""Synthesise a believable hourly household electricity-usage dataset.

Real smart-meter data is hard to share, so this builds a realistic stand-in:
a daily rhythm (low overnight, morning and evening peaks), a weekly pattern
(higher on weekends), gentle noise and the occasional usage spike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Relative shape of a typical day, indexed by hour (0-23). Two peaks: morning
# (~7am) and evening (~7pm), with a quiet night.
_HOURLY_SHAPE = np.array([
    0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 0.9, 1.2, 1.0, 0.8, 0.7, 0.7,
    0.8, 0.7, 0.7, 0.8, 1.0, 1.3, 1.5, 1.4, 1.2, 0.9, 0.7, 0.5,
])


def generate_series(days: int = 60, start: str = "2025-01-01", seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame with hourly ``timestamp`` and ``kwh`` columns."""
    rng = np.random.default_rng(seed)
    periods = days * 24
    index = pd.date_range(start=start, periods=periods, freq="h")

    base = np.tile(_HOURLY_SHAPE, days)
    # Weekends use a bit more power during the day.
    weekend_boost = np.where(index.dayofweek >= 5, 1.15, 1.0)
    noise = rng.normal(1.0, 0.08, size=periods)

    kwh = base * weekend_boost * noise

    # Sprinkle in a few short spikes (e.g. heater / oven) to make anomaly
    # detection meaningful.
    n_spikes = max(1, periods // 200)
    spike_idx = rng.choice(periods, size=n_spikes, replace=False)
    kwh[spike_idx] *= rng.uniform(2.0, 3.0, size=n_spikes)

    return pd.DataFrame({"timestamp": index, "kwh": np.round(kwh, 3)})


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = save_csv(generate_series(), Path(__file__).resolve().parent.parent / "data" / "energy.csv")
    print(f"wrote {out}")
