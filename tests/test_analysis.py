import pandas as pd

from energy import analysis, generate


def test_generate_series_shape():
    df = generate.generate_series(days=7, seed=1)
    assert list(df.columns) == ["timestamp", "kwh"]
    assert len(df) == 7 * 24
    assert (df["kwh"] > 0).all()


def test_daily_total_counts_days():
    df = generate.generate_series(days=5, seed=1)
    daily = analysis.daily_total(df)
    assert len(daily) == 5


def test_hourly_profile_has_24_rows():
    df = generate.generate_series(days=10, seed=1)
    profile = analysis.hourly_profile(df)
    assert len(profile) == 24
    assert set(profile["hour"]) == set(range(24))


def test_detect_anomalies_flags_obvious_spike():
    df = generate.generate_series(days=10, seed=1)
    # Force a clear spike well above anything nearby.
    df.loc[100, "kwh"] = df["kwh"].max() * 5
    anomalies = analysis.detect_anomalies(df, z_thresh=3.0)
    assert (anomalies["timestamp"] == df.loc[100, "timestamp"]).any()
