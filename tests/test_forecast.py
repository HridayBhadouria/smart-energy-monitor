import numpy as np

from energy import forecast, generate


def test_build_features_columns():
    df = generate.generate_series(days=3, seed=1)
    feats = forecast.build_features(df["timestamp"])
    assert list(feats.columns) == ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
    assert len(feats) == len(df)


def test_forecast_returns_horizon_rows_and_finite_metrics():
    df = generate.generate_series(days=30, seed=1)
    result = forecast.train_and_forecast(df, horizon=24)
    assert len(result.predictions) == 24
    assert list(result.predictions.columns) == ["timestamp", "predicted_kwh"]
    assert np.isfinite(result.mae) and np.isfinite(result.rmse)
    assert result.mae >= 0


def test_forecast_timestamps_follow_history():
    df = generate.generate_series(days=10, seed=1)
    result = forecast.train_and_forecast(df, horizon=6)
    assert (result.predictions["timestamp"] > df["timestamp"].max()).all()
