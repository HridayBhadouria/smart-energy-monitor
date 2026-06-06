"""Command-line interface: generate data, analyse it, or forecast ahead.

Examples:
    python -m energy.cli generate --days 90
    python -m energy.cli analyze
    python -m energy.cli forecast --hours 24
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import analysis, forecast, generate

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "energy.csv"


def _cmd_generate(args: argparse.Namespace) -> None:
    df = generate.generate_series(days=args.days)
    out = generate.save_csv(df, DATA_PATH)
    print(f"Generated {len(df)} hourly readings -> {out}")


def _cmd_analyze(args: argparse.Namespace) -> None:
    df = analysis.load_readings(DATA_PATH)
    s = analysis.summary(df)
    print("Summary")
    for k, v in s.items():
        print(f"  {k:<10} {v}")
    anomalies = analysis.detect_anomalies(df, z_thresh=args.z)
    print(f"\nAnomalies (|z| >= {args.z}): {len(anomalies)}")
    print(anomalies.head(10).to_string(index=False))


def _cmd_forecast(args: argparse.Namespace) -> None:
    df = analysis.load_readings(DATA_PATH)
    result = forecast.train_and_forecast(df, horizon=args.hours)
    print(f"Backtest  MAE={result.mae}  RMSE={result.rmse}")
    print(f"\nNext {args.hours} hours:")
    print(result.predictions.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="energy", description="Smart Energy Monitor")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create a synthetic dataset")
    g.add_argument("--days", type=int, default=60)
    g.set_defaults(func=_cmd_generate)

    a = sub.add_parser("analyze", help="summarise data and list anomalies")
    a.add_argument("--z", type=float, default=3.0, help="anomaly z-score threshold")
    a.set_defaults(func=_cmd_analyze)

    f = sub.add_parser("forecast", help="predict the next N hours")
    f.add_argument("--hours", type=int, default=24)
    f.set_defaults(func=_cmd_forecast)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
