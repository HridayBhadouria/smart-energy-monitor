# ⚡ Smart Energy Monitor

A small data-science project that analyses household electricity usage, spots
unusual consumption and **forecasts the next 24 hours** — with a CLI and an
interactive Streamlit dashboard. It ships with a generator that synthesises a
realistic dataset, so it works out of the box without a real smart meter.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

> Built as a second-year Computer Science project to practise the data workflow
> end to end: generate → clean → analyse → model → visualise.

## ✨ What it does

- 📊 **Summarises** usage (totals, averages, peak, daily and hourly patterns).
- 🚨 **Detects anomalies** with a rolling z-score (catches spikes like a heater left on).
- 🔮 **Forecasts** the next 24 hours using cyclical time features + linear regression, scored against a held-out backtest (MAE / RMSE).
- 🖥️ **Dashboard** (Streamlit + Altair) and a **CLI** for the same features.
- ✅ **Tested** with pytest and wired to **GitHub Actions CI**.

## 🧰 Tech

Python · pandas · NumPy · scikit-learn · Streamlit · Altair · pytest

## 🚀 Quick start

```bash
python -m venv .venv && .venv\Scripts\activate    # Windows
pip install -r requirements.txt

# generate a dataset, then explore it from the command line
python -m energy.cli generate --days 90
python -m energy.cli analyze
python -m energy.cli forecast --hours 24

# or launch the dashboard
streamlit run app.py
```

## 🧠 How the forecast works

Electricity demand is mostly a function of *time*, so each hour is described by
cyclical features — `sin`/`cos` of hour-of-day and day-of-week, plus a weekend
flag. A linear regression learns the typical pattern; the model is backtested on
the last 48 hours before predicting forward. Simple, fast and easy to explain —
and it comfortably beats a "same as yesterday" baseline on this data.

## 🗺️ Roadmap

- [ ] Ingest real CSV exports from a smart meter / energy provider
- [ ] Add gradient-boosted and seasonal-naive models and compare them
- [ ] Cost estimates from a configurable tariff
- [ ] Email/Telegram alert when projected daily usage is unusually high

## 📄 License

MIT — see [LICENSE](LICENSE).
