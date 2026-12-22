# Bangladesh Power Predictor

A Python + machine learning web app that forecasts, for Bangladesh's nine regions (Dhaka, Chattogram, Rajshahi, Mymensingh, Sylhet, Barishal, Rangpur, Cumilla, Khulna) over the next 7, 15, 30, 60 or 90 days:

- **Load shedding** (home page, `/`): the chance of load shedding each day and the expected megawatts cut.
- **Electricity demand** (`/demand`): the daily demand forecast.

It is a [Streamlit](https://streamlit.io) app: run it locally or deploy it free on Streamlit Community Cloud (see below).

## Load shedding

**What is predicted.** Load shedding is demand the grid could not supply, in MW (the dataset's `<Region>_load` column, which equals demand minus supply). For every region and future day the app gives:

- **Chance of load shedding**: the probability that at least 10 MW is cut that day (a "shedding day").
- **Expected load shedding (MW)**: the average outcome, zero days included, with a likely range (about 80%).
- A risk label (Low under 30%, Moderate 30 to 60%, High 60%+), expected shedding days, the worst expected day, and a regional comparison.

**Why it needs its own method.** Shedding is zero on many days and then jumps by hundreds of MW; it does not trend upward; it comes in spells that fade over weeks (the correlation between today and 30 days later is only about 0.13); and it is spread very unevenly (Mymensingh takes about 32% of all shedding with 8% of demand). So each region has its own models, and demand is only one of the inputs.

**Models per region.** Five regressors (Linear, Ridge, Random Forest, Gradient Boosting, XGBoost) for the expected MW and four classifiers (Logistic Regression, Random Forest, Gradient Boosting, XGBoost) for the chance. Inputs: shedding 1, 2, 3, 7, 14, 21 and 28 days earlier, 7, 28, 90 and 365-day averages, the demand forecast for the day, weekday, season and holidays.

**Forecast.** The regressor predicts a day ahead and feeds its own answer back in, as with demand. Because spells persist, the first weeks are anchored to the last 7 days: `expected = w x last-7-day level + (1 - w) x model path`, with `w = exp(-day / 20)`. Backtests showed this beats both a flat 7-day level and the raw model. The probability model reads its answer off the same path, and its output is recalibrated (the raw probabilities were over-confident: days it called 90% happened about 65% of the time).

**Validation.** Five 90-day periods (450, 360, 270, 180 and 90 days before the end of the data) are forecast using only earlier data, including a demand forecast made only from earlier data. The regressor with the lowest RMSE and the classifier with the lowest Brier score win for each region and are retrained on all history. Benchmarks are "the last 7 days continue" (MW) and "shedding days keep their share of the last 14 days" (chance).

### Load-shedding results

| Region | Days with shedding (all history) | Expected-MW model | RMSE (MW) | Benchmark RMSE | Chance model | Brier | Benchmark Brier | AUC |
|---|---|---|---|---|---|---|---|---|
| Dhaka | 26% | Linear Regression | 82 | 93 | Logistic Regression | 0.192 | 0.247 | 0.71 |
| Chattogram | 8% | Ridge Regression | 36 | 38 | Random Forest | 0.123 | 0.132 | 0.71 |
| Rajshahi | 12% | Ridge Regression | 58 | 62 | Logistic Regression | 0.121 | 0.136 | 0.62 |
| Mymensingh | 39% | XGBoost | 89 | 124 | Random Forest | 0.214 | 0.390 | 0.71 |
| Sylhet | 15% | Gradient Boosting | 33 | 37 | Logistic Regression | 0.148 | 0.169 | 0.69 |
| Barishal | 4% | Linear Regression | 22 | 23 | Random Forest | 0.090 | 0.089 | 0.48 |
| Rangpur | 20% | Ridge Regression | 54 | 59 | Logistic Regression | 0.175 | 0.237 | 0.72 |
| Cumilla | 22% | Linear Regression | 59 | 67 | Logistic Regression | 0.167 | 0.191 | 0.72 |
| Khulna | 12% | Ridge Regression | 79 | 84 | Random Forest | 0.158 | 0.158 | 0.59 |

Lower RMSE and Brier are better; AUC is 0.5 for a coin flip. Full numbers for every model are in `models/shedding_metrics.csv`.

**What the results say, honestly:**

- The expected-MW forecast beats the benchmark in all nine regions, by about 3% (Barishal) to 28% (Mymensingh).
- It helps most after the first month. Averaged over regions, the typical miss is 18 MW against 19 MW for the benchmark in days 1 to 7, 31 against 32 in days 8 to 30, and 72 against 86 in days 31 to 90. Within the first month, "the next days look like the last 7" is already close to the best available.
- The chance model is clearly better than its benchmark in seven regions and no better in Barishal and Khulna (Barishal has shedding on only about 4% of days), where the dashboard says so.
- Most shedding is caused by gas and coal shortages, plant outages and heat, which are not known in advance. Treat anything beyond about a month as a seasonal risk level, not a prediction of particular days.
- The "likely range" is about 80% by design; on test periods it held 80%, 78% and 85% of days for days 1 to 7, 8 to 30 and 31 to 90. It is wide because shedding is either on or off.
- The supplied data ends on 3 Aug 2026, in the middle of a severe spell (about 2,200 MW nationally, against a few hundred in earlier months). The forecast therefore starts high and fades. Add newer rows and retrain for a current forecast.

## What the demand part does

- Cleans the raw grid dataset (21 days filled in, see below).
- Trains five models per region: Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, XGBoost.
- Picks the best model for each region using a backtest on history the model never saw.
- Shows a dashboard with history, forecast, expected peak, a likely range, model performance, a regional comparison and CSV downloads.

## Quick start

Requires Python 3.12 (3.11+ should work).

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

The repository already contains trained models. They are loaded once and every region's 90-day forecast is cached, so changing the region or forecast length is instant (shorter forecasts are slices of the 90-day one; the models are causal, so this gives identical numbers).

`scikit-learn` and `xgboost` are pinned in `requirements.txt` to the versions the saved models were trained with, because pickled models are not guaranteed to load on other versions. If they cannot be loaded, the app says so and offers a "Train the models now" button (about 3 minutes per set). To retrain on purpose, run `python train_shedding.py` (load shedding) and/or `python train_model.py` (demand), then commit the new files in `models/`.

Run the tests with `pip install -r requirements-dev.txt` then `pytest`.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository (the `models/*.pkl` files are small enough to commit normally).
2. Go to https://share.streamlit.io, choose **Create app**, pick the repository and branch, and set the main file to `app.py`.
3. Under **Advanced settings** choose Python 3.12 and deploy.

The first start takes a few minutes while dependencies install (the XGBoost wheel is large). Redeploys happen automatically on every push.

## Project structure

```
Bangladesh-Power-Predictor/
├── app.py               Streamlit entry point (sidebar, routing, downloads)
├── app_data.py          cached loading of data, models and per-region forecasts
├── views/
│   ├── shedding_view.py load-shedding page
│   ├── demand_view.py   demand page
│   ├── charts.py        Plotly figure builders
│   └── common.py        colours and formatting helpers
├── prediction.py        demand features and day-by-day forecasting
├── shedding.py          load-shedding features, forecasting and serving
├── data_cleaning.py     loads and cleans the CSV (demand and shedding)
├── train_model.py       trains and compares the five demand models
├── train_shedding.py    trains and compares the load-shedding models
├── tests/               pytest checks (forecast shape, sanity, horizon slicing)
├── dataset/
│   ├── electricity.csv        your dataset
│   └── future_holidays.csv    optional upcoming holidays you can edit
├── models/
│   ├── shedding_models.pkl    best load-shedding models + test results
│   ├── shedding_metrics.csv   all load-shedding results, readable in Excel
│   ├── trained_models.pkl     best demand model per region + test results
│   └── model_metrics.csv      all demand results
├── .streamlit/config.toml
├── requirements.txt / requirements-dev.txt
```

## How it works

**Data preparation.** The CSV has 2,428 daily rows from 21 Nov 2019 to 3 Aug 2026. Twenty calendar dates were missing (the longest gap is 6 days, in July 2024) and one row (13 May 2026) was blank. These 21 days were filled by linear interpolation between neighbouring days and are flagged internally. Nothing was deleted: unusual days such as Eid and Victory Day are real, so they are kept.

**Features.** For each day the models see: demand 1, 2, 3, 7, 14, 21 and 28 days earlier; 7 and 28 day averages; demand around the same date one year earlier and how much demand has grown since; day of week (Friday and Saturday are the weekend); season; a time trend; and holiday type (national day, religious festival, Ramadan).

**Forecasting.** Each model predicts one day ahead. For longer forecasts it predicts tomorrow, adds that prediction to the history and uses it to predict the next day, repeating up to 90 times. Errors can build up, which is why the dashboard shows a likely range (plus or minus 1.28 x the model's test RMSE, an approximate 80% range).

**Choosing the best model.** For each region, the models are trained on data up to a cut-off, asked to forecast the next 90 days, and compared with what really happened. This is repeated for three cut-offs (270, 180 and 90 days before the end of the data) to cover different seasons. The model with the lowest average MAPE wins and is then retrained on all the data. A simple "average of the last four same weekdays" forecast is shown as a benchmark.

## Results (90-day backtest, three cut-offs)

| Region | Selected model | MAPE | MAE (MW) | RMSE (MW) | R² | Weekday-average benchmark MAPE |
|---|---|---|---|---|---|---|
| Dhaka | Ridge Regression | 12.3% | 503 | 675 | 0.45 | 20.2% |
| Chattogram | Ridge Regression | 7.9% | 101 | 134 | 0.47 | 16.3% |
| Rajshahi | Linear Regression | 7.7% | 99 | 142 | 0.75 | 18.8% |
| Mymensingh | Ridge Regression | 9.7% | 104 | 141 | 0.55 | 17.6% |
| Sylhet | Linear Regression | 9.9% | 48 | 67 | 0.69 | 29.9% |
| Barishal | Linear Regression | 9.2% | 33 | 50 | 0.68 | 26.0% |
| Rangpur | Linear Regression | 7.8% | 65 | 88 | 0.69 | 14.3% |
| Cumilla | Ridge Regression | 9.9% | 121 | 164 | 0.64 | 27.1% |
| Khulna | Ridge Regression | 8.0% | 124 | 171 | 0.70 | 19.6% |

MAPE is the average percentage error, MAE the average miss in MW, RMSE penalises big misses, and R² is 1.0 for a perfect fit.

**What the results say, honestly:**

- Every selected model beats the simple benchmark, by a wide margin.
- Linear and Ridge Regression won all nine regions. Random Forest, Gradient Boosting and XGBoost did not win any. Tree models cannot extrapolate a rising trend, and recursive forecasting depends on that. Linear models handle it better. This is a good point to explain in a demo.
- A 90-day forecast of daily demand is inherently uncertain. Errors of roughly 8 to 12% on individual days are normal here; Dhaka is the hardest because its daily figures swing the most. Forecasts are best read as a level and a shape, not an exact daily number.
- Real temperature is the biggest missing driver. It is not available in the future, so it is not used.

## Limitations

- The dataset has nine regional series, not figures for each city inside a region. The app forecasts regions only.
- In 2019 and early 2020, regional figures look like a fixed share of the national total (Barishal and Rangpur are identical every day in 2019), so the early history carries less information.
- The forecast starts the day after the last row in `dataset/electricity.csv` (4 Aug 2026 for the supplied file), not today's date. Add newer rows to the CSV and run `python train_model.py` to roll it forward.
- Future Ramadan and Eid dates are not known to the model. Add them to `dataset/future_holidays.csv` (columns `date`, `holiday_cat`: 1 national day, 2 religious festival, 3 Ramadan). The supplied file lists only fixed-date national days.
- Demand is the daily evening-peak figure in MW as recorded in the dataset.
- Missing days are filled by interpolation for load shedding as well as demand; interpolated shedding is an estimate, not a record.
- Load-shedding forecasts for the nine regions are made separately, so the regional figures add up to a national figure but are not forced to.

## Ideas for improvement

- Add weather forecasts as a feature.
- Add a direct multi-day model instead of recursive forecasting. (Tried for load shedding; it was no better than the benchmark, so it was not kept.)
- Add fuel and plant-availability data (gas and coal supply, plant outages) as inputs for load shedding; they drive most of it.
- Tune model settings per region.
- Add user-uploaded CSVs.
- Add scheduled retraining (for example a GitHub Action) so the forecast keeps rolling forward.

## Tech

Python, pandas, scikit-learn, XGBoost, Streamlit, Plotly.
