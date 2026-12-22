"""
prediction.py
-------------
Feature engineering + multi-day demand forecasting.

How forecasting works:
  The models predict ONE day ahead using yesterday's demand, last week's demand,
  recent averages, the day of week, the season and holidays.  To forecast 30 or
  90 days we do it "recursively": predict tomorrow, add that prediction to the
  history, then use it to predict the day after, and so on.
  Errors can build up over long horizons, so the dashboard shows an
  uncertainty band that comes from real validation errors.

Forecasts are causal (day N never depends on days after N), so a 90-day forecast
already contains every shorter forecast as its first N days. The app therefore
computes 90 days once per region and slices it.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_cleaning import load_future_holidays

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "trained_models.pkl"

LAGS = [1, 2, 3, 7, 14, 21, 28]
MAX_LOOKBACK = 392          # ~1 year of history is needed for the "same time last year" features
HORIZONS = [7, 15, 30, 60, 90]
MAX_HORIZON = max(HORIZONS)
BAND_Z = 1.28               # ~80% interval assuming roughly normal errors

FEATURE_NAMES = (
    [f"lag_{k}" for k in LAGS]
    + ["roll_mean_7", "roll_mean_28", "roll_std_7"]
    + ["last_year_level", "yoy_growth"]
    + ["dow", "is_friday", "is_saturday"]
    + ["month_sin", "month_cos", "doy_sin", "doy_cos", "trend_days"]
    + ["hol_national", "hol_religious", "hol_ramadan"]
)
TREND_ORIGIN = pd.Timestamp("2019-11-21")


def calendar_features(date):
    """Weekday + season features shared by the demand and load-shedding models."""
    dow = date.dayofweek                          # Monday=0 ... Sunday=6
    doy = date.dayofyear
    return [
        dow, int(dow == 4), int(dow == 5),        # Bangladesh weekend: Fri, Sat
        np.sin(2 * np.pi * date.month / 12), np.cos(2 * np.pi * date.month / 12),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
    ]


def holiday_features(holiday_cat):
    """One-hot holiday type: national day, religious festival, Ramadan."""
    return [int(holiday_cat == 1), int(holiday_cat == 2), int(holiday_cat == 3)]


def feature_row(history, date, holiday_cat):
    """
    Build the feature vector for `date`, using only demand values BEFORE it.
    `history` is a 1-D numpy array of past daily demand, oldest first.
    """
    h = history
    row = [h[-k] for k in LAGS]
    last7, last28 = h[-7:], h[-28:]
    row += [last7.mean(), last28.mean(), last7.std()]
    # Same calendar period one year ago (7-day window centred 364 days back)
    # and how much higher/lower the last 28 days are than a year earlier.
    ly = h[-367:-360].mean() if len(h) >= 367 else last28.mean()
    ly28 = h[-392:-364].mean() if len(h) >= 392 else last28.mean()
    row += [ly, last28.mean() / ly28]
    row += calendar_features(date)
    row += [(date - TREND_ORIGIN).days]
    row += holiday_features(holiday_cat)
    return row


def build_training_frame(series, holiday_cat):
    """Feature matrix X and target y for every day that has enough history."""
    values = series.to_numpy(dtype=float)
    idx = series.index
    hol = holiday_cat.reindex(idx).fillna(0).astype(int).to_numpy()
    X, y, dates = [], [], []
    for i in range(MAX_LOOKBACK, len(values)):
        X.append(feature_row(values[:i], idx[i], hol[i]))
        y.append(values[i])
        dates.append(idx[i])
    return (pd.DataFrame(X, columns=FEATURE_NAMES, index=pd.DatetimeIndex(dates)),
            pd.Series(y, index=pd.DatetimeIndex(dates), name="y"))


def recursive_forecast(model, history, start_date, days, holiday_lookup=None):
    """
    Forecast `days` days starting on `start_date`.

    history        : pandas Series of past demand ending the day before start_date
    holiday_lookup : dict {Timestamp: holiday_cat} for the future dates
    """
    holiday_lookup = holiday_lookup or {}
    buf = list(history.to_numpy(dtype=float)[-MAX_LOOKBACK:])
    out_dates = pd.date_range(start_date, periods=days, freq="D")
    preds = []
    for d in out_dates:
        x = pd.DataFrame([feature_row(np.array(buf), d, holiday_lookup.get(d, 0))],
                         columns=FEATURE_NAMES)
        p = float(model.predict(x)[0])
        preds.append(p)
        buf.append(p)
        buf.pop(0)
    return pd.Series(preds, index=out_dates, name="predicted")


# ----------------------------------------------------------------------------
# Loading models + serving forecasts to the app
# ----------------------------------------------------------------------------
def single_threaded(model):
    """Inference makes one-row predictions in a loop; thread pools only add overhead."""
    if "n_jobs" in model.get_params(deep=False):
        model.set_params(n_jobs=1)
    return model


def load_bundle(path=MODEL_PATH):
    """Load the trained demand models (raises if missing or built with other library versions)."""
    bundle = joblib.load(path)
    for info in bundle["regions"].values():
        single_threaded(info["model"])
    return bundle


def future_holiday_lookup():
    return {pd.Timestamp(k): v for k, v in load_future_holidays().items()}


def band_mw(bundle, region):
    """Half-width of the ~80% likely range, from the model's real test error."""
    return BAND_Z * bundle["regions"][region]["rmse"]


def forecast_path(bundle, clean_df, region, days=MAX_HORIZON, holidays=None):
    """
    Day-by-day demand forecast as a DataFrame indexed by date with columns
    predicted, lower, upper (all MW). Starts the day after the last row of data.
    """
    info = bundle["regions"][region]
    series = clean_df[f"{region}_demand"]
    start = series.index.max() + pd.Timedelta(days=1)
    hol = future_holiday_lookup() if holidays is None else holidays
    fc = recursive_forecast(info["model"], series, start, days, hol)
    band = band_mw(bundle, region)
    return pd.DataFrame({"predicted": fc,
                         "lower": (fc - band).clip(lower=0),
                         "upper": fc + band})


def summarise_forecast(path, band):
    """Headline numbers for a forecast DataFrame (any length)."""
    peak_date = path["predicted"].idxmax()
    return {
        "start": str(path.index[0].date()),
        "end": str(path.index[-1].date()),
        "peak": {"date": str(peak_date.date()),
                 "mw": round(float(path["predicted"].max()), 1),
                 "mw_upper": round(float(path["upper"].max()), 1)},
        "average_mw": round(float(path["predicted"].mean()), 1),
        "lowest_mw": round(float(path["predicted"].min()), 1),
        "band_mw": round(float(band), 1),
    }


def forecast_region(bundle, clean_df, region, days):
    """Forecast + summary as one plain dict (handy for scripts and tests)."""
    path = forecast_path(bundle, clean_df, region, days)
    out = {"region": region, "model": bundle["regions"][region]["best_model"]}
    out.update(summarise_forecast(path, band_mw(bundle, region)))
    out.update({
        "dates": [str(d.date()) for d in path.index],
        "predicted": [round(v, 1) for v in path["predicted"]],
        "lower": [round(v, 1) for v in path["lower"]],
        "upper": [round(v, 1) for v in path["upper"]],
    })
    return out


if __name__ == "__main__":
    # Quick command-line test:  python prediction.py
    from data_cleaning import clean_data
    data, _ = clean_data()
    res = forecast_region(load_bundle(), data, "Dhaka", 7)
    for d, p in zip(res["dates"], res["predicted"]):
        print(d, p)
