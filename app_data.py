"""
app_data.py
-----------
Cached data access for the Streamlit app.

Streamlit re-runs the whole script on every click, so everything expensive is cached:
  * st.cache_resource : the trained models (loaded once per server process)
  * st.cache_data     : the cleaned dataset and each region's 90-day forecasts

Cache keys include a "signature" built from the modified times of the dataset and
model files, so replacing a file (new data, retrained models) refreshes the app
without a manual cache clear.
"""
import streamlit as st

from data_cleaning import DATA_PATH, FUTURE_HOLIDAYS_PATH, REGIONS, clean_data
from prediction import MAX_HORIZON, MODEL_PATH, forecast_path, load_bundle
from shedding import SHED_MODEL_PATH, load_shed_bundle, shedding_path


def signature():
    """Changes whenever the data, holidays or model files change."""
    paths = (DATA_PATH, FUTURE_HOLIDAYS_PATH, MODEL_PATH, SHED_MODEL_PATH)
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)


@st.cache_data(show_spinner=False)
def get_clean(sig):
    return clean_data()          # (DataFrame, report dict)


@st.cache_resource(show_spinner="Loading models ...")
def get_bundles(sig):
    return load_bundle(), load_shed_bundle()


@st.cache_data(show_spinner=False)
def demand_path(sig, region):
    """90-day demand forecast (predicted / lower / upper). Shorter horizons are slices of it."""
    clean, _ = get_clean(sig)
    demand_bundle, _ = get_bundles(sig)
    return forecast_path(demand_bundle, clean, region, MAX_HORIZON)


@st.cache_data(show_spinner=False)
def shedding_forecast(sig, region):
    """90-day load-shedding forecast; reuses the cached demand forecast as an input."""
    clean, _ = get_clean(sig)
    _, shed_bundle = get_bundles(sig)
    dem = demand_path(sig, region)["predicted"]
    return shedding_path(shed_bundle, clean, region, dem)


def warm_all_regions(sig):
    """Compute (once) the forecasts every region needs for the comparison tables."""
    for r in REGIONS:
        shedding_forecast(sig, r)    # also fills demand_path for the region


def retrain_models():
    """Last-resort recovery if the saved models cannot be loaded. Slow (several minutes)."""
    import train_model
    import train_shedding
    train_model.main()
    train_shedding.main()
    st.cache_resource.clear()
    st.cache_data.clear()
