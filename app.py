"""
Bangladesh Power Predictor - Streamlit app.

Run locally:   streamlit run app.py

Pages
  Load shedding   chance and expected MW of load shedding, per region
  Demand          daily electricity demand forecast
"""
from datetime import date

import pandas as pd
import streamlit as st

import app_data
from data_cleaning import REGIONS
from prediction import BASE_DIR, HORIZONS
from views import demand_view, shedding_view
from views.common import pretty

st.set_page_config(page_title="Bangladesh Power Predictor", page_icon="⚡", layout="wide")


def show_load_error(exc):
    st.error("The saved models could not be loaded.")
    st.write(f"`{exc.__class__.__name__}: {exc}`")
    st.markdown(
        "This usually means they were trained with different `scikit-learn` / `xgboost` versions than "
        "the ones installed. Install the versions in `requirements.txt`, or retrain "
        "(`python train_model.py` and `python train_shedding.py`, about 3 minutes each) and commit "
        "the new files in `models/`.")
    if st.button("Train the models now (several minutes)"):
        with st.spinner("Training ... keep this tab open."):
            app_data.retrain_models()
        st.rerun()


def main():
    sig = app_data.signature()
    try:
        clean, report = app_data.get_clean(sig)
        demand_bundle, shed_bundle = app_data.get_bundles(sig)
    except Exception as exc:  # missing file, or saved with different library versions
        show_load_error(exc)
        st.stop()

    with st.sidebar:
        st.title("⚡ Bangladesh Power Predictor")
        page = st.radio("Page", ["Load shedding", "Demand"], horizontal=True)
        region = st.selectbox("Region", REGIONS)
        days = st.radio("Forecast length", HORIZONS, index=HORIZONS.index(30),
                        format_func=lambda d: f"{d} days", horizontal=True)
        st.caption(f"Data covers {pretty(demand_bundle['data_start'])} to {pretty(demand_bundle['data_end'])}. "
                   f"{report['days_imputed']} missing days were filled by interpolation. "
                   f"Models trained {demand_bundle['trained_at'][:10]}.")

    st.title("Load shedding forecast" if page == "Load shedding" else "Electricity demand forecast")

    lag = (date.today() - clean.index.max().date()).days
    if lag > 14:
        st.warning(f"The data ends on {pretty(clean.index.max())}, {lag} days ago, so the forecast starts on "
                   f"{pretty(clean.index.max() + pd.Timedelta(days=1))} rather than today. "
                   "Add newer rows to `dataset/electricity.csv` and retrain to roll it forward.")

    app_data.warm_all_regions(sig)

    if page == "Load shedding":
        shedding_view.render(sig, clean, shed_bundle, region, days)
        files = shedding_view.downloads(sig, region, days)
        files[f"{region.lower()}_load_shedding_history.csv"] = (
            clean[f"{region}_shed"].rename("load_shedding_mw").rename_axis("date").to_csv())
        metrics_file = BASE_DIR / "models" / "shedding_metrics.csv"
    else:
        demand_view.render(sig, clean, demand_bundle, region, days)
        files = demand_view.downloads(sig, clean, demand_bundle, region, days)
        metrics_file = BASE_DIR / "models" / "model_metrics.csv"
    if metrics_file.exists():
        files[metrics_file.name] = metrics_file.read_text()

    with st.sidebar:
        st.markdown("**Downloads**")
        for name, text in files.items():
            st.download_button(name, text.encode("utf-8"), file_name=name, mime="text/csv", key=f"dl_{name}")


main()
