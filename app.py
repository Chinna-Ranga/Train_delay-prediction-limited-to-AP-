
import os
from datetime import datetime, date
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AP Railway Delay Prediction", page_icon="🚆", layout="wide")
st.title("🚆 Andhra Pradesh Railway Delay Prediction")
st.caption("Historical ML prototype • AP station boundary • September 2024 training data")

@st.cache_resource
def load_models():
    classifier = joblib.load("ap_delay_classifier.joblib")
    regressors = joblib.load("ap_delay_regressors.joblib")
    return classifier, regressors

@st.cache_data
def load_data():
    return (
        pd.read_csv("ap_train.csv"),
        pd.read_csv("ap_scheduled_route_stops.csv"),
        pd.read_csv("ap_stations.csv"),
        pd.read_csv("ap_test.csv"),
    )

classifier_bundle, regression_bundle = load_models()
train, schedule, stations, test = load_data()
classifier = classifier_bundle["model"]
arrival_model = regression_bundle["arrival"]
departure_model = regression_bundle["departure"]
features = classifier_bundle["features"]

def to_minutes(value):
    try:
        t = datetime.strptime(str(value).strip(), "%I:%M %p")
        return t.hour * 60 + t.minute
    except Exception:
        return np.nan

c1, c2, c3, c4 = st.columns(4)
c1.metric("AP stations", f"{stations.station.nunique():,}")
c2.metric("Scheduled AP trains", f"{schedule.trainNumber.nunique():,}")
c3.metric("Training observations", f"{len(train):,}")
c4.metric("Held-out test observations", f"{len(test):,}")

st.info("Predictions are estimates from historical September 2024 data. This app is not connected to NTES or live railway feeds.")

train_options = sorted(schedule.trainNumber.astype(str).unique())
selected_train = st.selectbox("Select train number", train_options)
route = schedule[schedule.trainNumber.astype(str) == selected_train].copy()
route = route.sort_values("stnSerialNumber")
if route.empty:
    st.warning("No AP scheduled stops found for this train.")
    st.stop()

route["display"] = route["station_code"].astype(str) + " — " + route["station_name"].astype(str)
selected_display = st.selectbox("Select an Andhra Pradesh station", route["display"].tolist())
row = route[route.display == selected_display].iloc[0]
train_name = str(row.trainName)

st.subheader(f"Train {selected_train} — {train_name}")
st.write(f"Prediction station: **{row.station_name} ({row.station_code})**")

previous_rows = route[route.stnSerialNumber < row.stnSerialNumber]
previous_station = str(previous_rows.iloc[-1].station_code) if not previous_rows.empty else None
serial = int(row.stnSerialNumber)
distance = float(row.distance) if pd.notna(row.distance) else 0.0
prev_distance = 0.0
if not previous_rows.empty and pd.notna(previous_rows.iloc[-1].distance):
    prev_distance = max(0.0, distance - float(previous_rows.iloc[-1].distance))

with st.expander("Known information before the selected station", expanded=True):
    if previous_station:
        st.caption(f"Previous AP scheduled stop: {previous_station}. Enter observed delays available before the selected station.")
        col_a, col_b = st.columns(2)
        prev_arr = col_a.number_input("Previous AP stop arrival delay (minutes)", value=0.0, step=1.0)
        prev_dep = col_b.number_input("Previous AP stop departure delay (minutes)", value=0.0, step=1.0)
    else:
        st.caption("This is the first AP stop in the available route sequence; previous AP-stop delays are unavailable.")
        prev_arr, prev_dep = np.nan, np.nan

travel_date = st.date_input("Travel date", value=date.today())
if travel_date.year != 2024 or travel_date.month != 9:
    st.warning("The model was trained only on September 2024 observations. Predictions for other months/years are extrapolations and may be unreliable.")
record = pd.DataFrame([{
    "train": int(selected_train),
    "station": str(row.station_code),
    "trainName": train_name,
    "prev_station_code": previous_station if previous_station else np.nan,
    "stnSerialNumber": serial,
    "sch_arr_min": to_minutes(row.arrivalTime),
    "sch_dep_min": to_minutes(row.departureTime),
    "prev_arr_delay_min": prev_arr,
    "prev_dep_delay_min": prev_dep,
    "distance": distance,
    "distance_from_prev_AP_station_km": prev_distance if previous_station else np.nan,
    "day_of_week": travel_date.weekday(),
    "month": travel_date.month
}])[features]

if st.button("Predict arrival & departure delays", type="primary", use_container_width=True):
    arrival_est = float(arrival_model.predict(record)[0])
    departure_est = float(departure_model.predict(record)[0])
    probability = float(classifier.predict_proba(record)[0, 1])
    a, b, c = st.columns(3)
    a.metric("Estimated arrival delay", f"{arrival_est:+.0f} min")
    b.metric("Estimated departure delay", f"{departure_est:+.0f} min")
    c.metric("Probability of arrival delay >15 min", f"{probability:.1%}")
    st.write("**Arrival classification:** " + ("More than 15 minutes late" if probability >= 0.5 else "Within 15 minutes / early"))
    st.caption("Negative estimates indicate an early arrival/departure. These are model estimates, not live status or guaranteed timings.")

st.subheader("Scheduled AP stops for this train")
st.dataframe(
    route[["stnSerialNumber", "station_code", "station_name", "arrivalTime", "departureTime", "distance"]],
    use_container_width=True, hide_index=True
)
st.subheader("Model evaluation")
with open("model_metrics.json", "r", encoding="utf-8") as f:
    model_metrics = __import__("json").load(f)
st.write("Arrival/departure regression metrics on the chronological held-out test period:")
st.json(model_metrics.get("regression_test", {}))
st.caption("Departure delay was reconstructed from scheduled and actual departure clock times because the supplied dep_delay column duplicates arr_delay exactly. Departure regression is provisional, especially for delays exceeding 24 hours.")

with st.expander("Dataset and model limitations"):
    st.markdown("""
    - Training period: 1–24 September 2024; test period: 25–30 September 2024.
    - Predictions are restricted to scheduled AP station stops.
    - Through trains are included only for their AP stops.
    - The previous-stop feature means previous AP stop, not necessarily the immediately preceding physical stop.
    - Only one month of historical data is available; performance across seasons and current timetables is not established.
    - No live railway feed is connected.
    """)

st.download_button("Download AP station list", stations.to_csv(index=False), "ap_stations.csv", "text/csv")
