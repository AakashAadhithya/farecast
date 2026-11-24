"""Estimate a trip: pick areas, a time and passengers; see fare, time, ranges and why."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st

from farecast_ui.api import ApiError
from farecast_ui.charts import factors_chart
from farecast_ui.fmt import usd, usd_md
from farecast_ui.session import get_api, get_zones, show_error

NEW_YORK = ZoneInfo("America/New_York")


def default_pickup_time() -> datetime:
    """Now in New York, rounded up to the next five minutes."""
    now = datetime.now(NEW_YORK) + timedelta(minutes=5)
    return now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)


st.title("Estimate a trip")
st.caption(
    "Expected NYC yellow-taxi fare before tip and trip time, with a likely range, "
    "learned from real TLC trip records."
)

api = get_api()
try:
    zones = get_zones()
except ApiError as err:
    show_error(err, "Taxi areas could not be loaded")
    st.stop()

labels = {z["id"]: f"{z['name']} ({z['borough']})" for z in zones}
start = default_pickup_time()

with st.form("trip"):
    left, right = st.columns(2)
    pickup = left.selectbox(
        "Pickup area",
        options=list(labels),
        format_func=labels.get,
        index=None,
        placeholder="Type to search, e.g. Times Sq",
        key="pickup",
    )
    dropoff = right.selectbox(
        "Drop-off area",
        options=list(labels),
        format_func=labels.get,
        index=None,
        placeholder="Type to search, e.g. JFK",
        key="dropoff",
    )
    day = left.date_input("Pickup date", value=start.date(), key="day")
    clock = right.time_input("Pickup time (New York)", value=start.time(), step=300, key="clock")
    passengers = st.number_input("Passengers", min_value=1, max_value=6, value=1, key="pax")
    submitted = st.form_submit_button("Estimate fare and time", type="primary")

if submitted:
    st.session_state.pop("result", None)
    st.session_state.pop("feedback_done", None)
    if pickup is None or dropoff is None:
        st.warning("Choose both a pickup and a drop-off area from the lists.")
    else:
        trip = {
            "pickup_zone_id": int(pickup),
            "dropoff_zone_id": int(dropoff),
            "pickup_datetime": datetime.combine(day, clock).strftime("%Y-%m-%dT%H:%M:%S"),
            "passenger_count": int(passengers),
        }
        with st.spinner("Estimating..."):
            try:
                st.session_state["result"] = api.predict(trip)
            except ApiError as err:
                show_error(err, "No estimate this time")

result = st.session_state.get("result")
if result:
    st.subheader(f"{result['pickup_zone']} to {result['dropoff_zone']}")
    fare, duration = result["fare"], result["duration"]
    m1, m2 = st.columns(2)
    m1.metric(
        "Fare before tip",
        usd(fare["estimate"]),
        border=True,
        help="Meter fare plus surcharges, tolls and fees; tip not included.",
    )
    m1.caption(f"Usually **{usd_md(fare['low'])} to {usd_md(fare['high'])}**")
    m2.metric("Trip time", f"{duration['estimate']:.0f} min", border=True)
    m2.caption(f"Usually **{duration['low']:.0f} to {duration['high']:.0f} min**")

    if result.get("explanation"):
        st.markdown("#### Why this price")
        st.caption(
            f"A typical trip starts from about {usd_md(result['fare_baseline'])}. "
            "These parts of your trip move the fare up or down:"
        )
        st.altair_chart(factors_chart(result["explanation"]), width="stretch")
    st.caption(
        f"Model version {result.get('model_version') or 'unknown'} · "
        f"run {(result.get('model_run_id') or 'unknown')[:12]} · "
        f"answered in {result['latency_ms']:.0f} ms"
    )

    st.markdown("#### Took this trip?")
    if st.session_state.get("feedback_done"):
        st.success(st.session_state["feedback_done"], icon=":material/check_circle:")
    else:
        with st.form("feedback"):
            a, b = st.columns(2)
            actual = a.number_input(
                "Fare you paid, before tip ($)",
                min_value=0.0,
                max_value=1000.0,
                value=None,
                step=0.5,
                key="actual_fare",
            )
            minutes = b.number_input(
                "Trip time (minutes, optional)",
                min_value=0.0,
                max_value=600.0,
                value=None,
                step=1.0,
                key="actual_minutes",
            )
            sent = st.form_submit_button("Send actual fare")
        st.caption("Reporting the real fare helps FareCast notice when its estimates drift.")
        if sent:
            if not actual or actual <= 0:
                st.warning("Enter the fare you paid, between \\$1 and \\$1,000.")
            else:
                try:
                    res = api.feedback(result["prediction_id"], float(actual), minutes)
                    st.session_state["feedback_done"] = (
                        f"Saved. Our estimate was off by {usd_md(res['fare_error'])} on this trip. "
                        "Thank you!"
                    )
                    st.rerun()
                except ApiError as err:
                    show_error(err, "Your fare was not saved")
