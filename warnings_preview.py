"""Stand-alone preview of the Warnings view. Start it with:

    python -m streamlit run warnings_preview.py --server.address=127.0.0.1

It needs only heatmap_support.py and the two warnings_* modules, so it runs even
while dashboard.py is incomplete. Like dashboard.py it is read-only: it never
starts the sensor simulation.
"""
from pathlib import Path

import streamlit as st

from heatmap_support import FLOORPLANS, read_session_room_sensors, resolve_room_temperatures
from warnings_support import measured_only
from warnings_view import render_header, render_warnings

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Warnings preview", layout="wide")
st.title("Room sensor monitor · Warnings preview")

with st.sidebar:
    st.header("Data")
    if st.button("Rescan session folders"):
        st.rerun()
    sessions = sorted((ROOT / "output" / "sessions").glob("*/latest.json"), reverse=True)
    options = ["Built-in demo values"] + [str(p.relative_to(ROOT)) for p in sessions]
    choice = st.selectbox("Source", options, key="preview_source")
    plan_name = st.selectbox("Floorplan", list(FLOORPLANS.keys()), key="preview_plan")
    stress = st.checkbox("Simulate problems (wet bathroom, dusty kitchen)", value=False)
    interval = st.selectbox("Refresh interval (seconds)", [1, 2, 5], index=1)
    st.caption("Live data: run `python run.py config/house_heatmap_live.json` first.")


@st.fragment(run_every=interval)
def show() -> None:
    live = {}
    use_live = choice != options[0]
    if use_live:
        live = read_session_room_sensors(ROOT / choice)
    sensors = resolve_room_temperatures(None, plan_name=plan_name, live_session_sensors=live)
    if use_live:
        sensors = measured_only(sensors)   # estimated/demo values must not raise warnings
    if stress:
        for sensor in sensors:
            if sensor["room"] == "Bathroom":
                sensor["humidity"] = 88.0
            if sensor["room"] == "Kitchen":
                sensor["particle_count"] = 62.0

    if use_live:
        live_rooms = sum(1 for s in sensors if s["temp"] is not None)
        st.caption(f"{live_rooms}/{len(sensors)} rooms with a live temperature; "
                   "anything not measured is shown as —.")
    else:
        st.caption("Built-in demo values: fixed numbers, not measurements.")
    render_header(sensors)
    st.divider()
    render_warnings(sensors)


show()
