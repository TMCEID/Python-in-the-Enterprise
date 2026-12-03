"""A read-only Streamlit page. Start it with `python -m streamlit run dashboard.py`.

Never import or call simulate_sensors here: UI reruns must not own acquisition.
The only retained data is one bounded, last-good snapshot per browser session.
"""
from datetime import datetime, timezone
from pathlib import Path
import sys

import streamlit as st
import streamlit.components.v1 as components

from dashboard_support import (
    build_channel_snapshot,
    chart_columns,
    freshness,
    list_session_channels,
    read_snapshot,
)
from heatmap_support import (
    FLOORPLANS,
    METRIC_META,
    metric_extrema,
    read_session_room_sensors,
    render_interactive_heatmap_html,
    resolve_room_temperatures,
)
from temperature_prediction import (
    DEFAULT_MODEL_PATH,
    predict_dashboard_rooms,
    train_from_generators,
)
from temperature_prediction.features import _parse_iso_time
from warnings_view import render_warnings_section

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Room sensors", layout="wide")
st.title("Room sensor monitor")
st.caption("Read-only dashboard · multi-sensor telemetry · calculations supplied by the collector")

# A new session appears after a full rerun. Do not silently switch the chosen run.
with st.sidebar:
    st.header("Data and display")
    if st.button("Rescan session folders"):
        st.rerun()
    candidates = [ROOT / "data" / "dashboard_demo.json"]
    candidates += sorted((ROOT / "output" / "sessions").glob("*/latest.json"), reverse=True)
    candidates += sorted((ROOT / "output").glob("*.latest.json"))
    supplied_path = sys.argv[1] if len(sys.argv) == 2 else ""
    options = ["Custom path"] + [str(p.relative_to(ROOT)) for p in candidates]
    default_idx = 0 if supplied_path else (2 if len(options) > 2 else 1)
    choice = st.selectbox("Snapshot source", options, index=default_idx, key="snapshot_choice")
    if choice == "Custom path":
        text = st.text_input("Snapshot path", value=supplied_path, key="snapshot_path")
        path = (ROOT / Path(text).expanduser()).resolve() if text.strip() else None
    else:
        path = (ROOT / choice).resolve()
    st.caption("Relative paths start beside dashboard.py. Custom paths can be absolute.")
    paused = st.checkbox("Pause display updates", key="paused")
    interval = st.selectbox("Refresh interval (seconds)", [1, 2, 5], key="refresh_seconds")
    refresh_once = st.button("Read once now")
    show_average = st.checkbox("Show moving average", value=True, key="show_average")
    show_trend = st.checkbox("Show linear trend", value=True, key="show_trend")

    st.divider()
    st.header("Thermal floorplan")
    show_heatmap = st.checkbox("Show whole-house environmental map", value=True, key="show_heatmap")
    plan_choice = st.selectbox("Floorplan layout", list(FLOORPLANS.keys()), key="heatmap_plan")
    show_sensor_labels = st.checkbox("Show room names & values", value=True, key="show_sensor_labels")

    st.divider()
    st.header("AI temperature prediction")
    show_ai = st.checkbox("Show AI prediction & low-temperature warnings", value=True,
                           key="show_ai_prediction")
    ai_low_threshold = st.number_input(
        "Low temperature warning below (°C)",
        min_value=-50.0,
        max_value=50.0,
        value=19.0,
        step=0.5,
        key="ai_low_threshold",
    )
    if st.button("Retrain AI model on generators", key="ai_retrain_btn"):
        _, gen_metrics = train_from_generators(save_path=DEFAULT_MODEL_PATH)
        st.success(f"AI model retrained (eval MAE: {gen_metrics['mae']:.3f} °C)")
    st.caption("Pause affects this browser only. It does not stop the collector.")

# Changing the source must never show cached data from a different session.
if st.session_state.get("active_path") != str(path):
    st.session_state.active_path = str(path)
    st.session_state.last_good = None
    st.session_state.read_problem = None
    st.session_state.prev_room_temps = {}
if refresh_once:
    st.session_state.read_once = True


def number_text(value, digits=3):
    """Display undefined statistics as a dash, not as a numerical zero."""
    return "—" if value is None else f"{value:.{digits}f}"


def render_house_heatmap(snapshot: dict):
    """Render the whole-house 2.5D environmental heatmap linked to the top metric."""
    st.divider()
    series = snapshot["series"]
    active_metric = series.get("metric", "temperature")
    selected_room = series.get("room", "Living Room")
    meta = METRIC_META.get(active_metric, METRIC_META["temperature"])
    val_key = "temp" if active_metric == "temperature" else active_metric

    st.subheader(f"Whole-house environmental map — {meta['label']} [{meta['unit']}]")

    prev_temps = st.session_state.get("prev_room_temps", {})
    live_sensors = read_session_room_sensors(path)
    sensors = resolve_room_temperatures(
        snapshot,
        plan_name=plan_choice,
        previous_temps=prev_temps,
        live_session_sensors=live_sensors,
    )
    st.session_state.prev_room_temps = {s["room"]: s["temp"] for s in sensors}

    live_count = sum(1 for s in sensors if s["is_live"])
    total_count = len(sensors)
    if live_count == total_count:
        st.success(f"Multi-sensor stream active: {live_count}/{total_count} rooms receiving live collector data (raw.jsonl)")
    else:
        st.info(
            f"Single-sensor mode: {live_count}/{total_count} live sensor(s) active · "
            "Run `run.py config/house_heatmap_live.json` and select its session in Snapshot source for all 5 live sensors."
        )

    highest, lowest, spread = metric_extrema(sensors, active_metric)
    k1, k2, k3 = st.columns(3)
    k1.metric(f"Highest {meta['label'].lower()} [{meta['unit']}]", f"{highest[val_key]:.1f}", highest["room"], delta_color="off")
    k2.metric(f"Lowest {meta['label'].lower()} [{meta['unit']}]", f"{lowest[val_key]:.1f}", lowest["room"], delta_color="off")
    k3.metric(f"House spread [{meta['unit']}]", f"{spread:.1f}", "Max – min delta", delta_color="off")

    house_html = render_interactive_heatmap_html(
        sensors,
        plan_name=plan_choice,
        show_labels=show_sensor_labels,
        active_metric=active_metric,
        selected_room=selected_room,
    )
    components.html(house_html, height=655, scrolling=False)

    with st.expander("Room environmental breakdown (Temperature, Humidity, Particles, Pressure)"):
        display_rows = [
            {
                "Sensor ID": s["sensor_id"],
                "Room": s["room"],
                "Temp [°C]": s["temp"],
                "Humidity [%]": "—" if s.get("humidity") is None else f'{s["humidity"]:.1f}',
                "Particles [ug/m3]": "—" if s.get("particle_count") is None else f'{s["particle_count"]:.1f}',
                "Pressure [hPa]": "—" if s.get("pressure") is None else f'{s["pressure"]:.1f}',
                "Source": s["source"],
            }
            for s in sensors
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)
    return sensors


def render_ai_predictions(snapshot: dict, floorplan_sensors: list[dict] | None) -> None:
    """Render per-room AI next-temperature forecasts, real comparisons, and low-temp warnings."""
    st.divider()
    st.subheader("AI temperature prediction & room warnings")
    room_statuses = predict_dashboard_rooms(
        snapshot,
        path,
        floorplan_sensors,
        low_temp_threshold=ai_low_threshold,
    )
    if not room_statuses:
        st.info("No temperature data available for AI prediction yet.")
        return

    warnings = [r for r in room_statuses if r["is_warning"]]
    if warnings:
        names = ", ".join(f"{r['room']} ({r['sensor_id']})" for r in warnings)
        st.warning(
            f"WARNING — Low temperature detected in: {names} "
            f"(threshold: {ai_low_threshold:.1f} °C)"
        )
    else:
        st.success(
            f"OK — All {len(room_statuses)} room(s) are at or above {ai_low_threshold:.1f} °C"
        )

    for start in range(0, len(room_statuses), 3):
        chunk = room_statuses[start : start + 3]
        cols = st.columns(len(chunk))
        for col, room_info in zip(cols, chunk):
            with col:
                badge = "WARNING" if room_info["is_warning"] else "OK"
                st.markdown(f"**{room_info['room']}** (`{room_info['sensor_id']}`) — `{badge}`")
                st.write(
                    f"Real: **{room_info['latest_temperature']:.2f} °C** · "
                    f"AI Predicted Next: **{room_info['next_temperature']:.2f} °C** "
                    f"({room_info['delta_vs_real']:+.2f} °C)"
                )
                if room_info["is_warning"]:
                    st.warning(room_info["status_reason"])
                else:
                    st.info(room_info["status_reason"])

    table_rows = [
        {
            "Room": r["room"],
            "Sensor": r["sensor_id"],
            "Status": r["status"],
            "Real Temp [°C]": round(r["latest_temperature"], 3),
            "AI Predicted Next [°C]": round(r["next_temperature"], 3),
            "Prev AI Predicted [°C]": (
                None if r["last_step_predicted"] is None else round(r["last_step_predicted"], 3)
            ),
            "Abs Error [°C]": (
                None if r["last_step_error"] is None else round(r["last_step_error"], 3)
            ),
            "Humidity [%]": (
                None if r["latest_humidity"] is None else round(r["latest_humidity"], 2)
            ),
            "Pressure [hPa]": (
                None if r["latest_pressure"] is None else round(r["latest_pressure"], 2)
            ),
            "Source": r.get("data_source", "—"),
            "Check": r["status_reason"],
        }
        for r in room_statuses
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    rooms_with_history = [r for r in room_statuses if len(r.get("points", [])) >= 2]
    if rooms_with_history:
        labels = [f"{r['room']} ({r['sensor_id']})" for r in rooms_with_history]
        selected_label = st.selectbox("Compare Real vs AI Predicted over time", labels, index=0, key="ai_room_chart_select")
        chosen = rooms_with_history[labels.index(selected_label)]
        chart_data = {
            "Time (UTC)": [_parse_iso_time(p["time"]) for p in chosen["points"]],
            "Real Temperature (°C)": [p["actual"] for p in chosen["points"]],
            "AI Predicted (°C)": [p["predicted"] for p in chosen["points"]],
        }
        st.line_chart(
            chart_data,
            x="Time (UTC)",
            y=["Real Temperature (°C)", "AI Predicted (°C)"],
            x_label="Recorded time",
            y_label="Temperature (°C)",
            height=300,
        )
        if chosen["walk_forward_mae"] is not None:
            st.caption(f"Walk-forward MAE for {chosen['room']}: {chosen['walk_forward_mae']:.3f} °C")


@st.fragment(run_every=None if paused else interval)
def display_snapshot():
    """Refresh only the view. Failed reads keep an explicitly labelled old plot."""
    if path is None:
        st.info("Choose a snapshot or paste the path printed by the collector.")
        return
    forced = st.session_state.pop("read_once", False)
    if not paused or forced:
        try:
            st.session_state.last_good = read_snapshot(path)
            st.session_state.read_problem = None
        except NotImplementedError as error:
            st.info(f"Student task: {error}")
            return
        except (OSError, ValueError) as error:
            st.session_state.read_problem = str(error)

    base_snapshot = st.session_state.last_good
    if paused:
        st.info("Display paused. The collector continues independently. Use 'Read once now' for a single refresh.")
    if st.session_state.read_problem:
        st.warning("Snapshot unavailable; keeping the last valid view. " + st.session_state.read_problem)
    if base_snapshot is None:
        st.info("No snapshot loaded yet. Start the collector, or select the offline demo.")
        return

    # Reserved now so the warnings header (average / feels like / warning count) sits at
    # the very top; it is filled further down, once the room sensors are known.
    header_slot = st.container()

    # Top selectors drive both the time-series chart/mean and the whole-house heatmap.
    channels = list_session_channels(path)
    snapshot = base_snapshot
    if channels:
        rooms = sorted({c["room"] for c in channels})
        default_room = base_snapshot["series"]["room"]
        room_idx = rooms.index(default_room) if default_room in rooms else 0
        sel_col1, sel_col2 = st.columns(2)
        chosen_room = sel_col1.selectbox("Room", rooms, index=room_idx, key="top_room_select")

        room_metrics = [c["metric"] for c in channels if c["room"] == chosen_room]
        ordered_metrics = [m for m in ("temperature", "humidity", "particle_count", "pressure") if m in room_metrics]
        for m in room_metrics:
            if m not in ordered_metrics:
                ordered_metrics.append(m)
        default_metric = base_snapshot["series"]["metric"]
        metric_idx = ordered_metrics.index(default_metric) if default_metric in ordered_metrics else 0
        chosen_metric = sel_col2.selectbox("Sensor metric", ordered_metrics, index=metric_idx, key="top_metric_select")

        window_len = max(10, int(base_snapshot["summary"].get("count") or 60))
        snapshot = build_channel_snapshot(
            base_snapshot,
            path,
            room=chosen_room,
            metric=chosen_metric,
            window_size=window_len,
        )

    series = snapshot["series"]
    st.subheader(f'{series["room"]} / {series["sensor_id"]} / {series["metric"]}')
    level, message = freshness(snapshot, datetime.now(timezone.utc))
    getattr(st, level)(message)
    st.caption(f"Source: {path}")
    if snapshot.get("analysis_note"):
        st.warning("Trend analysis is unfinished: " + snapshot["analysis_note"])
    if not snapshot["points"]:
        st.info("This snapshot contains no selected measurements yet.")
        return

    summary, unit = snapshot["summary"], series["unit"]
    analysis = snapshot.get("analysis")
    slope = analysis["trend"]["slope_per_minute"] if analysis else None
    cards = st.columns(4)
    cards[0].metric(f"Latest [{unit}]", number_text(snapshot["points"][-1]["value"]))
    cards[1].metric(f"Window mean [{unit}]", number_text(summary["mean"]))
    cards[2].metric("Points in window", str(summary["count"]))
    cards[3].metric(f"Trend [{unit}/min]", number_text(slope, 4))
    st.caption("The slope describes this window; it is not a forecast or a significance test.")

    try:
        columns = chart_columns(snapshot)
    except NotImplementedError as error:
        st.info(f"Student task: {error}")
        return
    curves = ["Measurement"]
    if show_average and "Moving average" in columns:
        curves.append("Moving average")
    if show_trend and "Linear trend" in columns:
        curves.append("Linear trend")
    st.line_chart(columns, x="Time (UTC)", y=curves,
                  x_label="Recorded time", y_label=f'{series["metric"]} [{unit}]', height=370)
    st.caption("Recorded timestamps determine spacing. Hover for exact values; chart timezone display can depend on your browser.")
    st.write(f'Median: {number_text(summary["median"])} {unit} · '
             f'Min–max: {number_text(summary["minimum"])}–{number_text(summary["maximum"])} {unit} · '
             f'Sample SD: {number_text(summary["sample_sd"])} {unit}')
    st.caption(f'Last measurement: {snapshot["points"][-1]["time"]} | '
               f'Raw records at publication: {snapshot.get("records_saved", "unknown")} | '
               f'Selected records: {snapshot.get("selected_records", "unknown")}')

    floorplan_sensors = None
    if show_heatmap:
        floorplan_sensors = render_house_heatmap(snapshot)

    # Tabs "AI prediction" and "Warnings" (header goes to header_slot above). Needs the
    # room sensors even when the heatmap is hidden or the AI view is off.
    if floorplan_sensors is None:
        live_sensors = read_session_room_sensors(path)
        floorplan_sensors = resolve_room_temperatures(
            snapshot,
            plan_name=plan_choice,
            previous_temps=st.session_state.get("prev_room_temps", {}),
            live_session_sensors=live_sensors,
        )
    render_warnings_section(
        floorplan_sensors,
        (lambda: render_ai_predictions(snapshot, floorplan_sensors)) if show_ai else None,
        header_container=header_slot,
    )

    with st.expander("Window data and snapshot metadata"):
        st.dataframe(columns)
        st.json({key: value for key, value in snapshot.items() if key not in {"points", "analysis"}})


display_snapshot()