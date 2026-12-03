"""Streamlit pieces for the Warnings view and the header's "feels like" value.

Functions meant to be called from the main dashboard's layout:

    render_header(sensors)    # persistent top header: average + feels-like temperature
    render_warnings(sensors)  # the "Warnings" view: air-particle (ug/m3) and mold alerts
    render_warnings_section(sensors, render_predictions)
                              # header + tabs "AI prediction" / "Warnings" in one call

`sensors` is the list returned by heatmap_support.resolve_room_temperatures().
All calculations live in warnings_support.py; this file only draws them.
"""
import streamlit as st

from warnings_support import (
    SEVERITY_LABELS,
    collect_alerts,
    house_summary,
    measured_only,
    room_status,
)


def _text(value, unit: str = "", digits: int = 1) -> str:
    """Show an unavailable value as a dash, never as a numerical zero."""
    return "—" if value is None else f"{value:.{digits}f}{unit}"


def render_header(sensors: list[dict], alert_count: int | None = None) -> None:
    """House-wide average temperature and the apparent ("feels like") temperature.

    With alert_count a fourth figure shows the number of active warnings. It sits
    here, not in a tab title: Streamlit resets the selected tab whenever a tab
    label changes, and the page refreshes itself every few seconds.
    """
    summary = house_summary(sensors)
    avg, feels = summary["avg_temp"], summary["avg_feels_like"]
    columns = st.columns(3 if alert_count is None else 4)
    columns[0].metric("Average temperature", _text(avg, " °C"))
    difference = None if avg is None or feels is None else round(feels - avg, 1)
    columns[1].metric("Feels like", _text(feels, " °C"),
                      None if difference is None else f"{difference:+.1f} °C vs. measured",
                      delta_color="off")
    columns[2].metric("Rooms reporting",
                      f'{summary["rooms_with_temperature"]}/{summary["rooms_total"]}')
    if alert_count is not None:
        columns[3].metric("Active warnings", str(alert_count))


def render_warnings(sensors: list[dict]) -> None:
    """Live air-particle (ug/m3) alerts and mold-risk warnings for every room."""
    statuses = [room_status(s) for s in sensors]
    alerts = collect_alerts(sensors)

    without_data = [s["room"] for s in statuses
                    if s["temp"] is None and s["humidity"] is None and s["particle_count"] is None]
    st.subheader("Active warnings")
    if not alerts and len(without_data) == len(statuses):
        st.info("No measurements available yet, so there is nothing to check.")
    elif not alerts:
        st.success("All rooms with measurements are within normal limits."
                   if without_data else "All rooms are within normal limits.")
    if without_data and len(without_data) < len(statuses):
        st.caption("No measurements from: " + ", ".join(without_data) + ".")
    for alert in alerts:
        text = f'{SEVERITY_LABELS[alert["severity"]]} · {alert["message"]}'
        if alert["severity"] >= 3:
            st.error(text)
        elif alert["severity"] == 2:
            st.warning(text)
        else:
            st.info(text)

    particle_rooms = [s for s in statuses if s["particle_count"] is not None]
    mold_rooms = [s for s in statuses if s["mold_risk"] is not None]
    k1, k2, k3 = st.columns(3)
    k1.metric("Active warnings", str(len(alerts)))
    if particle_rooms:
        worst = max(particle_rooms, key=lambda s: s["particle_count"])
        k2.metric("Highest air particles [ug/m3]", f'{worst["particle_count"]:.1f}', worst["room"],
                  delta_color="off")
    else:
        k2.metric("Highest air particles [ug/m3]", "—")
    if mold_rooms:
        worst = max(mold_rooms, key=lambda s: s["mold_risk"])
        k3.metric("Highest mold risk", f'{worst["mold_risk"]:.0f} %', worst["room"],
                  delta_color="off")
    else:
        k3.metric("Highest mold risk", "—")

    st.subheader("Room by room")
    rows = [
        {
            "Room": s["room"],
            "Temp [°C]": s["temp"],
            "Humidity [%]": s["humidity"],
            "Feels like [°C]": s["feels_like"],
            "Particles [ug/m3]": s["particle_count"],
            "Air quality": "—" if s["particles"] is None else s["particles"]["label"],
            "Mold risk": s["mold_risk"],
            "Mold level": "—" if s["mold"] is None else s["mold"]["label"],
        }
        for s in statuses
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Mold risk": st.column_config.ProgressColumn(
                "Mold risk", min_value=0, max_value=100, format="%.0f %%"),
        },
    )
    st.caption(
        "Air quality: good up to 15, moderate up to 35, high up to 55, very high above "
        "(ug/m3). Mold risk combines humidity (starts at 60 %) with temperature "
        "(needs mild warmth). Teaching heuristics, not a safety standard."
    )
    faulty = [f'{s["room"]} ({", ".join(s["problems"])})' for s in statuses if s["problems"]]
    if faulty:
        st.caption("Ignored unusable readings: " + "; ".join(faulty) + ".")


def render_warnings_section(sensors: list[dict], render_predictions=None,
                            header_container=None) -> None:
    """Header plus two tabs: the existing AI prediction view and this Warnings view.

    `sensors` is the raw list from resolve_room_temperatures(); only values from
    live sensors are used here (see measured_only). `render_predictions` is the
    other team's function, passed in as a no-argument callable, so this file
    never imports or changes it. Tab labels are fixed on purpose (see
    render_header). `header_container` (e.g. st.container() created at the top of
    the page) lets the header appear above content drawn earlier in the script;
    without it the header is drawn here, above the tabs.
    """
    measured = measured_only(sensors)
    alert_count = len(collect_alerts(measured))
    if header_container is None:
        render_header(measured, alert_count=alert_count)
    else:
        with header_container:
            render_header(measured, alert_count=alert_count)
    predictions_tab, warnings_tab = st.tabs(["AI prediction", "Warnings"])
    with predictions_tab:
        if render_predictions is None:
            st.info("AI prediction is switched off in the sidebar.")
        else:
            render_predictions()
    with warnings_tab:
        render_warnings(measured)
