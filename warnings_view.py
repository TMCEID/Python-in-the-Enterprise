"""Streamlit pieces for the Warnings view and the header's "feels like" value.

Two functions, meant to be called from the main dashboard's layout:

    render_header(sensors)    # persistent top header: average + feels-like temperature
    render_warnings(sensors)  # the "Warnings" view: PPM air-particle and mold alerts

`sensors` is the list returned by heatmap_support.resolve_room_temperatures().
All calculations live in warnings_support.py; this file only draws them.
"""
import streamlit as st

from warnings_support import (
    SEVERITY_LABELS,
    collect_alerts,
    house_summary,
    room_status,
)


def _text(value, unit: str = "", digits: int = 1) -> str:
    """Show an unavailable value as a dash, never as a numerical zero."""
    return "—" if value is None else f"{value:.{digits}f}{unit}"


def render_header(sensors: list[dict]) -> None:
    """House-wide average temperature and the apparent ("feels like") temperature."""
    summary = house_summary(sensors)
    avg, feels = summary["avg_temp"], summary["avg_feels_like"]
    left, middle, right = st.columns(3)
    left.metric("Average temperature", _text(avg, " °C"))
    difference = None if avg is None or feels is None else round(feels - avg, 1)
    middle.metric("Feels like", _text(feels, " °C"),
                  None if difference is None else f"{difference:+.1f} °C vs. measured",
                  delta_color="off")
    right.metric("Rooms reporting", f'{summary["rooms_with_temperature"]}/{summary["rooms_total"]}')


def render_warnings(sensors: list[dict]) -> None:
    """Live air-particle (PPM) alerts and mold-risk warnings for every room."""
    statuses = [room_status(s) for s in sensors]
    alerts = collect_alerts(sensors)

    st.subheader("Active warnings")
    if not alerts:
        st.success("All rooms are within normal limits.")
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
