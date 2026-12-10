"""Custom Streamlit dashboard wired to dashboard_support and heatmap_support.

Start with:
    python open_ui.py
"""
from datetime import datetime, timezone
from pathlib import Path
import sys

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from dashboard_support import (
    build_channel_snapshot,
    freshness,
    list_session_channels,
    read_snapshot,
)
from heatmap_support import (
    FLOORPLANS,
    METRIC_META,
    read_session_room_sensors,
    render_interactive_heatmap_html,
    resolve_room_temperatures,
)
from temperature_prediction import predict_dashboard_rooms

ROOT = Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & SESSION STATE
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Room Sensor Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "sidebar_open" not in st.session_state:
    st.session_state.sidebar_open = False

if "sidebar_toggled" not in st.session_state:
    st.session_state.sidebar_toggled = False

if "current_page" not in st.session_state:
    st.session_state.current_page = "HeatMap"

if "active_path" not in st.session_state:
    st.session_state.active_path = None

if "last_good" not in st.session_state:
    st.session_state.last_good = None

if "read_problem" not in st.session_state:
    st.session_state.read_problem = None

if "prev_room_temps" not in st.session_state:
    st.session_state.prev_room_temps = {}


def toggle_sidebar() -> None:
    st.session_state.sidebar_open = not st.session_state.sidebar_open
    st.session_state.sidebar_toggled = True


def set_page(page_name: str) -> None:
    st.session_state.current_page = page_name


# -----------------------------------------------------------------------------
# 2. TELEMETRY & FILE-BACKED GRAPH HELPERS
# -----------------------------------------------------------------------------
def compute_feels_like(temp_c: float, humidity_pct: float) -> float:
    """Estimate apparent (feels-like) temperature in °C from temperature and humidity."""
    rh = max(0.0, min(100.0, humidity_pct))
    e = (rh / 100.0) * 6.105 * (2.718281828 ** ((17.27 * temp_c) / (237.7 + temp_c)))
    apparent = temp_c + 0.33 * e - 4.0
    return round(apparent, 1)


def compute_mold_risk_percent(temp_c: float, humidity_pct: float) -> int:
    """Estimate indoor mold growth risk (0–100%) from temperature and relative humidity."""
    if humidity_pct <= 55.0:
        return max(0, int(round((humidity_pct / 55.0) * 10)))
    rh_factor = min(1.0, (humidity_pct - 55.0) / 40.0)
    temp_factor = 1.0 if 15.0 <= temp_c <= 30.0 else 0.75
    risk = 10.0 + 90.0 * (rh_factor ** 1.35) * temp_factor
    return int(max(0, min(100, round(risk))))


def summarize_header_telemetry(sensors: list[dict], base_snapshot: dict | None = None) -> dict:
    """Aggregate live room sensors for the top-right telemetry readout."""
    if not sensors:
        return {
            "temp": 0,
            "feels_like": -2,
            "humidity": 92,
            "pressure": 1038,
            "pm": 64,
        }

    temps = [float(s["temp"]) for s in sensors if s.get("temp") is not None]
    hums = [float(s["humidity"]) for s in sensors if s.get("humidity") is not None]
    press = [float(s["pressure"]) for s in sensors if s.get("pressure") is not None]
    pms = [float(s["particle_count"]) for s in sensors if s.get("particle_count") is not None]

    avg_temp = sum(temps) / len(temps) if temps else 0.0
    avg_hum = sum(hums) / len(hums) if hums else 50.0
    avg_press = sum(press) / len(press) if press else 1013.0
    peak_pm = max(pms) if pms else 0.0

    # In single-metric snapshot mode without raw.jsonl, reflect the snapshot's latest value
    if base_snapshot and base_snapshot.get("points") and not any(s.get("is_live") for s in sensors):
        snap_metric = base_snapshot.get("series", {}).get("metric")
        snap_val = float(base_snapshot["points"][-1]["value"])
        if snap_metric == "humidity":
            avg_hum = snap_val
        elif snap_metric == "pressure":
            avg_press = snap_val
        elif snap_metric == "particle_count":
            peak_pm = snap_val

    feels = compute_feels_like(avg_temp, avg_hum)

    return {
        "temp": int(round(avg_temp)),
        "feels_like": int(round(feels)),
        "humidity": int(round(avg_hum)),
        "pressure": int(round(avg_press)),
        "pm": int(round(peak_pm)),
    }


def get_room_metric_traces(
    base_snapshot: dict | None,
    snapshot_path: Path | None,
    room: str,
    window_size: int = 200,
) -> dict[str, tuple[list[datetime], list[float]]]:
    """Extract exact (timestamps, values) series from raw.jsonl or latest.json for a room.

    Returns a dict mapping display series name -> (x_datetimes, y_values).
    Never invents synthetic data if a metric is absent from the files.
    """
    metric_label_map = {
        "temperature": "Temperature",
        "humidity": "Humidity",
        "particle_count": "PPM",
        "pressure": "Air Pressure",
    }
    raw_series: dict[str, list[tuple[datetime, float]]] = {}

    # 1. Read available channels for this room from sibling raw.jsonl (if present)
    if base_snapshot is not None and snapshot_path is not None:
        channels = list_session_channels(snapshot_path)
        available_for_room = {c["metric"] for c in channels if c["room"] == room}

        for metric in available_for_room:
            if metric not in metric_label_map:
                continue
            ch_snap = build_channel_snapshot(
                base_snapshot,
                snapshot_path,
                room=room,
                metric=metric,
                window_size=window_size,
            )
            pts = ch_snap.get("points") or []
            if pts:
                raw_series[metric] = [
                    (datetime.fromisoformat(p["time"]), float(p["value"])) for p in pts
                ]

    # 2. Fallback to base_snapshot itself (e.g., dashboard_demo.json or finite *.latest.json)
    if not raw_series and base_snapshot is not None:
        snap_series = base_snapshot.get("series", {})
        snap_room = snap_series.get("room")
        snap_metric = snap_series.get("metric")
        pts = base_snapshot.get("points") or []
        if snap_room == room and snap_metric in metric_label_map and pts:
            raw_series[snap_metric] = [
                (datetime.fromisoformat(p["time"]), float(p["value"])) for p in pts
            ]

    traces: dict[str, tuple[list[datetime], list[float]]] = {}
    for metric, label in metric_label_map.items():
        if metric in raw_series:
            pairs = raw_series[metric]
            traces[label] = ([t for t, _ in pairs], [v for _, v in pairs])

    # Compute apparent "Feel" temperature only when both Temperature & Humidity exist in file
    if "temperature" in raw_series and "humidity" in raw_series:
        temp_pairs = raw_series["temperature"]
        hum_pairs = raw_series["humidity"]
        feel_times: list[datetime] = []
        feel_vals: list[float] = []
        h_idx = 0
        for t_dt, t_val in temp_pairs:
            while h_idx + 1 < len(hum_pairs) and hum_pairs[h_idx + 1][0] <= t_dt:
                h_idx += 1
            feel_times.append(t_dt)
            feel_vals.append(compute_feels_like(t_val, hum_pairs[h_idx][1]))
        traces["Feel"] = (feel_times, feel_vals)

    return traces


# -----------------------------------------------------------------------------
# 3. SVG ASSETS (Sidebar Navigation Icons)
# -----------------------------------------------------------------------------
ICON_HOME_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
    "<path fill='%23040b12' d='M24 6L4 23h6v18h10V29h8v12h10V23h6L24 6zm11 5h-4v3.5l4 3.4V11z'/>"
    "</svg>"
)

ICON_WARN_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
    "<path fill='%23040b12' fill-rule='evenodd' "
    "d='M24 4C12.95 4 4 12.95 4 24s8.95 20 20 20 20-8.95 20-20S35.05 4 24 4zm-2.4 9.5h4.8l-.7 14.5h-3.4l-.7-14.5zm2.4 22.5a2.7 2.7 0 1 1 0-5.4 2.7 2.7 0 0 1 0 5.4z'/>"
    "</svg>"
)

ICON_GRAPH_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
    "<path fill='%23040b12' d='M6 6h3v33h33v3H6V6zm7 12h6v18h-6V18zm9 8h6v10h-6V26zm9-4h6v14h-6V22z'/>"
    "<path fill='none' stroke='%23040b12' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round' "
    "d='M15 10l9 7 6-4 9 7m0-6v6h-6'/>"
    "</svg>"
)

ICON_AI_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
    "<path fill='%23040b12' d='M13 11h22a2 2 0 0 1 2 2v22a2 2 0 0 1-2 2H13a2 2 0 0 1-2-2V13a2 2 0 0 1 2-2zm2 3v20h18V14H15z'/>"
    "<path stroke='%23040b12' stroke-width='2.6' stroke-linecap='round' "
    "d='M18 6v5M24 6v5M30 6v5M18 37v5M24 37v5M30 37v5M6 18h5M6 24h5M6 30h5M37 18h5M37 24h5M37 30h5'/>"
    "<text x='24' y='28.5' text-anchor='middle' font-family='Arial, sans-serif' font-weight='bold' font-size='13' fill='%23040b12'>AI</text>"
    "</svg>"
)


# -----------------------------------------------------------------------------
# 4. DYNAMIC CSS INJECTOR
# -----------------------------------------------------------------------------
def inject_dynamic_styles() -> None:
    active_nav_key = st.session_state.current_page.replace(" ", "_")

    st.markdown(
        f"""
        <style>
            /* Hide default Streamlit chrome */
            header[data-testid="stHeader"],
            footer,
            #MainMenu,
            [data-testid="stToolbar"],
            [data-testid="collapsedControl"],
            section[data-testid="stSidebar"] {{
                display: none !important;
            }}

            /* Full-screen dark-navy to emerald gradient background */
            html, body,
            [data-testid="stApp"],
            [data-testid="stAppViewContainer"] {{
                background: linear-gradient(180deg, #060e17 0%, #0d2b33 48%, #176b53 100%) fixed !important;
                background-color: #060e17 !important;
                color: #ffffff !important;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }}

            /* Transparent inner wrappers so gradient shines through */
            [data-testid="stMain"],
            [data-testid="stMainBlockContainer"],
            .block-container {{
                background: transparent !important;
                padding: 0 !important;
                max-width: 100% !important;
            }}

            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
            .block-container > [data-testid="stVerticalBlock"] {{
                gap: 0 !important;
            }}

            /* Top Navigation Bar */
            .st-key-top_navbar {{
                background-color: #050c12 !important;
                border-bottom: 1.5px solid #184f40 !important;
                padding: 12px 28px 12px 20px !important;
                min-height: 78px !important;
                width: 100% !important;
            }}

            /* Animated 3-Bar Hamburger Toggle Logo + Invisible Click Overlay */
            [data-testid="stColumn"]:has(.hamburger-wrap) [data-testid="stVerticalBlock"] {{
                position: relative !important;
                width: 48px !important;
                height: 44px !important;
                gap: 0 !important;
            }}

            .hamburger-wrap {{
                position: absolute;
                inset: 0;
                display: flex;
                align-items: center;
                justify-content: flex-start;
                padding-left: 4px;
                pointer-events: none;
                z-index: 1;
            }}

            .hamburger-bars {{
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                width: 38px;
                height: 28px;
                transition: transform 0.18s ease;
            }}

            [data-testid="stColumn"]:has(.hamburger-wrap):hover .hamburger-bars {{
                transform: scale(1.07);
            }}

            .hbar {{
                display: block;
                height: 6px;
                border-radius: 3px;
                transition: width 0.3s cubic-bezier(0.22, 1, 0.36, 1);
            }}

            .hbar-1 {{
                width: 38px;
                background-color: #129c78;
            }}
            .hbar-2 {{
                background-color: #0f7c8d;
            }}
            .hbar-3 {{
                background-color: #0b5ba1;
            }}

            /* Closed state: staggered widths */
            .hamburger-bars.state-closed .hbar-2 {{
                width: 25px;
            }}
            .hamburger-bars.state-closed .hbar-3 {{
                width: 13px;
            }}

            /* Open state: full equal widths */
            .hamburger-bars.state-open .hbar-2,
            .hamburger-bars.state-open .hbar-3 {{
                width: 38px;
            }}

            @keyframes bar2Expand {{
                from {{ width: 25px; }}
                to   {{ width: 38px; }}
            }}
            @keyframes bar3Expand {{
                from {{ width: 13px; }}
                to   {{ width: 38px; }}
            }}
            @keyframes bar2Collapse {{
                from {{ width: 38px; }}
                to   {{ width: 25px; }}
            }}
            @keyframes bar3Collapse {{
                from {{ width: 38px; }}
                to   {{ width: 13px; }}
            }}

            .hamburger-bars.do-anim.state-open .hbar-2 {{
                animation: bar2Expand 0.32s cubic-bezier(0.22, 1, 0.36, 1) forwards;
            }}
            .hamburger-bars.do-anim.state-open .hbar-3 {{
                animation: bar3Expand 0.32s cubic-bezier(0.22, 1, 0.36, 1) forwards;
            }}
            .hamburger-bars.do-anim.state-closed .hbar-2 {{
                animation: bar2Collapse 0.32s cubic-bezier(0.22, 1, 0.36, 1) forwards;
            }}
            .hamburger-bars.do-anim.state-closed .hbar-3 {{
                animation: bar3Collapse 0.32s cubic-bezier(0.22, 1, 0.36, 1) forwards;
            }}

            .st-key-toggle_sidebar {{
                position: absolute !important;
                inset: 0 !important;
                z-index: 2 !important;
                margin: 0 !important;
            }}
            .st-key-toggle_sidebar button {{
                background: transparent !important;
                border: none !important;
                box-shadow: none !important;
                width: 48px !important;
                height: 44px !important;
                min-height: 44px !important;
                padding: 0 !important;
                cursor: pointer !important;
            }}
            .st-key-toggle_sidebar button:hover {{
                background: rgba(255, 255, 255, 0.05) !important;
                border-radius: 8px !important;
            }}
            .st-key-toggle_sidebar button:focus {{
                outline: none !important;
                box-shadow: none !important;
            }}
            .st-key-toggle_sidebar button p {{
                display: none !important;
            }}

            /* Page Title in Top Bar */
            .nav-page-title {{
                font-size: 28px;
                font-weight: 700;
                color: #ffffff;
                line-height: 44px;
                margin: 0;
                padding-left: 4px;
                letter-spacing: -0.3px;
            }}

            /* Top-Right Telemetry Values */
            .header-metrics {{
                display: flex;
                justify-content: flex-end;
                align-items: baseline;
                gap: 26px;
                line-height: 44px;
                white-space: nowrap;
            }}
            .metric-big {{
                font-size: 38px;
                font-weight: 700;
                color: #ffffff;
            }}
            .metric-sub {{
                font-size: 24px;
                font-weight: 500;
                color: #b8c4cc;
                margin-left: 2px;
            }}
            .metric-unit {{
                font-size: 18px;
                font-weight: 600;
                color: #b8c4cc;
                margin-left: 3px;
            }}

            /* Horizontal row containing Sidebar Rail + Main Canvas */
            [data-testid="stHorizontalBlock"]:has(.sidebar-rail-anchor) {{
                gap: 0 !important;
                align-items: stretch !important;
            }}

            /* Left Collapsible Sidebar Rail */
            [data-testid="stColumn"]:has(.sidebar-rail-anchor),
            div[data-testid="column"]:has(.sidebar-rail-anchor) {{
                background: linear-gradient(180deg, #003882 0%, #007788 50%, #00b377 100%) !important;
                min-height: calc(100vh - 78px) !important;
                padding: 24px 0 !important;
                flex: 0 0 96px !important;
                width: 96px !important;
                min-width: 96px !important;
                max-width: 96px !important;
                display: flex !important;
                flex-direction: column !important;
                align-items: center !important;
            }}

            [data-testid="stColumn"]:has(.sidebar-rail-anchor) [data-testid="stVerticalBlock"],
            div[data-testid="column"]:has(.sidebar-rail-anchor) [data-testid="stVerticalBlock"] {{
                align-items: center !important;
                gap: 14px !important;
                width: 100% !important;
            }}

            /* Sidebar Navigation Icon Buttons */
            .st-key-nav_HeatMap button,
            .st-key-nav_Warnings button,
            .st-key-nav_Graphs button,
            .st-key-nav_AI_Predictions button {{
                background-repeat: no-repeat !important;
                background-position: center !important;
                background-size: 46px 46px !important;
                background-color: transparent !important;
                border: 2px solid transparent !important;
                border-radius: 16px !important;
                box-shadow: none !important;
                opacity: 0.65 !important;
                width: 72px !important;
                height: 72px !important;
                margin: 6px auto !important;
                display: block !important;
                cursor: pointer !important;
                transition: background-color 0.18s ease, transform 0.15s ease, opacity 0.18s ease, border-color 0.18s ease;
            }}

            .st-key-nav_HeatMap button {{ background-image: url("{ICON_HOME_SVG}") !important; }}
            .st-key-nav_Warnings button {{ background-image: url("{ICON_WARN_SVG}") !important; }}
            .st-key-nav_Graphs button {{ background-image: url("{ICON_GRAPH_SVG}") !important; }}
            .st-key-nav_AI_Predictions button {{ background-image: url("{ICON_AI_SVG}") !important; }}

            .st-key-nav_HeatMap button:hover,
            .st-key-nav_Warnings button:hover,
            .st-key-nav_Graphs button:hover,
            .st-key-nav_AI_Predictions button:hover {{
                background-color: rgba(255, 255, 255, 0.14) !important;
                opacity: 0.95 !important;
                transform: scale(1.05);
            }}

            .st-key-nav_HeatMap button:focus,
            .st-key-nav_Warnings button:focus,
            .st-key-nav_Graphs button:focus,
            .st-key-nav_AI_Predictions button:focus {{
                outline: none !important;
                box-shadow: none !important;
            }}

            /* Active Screen Sidebar Icon Highlight */
            .st-key-nav_{active_nav_key} button,
            .st-key-nav_{active_nav_key} button:hover,
            .st-key-nav_{active_nav_key} button:focus {{
                background-color: rgba(255, 255, 255, 0.28) !important;
                border: 2px solid rgba(255, 255, 255, 0.85) !important;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28) !important;
                opacity: 1 !important;
                transform: scale(1.06);
            }}

            .st-key-nav_HeatMap button p,
            .st-key-nav_Warnings button p,
            .st-key-nav_Graphs button p,
            .st-key-nav_AI_Predictions button p {{
                display: none !important;
            }}

            /* Main Canvas Area */
            .st-key-main_canvas {{
                padding: 24px 34px !important;
                min-height: calc(100vh - 78px) !important;
                background: transparent !important;
            }}

            /* Screen 2: Warnings Typography */
            .warn-label-lg {{
                font-size: 46px;
                font-weight: 700;
                color: #aebac2;
                margin-top: 18px;
                line-height: 1.1;
            }}
            .warn-label-md {{
                font-size: 28px;
                font-weight: 700;
                color: #aebac2;
                margin-top: 42px;
                line-height: 1.1;
            }}
            .warn-value-row {{
                display: flex;
                align-items: flex-start;
                padding-left: 145px;
                margin-top: -12px;
            }}
            .warn-value-num {{
                font-size: 112px;
                font-weight: 700;
                color: #ffffff;
                line-height: 0.95;
            }}
            .warn-value-unit {{
                font-size: 22px;
                font-weight: 700;
                color: #b8c4cc;
                margin-left: 8px;
                margin-top: 4px;
            }}
            .warn-mold-row {{
                display: flex;
                align-items: flex-start;
                padding-left: 235px;
                margin-top: 4px;
            }}
            .warn-mold-unit {{
                font-size: 36px;
                font-weight: 700;
                color: #b8c4cc;
                margin-left: 8px;
                margin-top: -4px;
            }}

            /* Dropdown Pill Styling */
            .st-key-room_selector div[data-baseweb="select"] > div,
            .st-key-warn_room_selector div[data-baseweb="select"] > div,
            .st-key-hm_metric_selector div[data-baseweb="select"] > div {{
                background: linear-gradient(180deg, #003b8e 0%, #00a878 100%) !important;
                border: none !important;
                border-radius: 10px !important;
                color: #ffffff !important;
                font-size: 18px !important;
                font-weight: 700 !important;
                min-height: 44px !important;
                padding-left: 10px !important;
            }}
            .st-key-room_selector div[data-baseweb="select"] span,
            .st-key-room_selector div[data-baseweb="select"] svg,
            .st-key-warn_room_selector div[data-baseweb="select"] span,
            .st-key-warn_room_selector div[data-baseweb="select"] svg,
            .st-key-hm_metric_selector div[data-baseweb="select"] span,
            .st-key-hm_metric_selector div[data-baseweb="select"] svg {{
                color: #ffffff !important;
                fill: #ffffff !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 5. SNAPSHOT SOURCE DISCOVERY
# -----------------------------------------------------------------------------
def discover_snapshot_candidates() -> list[Path]:
    candidates = [ROOT / "data" / "dashboard_demo.json"]
    candidates += sorted((ROOT / "output" / "sessions").glob("*/latest.json"), reverse=True)
    candidates += sorted((ROOT / "output").glob("*.latest.json"))
    return [p for p in candidates if p.exists()]


def get_active_snapshot_path() -> Path | None:
    candidates = discover_snapshot_candidates()
    supplied_path = sys.argv[1] if len(sys.argv) == 2 else ""
    if supplied_path:
        return (ROOT / Path(supplied_path).expanduser()).resolve()

    selected = st.session_state.get("snapshot_choice_rel")
    if selected and (ROOT / selected).exists():
        return (ROOT / selected).resolve()

    if len(candidates) > 1:
        return candidates[1].resolve()
    if candidates:
        return candidates[0].resolve()
    return None


# -----------------------------------------------------------------------------
# 6. SCREEN RENDERERS
# -----------------------------------------------------------------------------
def render_top_navbar(telemetry: dict) -> None:
    state_cls = "state-open" if st.session_state.sidebar_open else "state-closed"
    anim_cls = "do-anim" if st.session_state.sidebar_toggled else ""

    with st.container(key="top_navbar"):
        col_logo, col_title, col_metrics = st.columns([0.6, 3.4, 6.0], vertical_alignment="center")

        with col_logo:
            st.markdown(
                f"""
                <div class="hamburger-wrap">
                    <div class="hamburger-bars {state_cls} {anim_cls}">
                        <span class="hbar hbar-1"></span>
                        <span class="hbar hbar-2"></span>
                        <span class="hbar hbar-3"></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(" ", key="toggle_sidebar", on_click=toggle_sidebar)

        with col_title:
            st.markdown(
                f'<div class="nav-page-title">{st.session_state.current_page}</div>',
                unsafe_allow_html=True,
            )

        with col_metrics:
            st.markdown(
                f"""
                <div class="header-metrics">
                    <div>
                        <span class="metric-big">{telemetry['temp']}&deg;</span>
                        <span class="metric-sub">/ {telemetry['feels_like']}&deg;</span>
                    </div>
                    <div>
                        <span class="metric-big">{telemetry['humidity']}</span>
                        <span class="metric-unit">%</span>
                    </div>
                    <div>
                        <span class="metric-big">{telemetry['pressure']}</span>
                        <span class="metric-unit">mb</span>
                    </div>
                    <div>
                        <span class="metric-big">{telemetry['pm']}</span>
                        <span class="metric-unit">&micro;g/m&sup3;</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_heatmap_screen(
    floorplan_sensors: list[dict],
    snapshot_path: Path | None,
) -> None:
    """Screen 1: Whole-house 3D/4D architectural heatmap from heatmap_support.py."""
    plan_choice = st.session_state.get("heatmap_plan", "Apartment (5 rooms)")
    show_labels = st.session_state.get("show_sensor_labels", True)
    active_metric = st.session_state.get("hm_metric_selector", "temperature")

    house_html = render_interactive_heatmap_html(
        floorplan_sensors,
        plan_name=plan_choice,
        show_labels=show_labels,
        active_metric=active_metric,
        selected_room=st.session_state.get("room_selector"),
        snapshot_path=snapshot_path,
    )
    components.html(house_html, height=640, scrolling=False)


def compute_canary_tilt_angle(ppm_value: float) -> float:
    """Map particulate concentration (ug/m3) to canary rotation angle on its perch."""
    if ppm_value <= 65.0:
        return 0.0
    if ppm_value <= 100.0:
        return -72.0 * ((ppm_value - 65.0) / 35.0)
    if ppm_value <= 200.0:
        return -72.0 - 90.0 * ((ppm_value - 100.0) / 100.0)
    return -162.0


def render_canary_svg(tilt_angle: float) -> str:
    """Render the perch and canary silhouette rotating around its claws at (235, 195)."""
    return f"""
    <svg viewBox="0 0 460 360" width="100%" height="360" xmlns="http://www.w3.org/2000/svg">
        <rect x="170" y="195" width="295" height="14" rx="7" fill="#040b12" />
        <g transform="rotate({tilt_angle:.1f}, 235, 195)">
            <path d="M229 195 c0 -4 3 -6 6 -6 s6 2 6 6" fill="none" stroke="#040b12" stroke-width="3.5" stroke-linecap="round"/>
            <line x1="235" y1="182" x2="235" y2="195" stroke="#040b12" stroke-width="4" stroke-linecap="round"/>
            <path fill="#040b12" d="
                M 218 104
                C 226 98, 240 101, 246 112
                C 254 126, 265 152, 276 177
                L 304 221
                C 306 225, 301 228, 297 225
                L 269 191
                C 254 193, 236 190, 224 179
                C 210 166, 207 142, 213 122
                C 214 118, 213 115, 212 113
                L 201 111
                L 213 106
                C 214 105, 216 104, 218 104
                Z
            "/>
        </g>
    </svg>
    """


def render_warnings_screen(floorplan_sensors: list[dict]) -> None:
    """Screen 2: Air particle count (PPM), Mold Warning %, and mine-canary indicator."""
    room_options = ["Whole House (Peak)"] + [s["room"] for s in floorplan_sensors]
    _, col_room = st.columns([3.2, 1.2])
    with col_room:
        chosen_scope = st.selectbox(
            "Scope",
            options=room_options,
            key="warn_room_selector",
            label_visibility="collapsed",
        )

    if chosen_scope == "Whole House (Peak)" or not floorplan_sensors:
        live_ppm = int(round(max((float(s["particle_count"]) for s in floorplan_sensors), default=64.0)))
        live_mold = max(
            (compute_mold_risk_percent(float(s["temp"]), float(s["humidity"])) for s in floorplan_sensors),
            default=10,
        )
    else:
        room_sensor = next(s for s in floorplan_sensors if s["room"] == chosen_scope)
        live_ppm = int(round(float(room_sensor["particle_count"])))
        live_mold = compute_mold_risk_percent(float(room_sensor["temp"]), float(room_sensor["humidity"]))

    use_demo_override = st.session_state.get("warn_demo_override", False)
    display_ppm = st.session_state.get("warn_demo_ppm", live_ppm) if use_demo_override else live_ppm
    display_mold = st.session_state.get("warn_demo_mold", live_mold) if use_demo_override else live_mold

    col_left, col_right = st.columns([1.35, 1.0], vertical_alignment="top")

    with col_left:
        st.markdown(
            f"""
            <div class="warn-label-lg">PPM:</div>
            <div class="warn-value-row">
                <span class="warn-value-num">{display_ppm}</span>
                <span class="warn-value-unit">&micro;g/m&sup3;</span>
            </div>

            <div class="warn-label-md">Mold Warning:</div>
            <div class="warn-mold-row">
                <span class="warn-value-num">{display_mold}</span>
                <span class="warn-mold-unit">%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Simulate / Test Canary Values", expanded=False):
            st.checkbox("Override live sensor values", key="warn_demo_override")
            st.slider("Particulate Matter (µg/m³)", 0, 250, value=display_ppm, key="warn_demo_ppm")
            st.slider("Mold Warning (%)", 0, 100, value=display_mold, key="warn_demo_mold")

    with col_right:
        tilt_angle = compute_canary_tilt_angle(float(display_ppm))
        st.markdown(render_canary_svg(tilt_angle), unsafe_allow_html=True)


def render_graphs_screen(
    base_snapshot: dict | None,
    snapshot_path: Path | None,
    floorplan_sensors: list[dict],
) -> None:
    """Screen 3: Interactive per-room chart plotting exact file timestamps and values."""
    discovered_rooms = sorted({c["room"] for c in list_session_channels(snapshot_path)}) if snapshot_path else []
    if not discovered_rooms and base_snapshot is not None:
        snap_room = base_snapshot.get("series", {}).get("room")
        if snap_room:
            discovered_rooms = [snap_room]

    room_names = discovered_rooms or [s["room"] for s in floorplan_sensors] or ["Living Room"]
    default_idx = room_names.index("Living Room") if "Living Room" in room_names else 0

    _, col_dropdown = st.columns([3.2, 1.1])
    with col_dropdown:
        selected_room = st.selectbox(
            "Room",
            options=room_names,
            index=default_idx,
            key="room_selector",
            label_visibility="collapsed",
        )

    traces = get_room_metric_traces(base_snapshot, snapshot_path, selected_room)
    if not traces:
        st.info(f"No recorded measurements found in the selected file for '{selected_room}'.")
        return

    series_styles = [
        ("Temperature", "#4c8bf5", "°C"),
        ("Feel", "#9b7ef8", "°C"),
        ("Humidity", "#f6b259", "%"),
        ("PPM", "#fcd34d", "µg/m³"),
        ("Air Pressure", "#f06e6e", "mb"),
    ]

    fig = go.Figure()
    for name, color, unit in series_styles:
        if name not in traces:
            continue
        x_vals, y_vals = traces[name]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                name=name,
                mode="lines+markers",
                line=dict(color=color, width=4, shape="spline", smoothing=1.1),
                marker=dict(color=color, size=10),
                hovertemplate=f"<b>{name}</b>: %{{y:.2f}} {unit}<br>%{{x}}<extra></extra>",
            )
        )

    fig.update_layout(
        height=490,
        margin=dict(l=30, r=20, t=55, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="center",
            x=0.5,
            font=dict(color="#ffffff", size=15),
            bgcolor="rgba(0,0,0,0)",
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#ffffff", size=15),
            fixedrange=False,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.16)",
            gridwidth=1,
            zeroline=False,
            tickfont=dict(color="#ffffff", size=15),
            fixedrange=False,
        ),
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_ai_predictions_screen(
    snapshot: dict | None,
    snapshot_path: Path | None,
    floorplan_sensors: list[dict],
) -> None:
    """Screen 4: Show AI next-temperature forecasts and low-temperature warnings."""
    st.subheader("AI temperature predictions")
    st.caption("Per-room next-reading forecasts from the project's trained temperature model.")

    threshold = st.number_input(
        "Low-temperature warning below (°C)",
        min_value=-50.0,
        max_value=50.0,
        value=19.0,
        step=0.5,
        key="ai_low_threshold",
    )
    if snapshot is None:
        st.info("Load a sensor snapshot to see AI temperature predictions.")
        return

    room_statuses = predict_dashboard_rooms(
        snapshot,
        snapshot_path,
        floorplan_sensors,
        low_temp_threshold=threshold,
    )
    if not room_statuses:
        st.info("No temperature data is available for AI prediction yet.")
        return

    warnings = [room for room in room_statuses if room["is_warning"]]
    if warnings:
        rooms = ", ".join(f'{room["room"]} ({room["sensor_id"]})' for room in warnings)
        st.warning(
            f"Low temperature detected in: {rooms} "
            f"(threshold: {threshold:.1f} °C)."
        )
    else:
        st.success(
            f"All {len(room_statuses)} room(s) are at or above {threshold:.1f} °C."
        )

    for start in range(0, len(room_statuses), 3):
        room_group = room_statuses[start : start + 3]
        columns = st.columns(len(room_group))
        for column, room in zip(columns, room_group):
            with column:
                status = "WARNING" if room["is_warning"] else "OK"
                st.markdown(f'**{room["room"]}** · `{status}`')
                st.metric(
                    "AI predicted next temperature",
                    f'{room["next_temperature"]:.2f} °C',
                    delta=f'{room["delta_vs_real"]:+.2f} °C vs current',
                )
                st.caption(
                    f'Current: {room["latest_temperature"]:.2f} °C · '
                    f'Source: {room.get("data_source", "—")}'
                )
                st.caption(room["status_reason"])

    table_rows = [
        {
            "Room": room["room"],
            "Sensor": room["sensor_id"],
            "Status": room["status"],
            "Current [°C]": round(room["latest_temperature"], 2),
            "Predicted next [°C]": round(room["next_temperature"], 2),
            "Previous forecast error [°C]": (
                None if room["last_step_error"] is None else round(room["last_step_error"], 2)
            ),
            "Source": room.get("data_source", "—"),
        }
        for room in room_statuses
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    rooms_with_history = [room for room in room_statuses if len(room.get("points", [])) >= 2]
    if rooms_with_history:
        labels = [f'{room["room"]} ({room["sensor_id"]})' for room in rooms_with_history]
        selected_label = st.selectbox(
            "Compare actual and predicted temperatures",
            labels,
            key="ai_room_chart_select",
        )
        selected_room = rooms_with_history[labels.index(selected_label)]
        chart = {
            "Time (UTC)": [
                datetime.fromisoformat(point["time"].replace("Z", "+00:00"))
                for point in selected_room["points"]
            ],
            "Actual temperature (°C)": [point["actual"] for point in selected_room["points"]],
            "AI predicted (°C)": [point["predicted"] for point in selected_room["points"]],
        }
        st.line_chart(
            chart,
            x="Time (UTC)",
            y=["Actual temperature (°C)", "AI predicted (°C)"],
            x_label="Recorded time",
            y_label="Temperature (°C)",
            height=320,
        )
        if selected_room["walk_forward_mae"] is not None:
            st.caption(
                f'Walk-forward MAE for {selected_room["room"]}: '
                f'{selected_room["walk_forward_mae"]:.3f} °C'
            )


# -----------------------------------------------------------------------------
# 7. LIVE FRAGMENT & MAIN APPLICATION SHELL
# -----------------------------------------------------------------------------
paused = st.session_state.get("paused", False)
refresh_seconds = st.session_state.get("refresh_seconds", 2)


@st.fragment(run_every=None if paused else refresh_seconds)
def render_app() -> None:
    inject_dynamic_styles()

    path = get_active_snapshot_path()
    if st.session_state.active_path != str(path):
        st.session_state.active_path = str(path)
        st.session_state.last_good = None
        st.session_state.read_problem = None
        st.session_state.prev_room_temps = {}

    forced = st.session_state.pop("read_once", False)
    if path is not None and (not paused or forced or st.session_state.last_good is None):
        try:
            st.session_state.last_good = read_snapshot(path)
            st.session_state.read_problem = None
        except (OSError, ValueError, NotImplementedError) as error:
            st.session_state.read_problem = str(error)

    base_snapshot = st.session_state.last_good
    plan_choice = st.session_state.get("heatmap_plan", "Apartment (5 rooms)")
    live_sensors = read_session_room_sensors(path)
    floorplan_sensors = resolve_room_temperatures(
        base_snapshot,
        plan_name=plan_choice,
        previous_temps=st.session_state.prev_room_temps,
        live_session_sensors=live_sensors,
    )
    st.session_state.prev_room_temps = {s["room"]: s["temp"] for s in floorplan_sensors}

    telemetry = summarize_header_telemetry(floorplan_sensors, base_snapshot)
    render_top_navbar(telemetry)

    if st.session_state.sidebar_open:
        col_sidebar, col_main = st.columns([0.8, 11.2], gap="small")
        with col_sidebar:
            st.markdown('<span class="sidebar-rail-anchor"></span>', unsafe_allow_html=True)
            st.button(" ", key="nav_HeatMap", on_click=set_page, args=("HeatMap",))
            st.button(" ", key="nav_Warnings", on_click=set_page, args=("Warnings",))
            st.button(" ", key="nav_Graphs", on_click=set_page, args=("Graphs",))
            st.button(" ", key="nav_AI_Predictions", on_click=set_page, args=("AI Predictions",))
    else:
        col_main = st.container()

    with col_main:
        with st.container(key="main_canvas"):
            page = st.session_state.current_page

            if page == "HeatMap":
                render_heatmap_screen(floorplan_sensors, path)
            elif page == "Warnings":
                render_warnings_screen(floorplan_sensors)
            elif page == "Graphs":
                render_graphs_screen(base_snapshot, path, floorplan_sensors)
            elif page == "AI Predictions":
                render_ai_predictions_screen(base_snapshot, path, floorplan_sensors)

            # Compact, collapsed collector & floorplan controls at the bottom
            with st.expander("Collector Source & Display Settings", expanded=False):
                c1, c2, c3, c4 = st.columns([2.2, 1.5, 1.3, 1.0])
                candidates = discover_snapshot_candidates()
                rel_options = [str(p.relative_to(ROOT)) for p in candidates]
                with c1:
                    if rel_options:
                        st.selectbox("Snapshot source", rel_options, key="snapshot_choice_rel")
                with c2:
                    st.selectbox("Floorplan layout", list(FLOORPLANS.keys()), key="heatmap_plan")
                with c3:
                    st.selectbox(
                        "HeatMap layer",
                        list(METRIC_META.keys()),
                        format_func=lambda m: METRIC_META[m]["label"],
                        key="hm_metric_selector",
                    )
                with c4:
                    st.checkbox("Pause updates", key="paused")
                    if st.button("Read once now"):
                        st.session_state.read_once = True
                        st.rerun()

                if base_snapshot is not None:
                    _, msg = freshness(base_snapshot, datetime.now(timezone.utc))
                    st.caption(f"Source: `{path}` · {msg}")
                elif st.session_state.read_problem:
                    st.warning(st.session_state.read_problem)


render_app()