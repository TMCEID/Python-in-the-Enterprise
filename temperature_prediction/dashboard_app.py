"""Streamlit dashboard for per-room AI next-temperature prediction and low-temp warnings.

Start from the project root with:
    python -m streamlit run temperature_prediction/dashboard_app.py --server.address=127.0.0.1
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from readers import read_data  # noqa: E402
from streaming import iter_jsonl  # noqa: E402

from temperature_prediction.features import _parse_iso_time  # noqa: E402
from temperature_prediction.model import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    NextTemperatureModel,
    predict_next_temperature,
)
from temperature_prediction.pipeline import (  # noqa: E402
    evaluate_rooms_status,
    train_from_generators,
    train_from_readings,
)


def _discover_sources() -> list[Path]:
    """List available recorded sessions and sample sensor datasets."""
    sources: list[Path] = []
    sessions_dir = PROJECT_ROOT / "output" / "sessions"
    if sessions_dir.exists():
        sources.extend(sorted(sessions_dir.glob("*/raw.jsonl"), reverse=True))
    for fallback in (
        PROJECT_ROOT / "data" / "readings.csv",
        PROJECT_ROOT / "data" / "readings.jsonl",
    ):
        if fallback.exists():
            sources.append(fallback)
    return sources


def _load_readings(path: Path) -> list[dict]:
    """Load readings from a CSV, JSON, or JSONL sensor file."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return list(iter_jsonl(path))
    if suffix == ".csv":
        return read_data(path, "csv")
    if suffix == ".json":
        return read_data(path, "json")
    raise ValueError(f"Unsupported data file extension: {path.suffix}")


def _ensure_model() -> NextTemperatureModel:
    """Load the saved ML model, or train a default one from generators if missing."""
    if not DEFAULT_MODEL_PATH.exists():
        model, _ = train_from_generators(save_path=DEFAULT_MODEL_PATH)
        return model
    return NextTemperatureModel.load(DEFAULT_MODEL_PATH)


def _format_num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


st.set_page_config(page_title="AI Temperature Predictor", layout="wide")
st.title("AI Room Temperature Predictor")
st.caption("Compare real room temperatures against AI next-step forecasts and monitor low-temperature warnings")

with st.sidebar:
    st.header("Data source")
    if st.button("Rescan sessions"):
        st.rerun()

    discovered = _discover_sources()
    options = [str(p.relative_to(PROJECT_ROOT)) for p in discovered] + ["Custom path"]
    # Prefer the multi-room data/readings.csv or newest multi-sensor session when available
    choice = st.selectbox("Sensor recording", options, index=0, key="ml_source_choice")
    if choice == "Custom path":
        custom_text = st.text_input("Path to raw.jsonl / csv / json", value="", key="ml_custom_path")
        source_path = (PROJECT_ROOT / custom_text.strip()).resolve() if custom_text.strip() else None
    else:
        source_path = (PROJECT_ROOT / choice).resolve()

    paused = st.checkbox("Pause auto-refresh", value=False, key="ml_paused")
    refresh_seconds = st.selectbox("Refresh interval (seconds)", [2, 5, 10], index=1, key="ml_refresh_s")

    st.divider()
    st.header("Alert threshold")
    low_temp_threshold = st.number_input(
        "Low temperature warning below (°C)",
        min_value=-50.0,
        max_value=50.0,
        value=19.0,
        step=0.5,
        key="ml_low_threshold",
    )

    st.divider()
    st.header("ML model")
    if st.button("Retrain on generators", key="ml_retrain_gen"):
        trained, gen_metrics = train_from_generators(save_path=DEFAULT_MODEL_PATH)
        st.success(f"Retrained on generators (MAE: {gen_metrics['mae']:.3f} °C)")

    model = _ensure_model()
    meta = model.metadata
    st.caption(
        f"Source: {meta.get('source', 'saved')} · "
        f"Samples: {meta.get('training_samples', '—')}"
    )
    eval_meta = meta.get("evaluation") or {}
    if "mae" in eval_meta:
        st.caption(f"Eval MAE: {eval_meta['mae']:.3f} °C · RMSE: {eval_meta['rmse']:.3f} °C")

    if source_path is not None and source_path.exists():
        if st.button("Retrain on selected data", key="ml_retrain_data"):
            try:
                loaded_rows = _load_readings(source_path)
                _, data_metrics = train_from_readings(
                    loaded_rows,
                    save_path=DEFAULT_MODEL_PATH,
                    source_label=f"file:{source_path.name}",
                )
                model = _ensure_model()
                st.success(f"Retrained on {source_path.name} (MAE: {data_metrics['mae']:.3f} °C)")
            except (OSError, ValueError) as err:
                st.error(f"Could not train on selected file: {err}")


@st.fragment(run_every=None if paused else refresh_seconds)
def render_prediction_view() -> None:
    if source_path is None or not source_path.exists():
        st.warning("Select a valid sensor recording file (`raw.jsonl` or `readings.csv`).")
        return

    try:
        readings = _load_readings(source_path)
    except (OSError, ValueError) as err:
        st.error(f"Failed to read {source_path.name}: {err}")
        return

    if not readings:
        st.info("The selected file does not contain any readings yet.")
        return

    active_model = _ensure_model()
    try:
        room_statuses = evaluate_rooms_status(
            readings,
            low_temp_threshold=low_temp_threshold,
            model=active_model,
        )
    except ValueError as err:
        st.warning(str(err))
        return

    warnings = [r for r in room_statuses if r["is_warning"]]
    if warnings:
        names = ", ".join(f"{r['room']} ({r['sensor_id']})" for r in warnings)
        st.warning(
            f"WARNING — Low temperature detected in: {names} "
            f"(threshold: {low_temp_threshold:.1f} °C)"
        )
    else:
        st.success(
            f"OK — All {len(room_statuses)} room(s) are at or above {low_temp_threshold:.1f} °C"
        )

    st.subheader("Per-room AI forecast vs real temperature")
    cols = st.columns(len(room_statuses))
    for col, room_info in zip(cols, room_statuses):
        with col:
            badge = "WARNING" if room_info["is_warning"] else "OK"
            st.markdown(f"**{room_info['room']}** (`{room_info['sensor_id']}`) — `{badge}`")
            st.metric(
                "AI Predicted Next (°C)",
                f"{room_info['next_temperature']:.2f}",
                delta=f"{room_info['delta_vs_real']:+.2f} vs real",
            )
            st.write(
                f"Real: **{room_info['latest_temperature']:.2f} °C** · "
                f"Prev AI Pred: **{_format_num(room_info['last_step_predicted'])} °C**"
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
            "Check": r["status_reason"],
        }
        for r in room_statuses
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Real vs AI predicted temperature over time")
    room_labels = [f"{r['room']} ({r['sensor_id']})" for r in room_statuses]
    selected_label = st.selectbox("Inspect room", room_labels, index=0, key="ml_room_select")
    selected_room = room_statuses[room_labels.index(selected_label)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest real (°C)", f"{selected_room['latest_temperature']:.3f}")
    m2.metric("AI predicted next (°C)", f"{selected_room['next_temperature']:.3f}")
    m3.metric("Last step error (°C)", _format_num(selected_room["last_step_error"], 3))
    m4.metric("Walk-forward MAE (°C)", _format_num(selected_room["walk_forward_mae"], 3))

    chart_data: dict[str, list] = {
        "Time (UTC)": [_parse_iso_time(p["time"]) for p in selected_room["points"]],
        "Real Temperature (°C)": [p["actual"] for p in selected_room["points"]],
        "AI Predicted (°C)": [p["predicted"] for p in selected_room["points"]],
    }
    st.line_chart(
        chart_data,
        x="Time (UTC)",
        y=["Real Temperature (°C)", "AI Predicted (°C)"],
        x_label="Recorded time",
        y_label="Temperature (°C)",
        height=350,
    )

    with st.expander("Interactive What-If predictor"):
        c1, c2, c3, c4, c5 = st.columns(5)
        t_prev2 = c1.number_input("Temp T-2 (°C)", value=round(selected_room["latest_temperature"] - 0.2, 2), step=0.5, key="wi_t2")
        t_prev1 = c2.number_input("Temp T-1 (°C)", value=round(selected_room["latest_temperature"] - 0.1, 2), step=0.5, key="wi_t1")
        t_curr = c3.number_input("Temp T (°C)", value=round(selected_room["latest_temperature"], 2), step=0.5, key="wi_t0")
        hum = c4.number_input("Humidity (%)", value=float(selected_room["latest_humidity"] or 45.0), step=1.0, key="wi_hum")
        pres = c5.number_input("Pressure (hPa)", value=float(selected_room["latest_pressure"] or 1013.0), step=0.5, key="wi_pres")

        what_if_pred = predict_next_temperature(
            recent_temperatures=[t_prev2, t_prev1, t_curr],
            humidity=hum,
            pressure=pres,
            model=active_model,
        )
        if what_if_pred < low_temp_threshold:
            st.warning(f"What-If Prediction: {what_if_pred:.2f} °C — WARNING (below {low_temp_threshold:.1f} °C)")
        else:
            st.success(f"What-If Prediction: {what_if_pred:.2f} °C — OK")


render_prediction_view()
