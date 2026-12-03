"""Training and live-prediction pipelines wired to the project's sensor generators."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path
import sys
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from readers import read_data  # noqa: E402
from run_configuration import load_run_config  # noqa: E402
from simulation import simulate_sensors  # noqa: E402
from streaming import iter_jsonl  # noqa: E402

from temperature_prediction.features import (  # noqa: E402
    DEFAULT_LAG,
    _parse_iso_time,
    _select_channel,
    build_training_dataset,
    make_feature_vector,
)
from temperature_prediction.model import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    NextTemperatureModel,
    predict_next_temperature,
)

DEFAULT_SIMULATION_CONFIG = PROJECT_ROOT / "config" / "dashboard_live.json"


class _VirtualClock:
    """Deterministic virtual clock so `simulate_sensors` runs fast offline."""

    def __init__(self, start_utc: datetime | None = None) -> None:
        self.elapsed = 0.0
        self.start_utc = start_utc or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    def monotonic(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.elapsed += seconds

    def now(self) -> datetime:
        return self.start_utc + timedelta(seconds=self.elapsed)


def generate_readings_fast(
    sensors: list[dict],
    n_readings: int,
) -> list[dict]:
    """Run `simulation.simulate_sensors` with a virtual clock to collect `n_readings`."""
    if n_readings < 1:
        raise ValueError("n_readings must be a positive integer.")
    clock = _VirtualClock()
    stream = simulate_sensors(
        sensors,
        clock=clock.monotonic,
        sleep=clock.sleep,
        now=clock.now,
    )
    try:
        return list(islice(stream, n_readings))
    finally:
        stream.close()


def train_from_readings(
    readings: Iterable[dict],
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    alpha: float = 1.0,
    lag: int = DEFAULT_LAG,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
    source_label: str = "readings",
) -> tuple[NextTemperatureModel, dict]:
    """Train and optionally save a `NextTemperatureModel` from sensor readings."""
    rows = list(readings)
    features, targets = build_training_dataset(
        rows,
        room=room,
        sensor_id=sensor_id,
        lag=lag,
    )

    metrics: dict[str, float]
    if len(features) >= 10:
        split = max(5, int(len(features) * 0.8))
        if split < len(features):
            eval_model = NextTemperatureModel(alpha=alpha, lag=lag)
            eval_model.fit(features[:split], targets[:split])
            metrics = eval_model.evaluate(features[split:], targets[split:])
            metrics["split"] = "holdout_20pct"
        else:
            eval_model = NextTemperatureModel(alpha=alpha, lag=lag).fit(features, targets)
            metrics = eval_model.evaluate(features, targets)
            metrics["split"] = "in_sample"
    else:
        eval_model = NextTemperatureModel(alpha=alpha, lag=lag).fit(features, targets)
        metrics = eval_model.evaluate(features, targets)
        metrics["split"] = "in_sample"

    model = NextTemperatureModel(alpha=alpha, lag=lag)
    model.fit(
        features,
        targets,
        metadata={
            "source": source_label,
            "room": room,
            "sensor_id": sensor_id,
            "training_samples": len(features),
            "evaluation": metrics,
        },
    )
    if save_path is not None:
        model.save(save_path)
    return model, metrics


def train_from_generators(
    config_path: Path | str = DEFAULT_SIMULATION_CONFIG,
    *,
    n_readings: int = 600,
    room: str | None = None,
    sensor_id: str | None = None,
    alpha: float = 1.0,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> tuple[NextTemperatureModel, dict]:
    """Generate multi-sensor readings from a simulation config and train the model."""
    config = load_run_config(Path(config_path))
    if config["mode"] != "simulation":
        raise ValueError(f"{config_path} must be a simulation configuration.")
    target_room = room if room is not None else config["selection"]["room"]
    target_sensor = sensor_id if sensor_id is not None else config["selection"]["sensor_id"]
    readings = generate_readings_fast(config["simulation"]["sensors"], n_readings=n_readings)
    return train_from_readings(
        readings,
        room=target_room,
        sensor_id=target_sensor,
        alpha=alpha,
        save_path=save_path,
        source_label=f"generator:{Path(config_path).name}",
    )


def train_from_session(
    session_or_jsonl: Path | str,
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    alpha: float = 1.0,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> tuple[NextTemperatureModel, dict]:
    """Train the model from a recorded session folder or `raw.jsonl` file."""
    target = Path(session_or_jsonl)
    jsonl_path = target / "raw.jsonl" if target.is_dir() else target
    readings = list(iter_jsonl(jsonl_path))
    return train_from_readings(
        readings,
        room=room,
        sensor_id=sensor_id,
        alpha=alpha,
        save_path=save_path,
        source_label=f"session:{jsonl_path}",
    )


def train_from_file(
    data_path: Path | str,
    fmt: str = "csv",
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    alpha: float = 1.0,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> tuple[NextTemperatureModel, dict]:
    """Train the model from a finite CSV, JSON, or JSONL sensor file."""
    readings = read_data(Path(data_path), fmt)
    return train_from_readings(
        readings,
        room=room,
        sensor_id=sensor_id,
        alpha=alpha,
        save_path=save_path,
        source_label=f"file:{data_path}",
    )


def find_latest_session_jsonl(sessions_dir: Path | str = PROJECT_ROOT / "output" / "sessions") -> Path:
    """Return the newest recorded `raw.jsonl` under `output/sessions`."""
    candidates = sorted(Path(sessions_dir).glob("*/raw.jsonl"), reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No raw.jsonl sessions found under {sessions_dir}.")
    return candidates[0]


def predict_from_session(
    session_or_jsonl: Path | str | None = None,
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> float:
    """Load a recorded session (or newest session) and return the next predicted temperature."""
    if session_or_jsonl is None:
        jsonl_path = find_latest_session_jsonl()
    else:
        target = Path(session_or_jsonl)
        jsonl_path = target / "raw.jsonl" if target.is_dir() else target
    readings = list(iter_jsonl(jsonl_path))
    return predict_next_temperature(
        readings,
        room=room,
        sensor_id=sensor_id,
        model_path=model_path,
    )


def run_generator_prediction_demo(
    config_path: Path | str = DEFAULT_SIMULATION_CONFIG,
    *,
    n_readings: int = 30,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> list[dict[str, float]]:
    """Stream readings from the generator and compare predicted vs actual next temperature."""
    config = load_run_config(Path(config_path))
    if config["mode"] != "simulation":
        raise ValueError(f"{config_path} must be a simulation configuration.")
    room = config["selection"]["room"]
    sensor_id = config["selection"]["sensor_id"]

    if not Path(model_path).exists():
        train_from_generators(config_path, save_path=model_path)
    model = NextTemperatureModel.load(model_path)

    readings = generate_readings_fast(config["simulation"]["sensors"], n_readings=n_readings)
    history: list[dict] = []
    results: list[dict[str, float]] = []
    pending_prediction: float | None = None

    for row in readings:
        history.append(row)
        if row["room"] == room and row["sensor_id"] == sensor_id and row["metric"] == "temperature":
            actual = float(row["value"])
            if pending_prediction is not None:
                results.append(
                    {
                        "actual": actual,
                        "predicted": pending_prediction,
                        "abs_error": abs(actual - pending_prediction),
                    }
                )
            pending_prediction = predict_next_temperature(
                history,
                room=room,
                sensor_id=sensor_id,
                model=model,
            )

    return results


def list_temperature_channels(readings: Iterable[dict]) -> list[tuple[str, str]]:
    """Return sorted unique (room, sensor_id) pairs that emit temperature readings."""
    seen: set[tuple[str, str]] = set()
    for row in readings:
        if row.get("metric") == "temperature":
            room = row.get("room")
            sensor_id = row.get("sensor_id")
            if isinstance(room, str) and isinstance(sensor_id, str):
                seen.add((room, sensor_id))
    return sorted(seen)


def predict_series_and_next(
    readings: Iterable[dict],
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    model: NextTemperatureModel | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict:
    """Compute walk-forward predicted vs actual series and the next temperature forecast."""
    rows = list(readings)
    if not rows:
        raise ValueError("No readings provided.")

    active_model = model if model is not None else NextTemperatureModel.load(model_path)
    target_room, target_sensor = _select_channel(rows, room=room, sensor_id=sensor_id)

    indexed = list(enumerate(rows))
    indexed.sort(key=lambda item: (_parse_iso_time(item[1]["time"]), item[0]))

    temps: list[float] = []
    temp_times: list[str] = []
    hum_at_step: list[float | None] = []
    pres_at_step: list[float | None] = []
    latest_humidity: float | None = None
    latest_pressure: float | None = None

    for _, row in indexed:
        if row.get("room") != target_room:
            continue
        metric = row.get("metric")
        value = float(row["value"])
        if metric == "humidity" and (
            row.get("sensor_id") == target_sensor or latest_humidity is None
        ):
            latest_humidity = value
        elif metric == "pressure" and (
            row.get("sensor_id") == target_sensor or latest_pressure is None
        ):
            latest_pressure = value
        elif metric == "temperature" and row.get("sensor_id") == target_sensor:
            temps.append(value)
            temp_times.append(str(row["time"]))
            hum_at_step.append(latest_humidity)
            pres_at_step.append(latest_pressure)

    points: list[dict] = []
    errors: list[float] = []
    for idx in range(len(temps)):
        predicted_here: float | None = None
        abs_error: float | None = None
        if idx >= 1:
            vec = make_feature_vector(
                temps[:idx],
                humidity=hum_at_step[idx - 1],
                pressure=pres_at_step[idx - 1],
                lag=active_model.lag,
                humidity_fallback=active_model.humidity_default,
                pressure_fallback=active_model.pressure_default,
            )
            predicted_here = active_model.predict_features(vec)
            abs_error = abs(temps[idx] - predicted_here)
            errors.append(abs_error)
        points.append(
            {
                "time": temp_times[idx],
                "actual": temps[idx],
                "predicted": predicted_here,
                "abs_error": abs_error,
            }
        )

    next_vec = make_feature_vector(
        temps,
        humidity=latest_humidity,
        pressure=latest_pressure,
        lag=active_model.lag,
        humidity_fallback=active_model.humidity_default,
        pressure_fallback=active_model.pressure_default,
    )
    next_temp = active_model.predict_features(next_vec)
    latest_temp = temps[-1]

    return {
        "room": target_room,
        "sensor_id": target_sensor,
        "latest_time": temp_times[-1],
        "latest_temperature": latest_temp,
        "latest_humidity": latest_humidity,
        "latest_pressure": latest_pressure,
        "next_temperature": next_temp,
        "delta_vs_real": next_temp - latest_temp,
        "last_step_predicted": points[-1]["predicted"],
        "last_step_error": points[-1]["abs_error"],
        "walk_forward_mae": (sum(errors) / len(errors)) if errors else None,
        "points": points,
    }


def _annotate_room_status(summary: dict, low_temp_threshold: float, source_label: str) -> dict:
    """Attach low-temperature WARNING/OK status fields to a room prediction summary."""
    low_real = summary["latest_temperature"] < low_temp_threshold
    low_pred = summary["next_temperature"] < low_temp_threshold
    is_warning = low_real or low_pred
    if low_real and low_pred:
        reason = f"Real & predicted < {low_temp_threshold:.1f} °C"
    elif low_real:
        reason = f"Real temp < {low_temp_threshold:.1f} °C"
    elif low_pred:
        reason = f"Predicted temp < {low_temp_threshold:.1f} °C"
    else:
        reason = f"Within normal range (>= {low_temp_threshold:.1f} °C)"

    summary["status"] = "WARNING" if is_warning else "OK"
    summary["is_warning"] = is_warning
    summary["status_reason"] = reason
    summary["data_source"] = source_label
    return summary


def evaluate_rooms_status(
    readings: Iterable[dict],
    *,
    low_temp_threshold: float = 19.0,
    model: NextTemperatureModel | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    source_label: str = "readings",
) -> list[dict]:
    """Predict next temperature and check low-temperature WARNING/OK status for every room."""
    rows = list(readings)
    active_model = model if model is not None else NextTemperatureModel.load(model_path)
    channels = list_temperature_channels(rows)
    if not channels:
        raise ValueError("No temperature channels found in readings.")

    results: list[dict] = []
    for room, sensor_id in channels:
        summary = predict_series_and_next(
            rows,
            room=room,
            sensor_id=sensor_id,
            model=active_model,
        )
        results.append(_annotate_room_status(summary, low_temp_threshold, source_label))
    return results


def predict_dashboard_rooms(
    snapshot: dict,
    snapshot_path: Path | None,
    floorplan_sensors: Sequence[dict] | None = None,
    *,
    low_temp_threshold: float = 19.0,
    model: NextTemperatureModel | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> list[dict]:
    """Produce per-room AI temperature predictions and WARNING/OK statuses for dashboard.py."""
    active_model = model
    if active_model is None:
        if Path(model_path).exists():
            active_model = NextTemperatureModel.load(model_path)
        else:
            active_model, _ = train_from_generators(save_path=model_path)

    if snapshot_path is not None:
        raw_file = Path(snapshot_path).resolve().parent / "raw.jsonl"
        if raw_file.is_file():
            raw_rows = list(iter_jsonl(raw_file))
            if list_temperature_channels(raw_rows):
                return evaluate_rooms_status(
                    raw_rows,
                    low_temp_threshold=low_temp_threshold,
                    model=active_model,
                    source_label="raw.jsonl",
                )

    series = snapshot.get("series", {})
    raw_points = snapshot.get("points", [])
    if series.get("metric") == "temperature" and raw_points:
        snapshot_rows = [
            {
                "time": pt["time"],
                "room": series.get("room", "room"),
                "sensor_id": series.get("sensor_id", "sensor"),
                "metric": "temperature",
                "value": float(pt["value"]),
                "unit": series.get("unit", "C"),
            }
            for pt in raw_points
        ]
        base_series = predict_series_and_next(snapshot_rows, model=active_model)
    else:
        base_series = None

    if not floorplan_sensors:
        if base_series is None:
            return []
        return [_annotate_room_status(base_series, low_temp_threshold, "snapshot")]

    results: list[dict] = []
    base_points = base_series["points"] if base_series is not None else []
    base_latest = base_series["latest_temperature"] if base_series is not None else None

    for sensor in floorplan_sensors:
        room_temp = float(sensor["temp"])
        humidity = sensor.get("humidity")
        pressure = sensor.get("pressure")
        if base_points and base_latest is not None:
            shift = room_temp - base_latest
            room_rows = [
                {
                    "time": pt["time"],
                    "room": sensor["room"],
                    "sensor_id": sensor["sensor_id"],
                    "metric": "temperature",
                    "value": pt["actual"] + shift,
                    "unit": "C",
                }
                for pt in base_points
            ]
            if humidity is not None:
                room_rows.append(
                    {
                        "time": base_points[-1]["time"],
                        "room": sensor["room"],
                        "sensor_id": sensor["sensor_id"],
                        "metric": "humidity",
                        "value": float(humidity),
                        "unit": "%",
                    }
                )
            if pressure is not None:
                room_rows.append(
                    {
                        "time": base_points[-1]["time"],
                        "room": sensor["room"],
                        "sensor_id": sensor["sensor_id"],
                        "metric": "pressure",
                        "value": float(pressure),
                        "unit": "hPa",
                    }
                )
            summary = predict_series_and_next(
                room_rows,
                room=sensor["room"],
                sensor_id=sensor["sensor_id"],
                model=active_model,
            )
        else:
            delta = float(sensor.get("delta", 0.0))
            recent = [room_temp - 2.0 * delta, room_temp - delta, room_temp]
            next_temp = predict_next_temperature(
                recent_temperatures=recent,
                humidity=humidity,
                pressure=pressure,
                model=active_model,
            )
            summary = {
                "room": sensor["room"],
                "sensor_id": sensor["sensor_id"],
                "latest_time": snapshot.get("published_at", ""),
                "latest_temperature": room_temp,
                "latest_humidity": humidity,
                "latest_pressure": pressure,
                "next_temperature": next_temp,
                "delta_vs_real": next_temp - room_temp,
                "last_step_predicted": None,
                "last_step_error": None,
                "walk_forward_mae": None,
                "points": [],
            }
        results.append(
            _annotate_room_status(
                summary,
                low_temp_threshold,
                sensor.get("source", "floorplan"),
            )
        )
    return results
