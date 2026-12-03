"""Feature engineering for next-temperature prediction from sensor records."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from math import isfinite
from typing import Iterable, Sequence

DEFAULT_LAG = 3
DEFAULT_HUMIDITY = 45.0
DEFAULT_PRESSURE = 1013.0

FEATURE_NAMES = (
    "temp_lag_0",
    "temp_lag_1",
    "temp_lag_2",
    "temp_mean",
    "temp_delta",
    "humidity",
    "pressure",
)


def _parse_iso_time(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string (supporting trailing Z)."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def _select_channel(
    readings: Sequence[dict],
    room: str | None = None,
    sensor_id: str | None = None,
) -> tuple[str, str]:
    """Resolve the target (room, sensor_id) that supplies temperature readings."""
    counts: Counter[tuple[str, str]] = Counter()
    for row in readings:
        if row.get("metric") != "temperature":
            continue
        r_room = row.get("room")
        r_sensor = row.get("sensor_id")
        if room is not None and r_room != room:
            continue
        if sensor_id is not None and r_sensor != sensor_id:
            continue
        if isinstance(r_room, str) and isinstance(r_sensor, str):
            counts[(r_room, r_sensor)] += 1

    if not counts:
        raise ValueError(
            f"No temperature readings found for room={room!r}, sensor_id={sensor_id!r}."
        )
    return counts.most_common(1)[0][0]


def make_feature_vector(
    recent_temperatures: Sequence[float],
    humidity: float | None = None,
    pressure: float | None = None,
    *,
    lag: int = DEFAULT_LAG,
    humidity_fallback: float = DEFAULT_HUMIDITY,
    pressure_fallback: float = DEFAULT_PRESSURE,
) -> list[float]:
    """Convert recent temperatures plus optional humidity/pressure into a model feature vector.

    `recent_temperatures` should be ordered oldest-to-newest. If fewer than `lag`
    samples are available, the oldest temperature is left-padded so callers can
    still predict during warm-up.
    """
    if lag != DEFAULT_LAG:
        raise ValueError(f"Only lag={DEFAULT_LAG} is currently supported.")
    if not recent_temperatures:
        raise ValueError("At least one temperature reading is required to predict the next value.")

    temps = [float(v) for v in recent_temperatures]
    for v in temps:
        if not isfinite(v):
            raise ValueError("Temperature values must be finite numbers.")

    window = temps[-lag:]
    while len(window) < lag:
        window.insert(0, window[0])

    # Most recent first: lag_0 is current T_t, lag_1 is T_{t-1}, lag_2 is T_{t-2}.
    t0 = window[-1]
    t1 = window[-2]
    t2 = window[-3]
    mean_val = sum(window) / len(window)
    delta = t0 - t1

    hum = float(humidity_fallback if humidity is None else humidity)
    pres = float(pressure_fallback if pressure is None else pressure)
    if not isfinite(hum) or not isfinite(pres):
        raise ValueError("Humidity and pressure values must be finite numbers.")

    return [t0, t1, t2, mean_val, delta, hum, pres]


def extract_latest_features(
    readings: Iterable[dict],
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    lag: int = DEFAULT_LAG,
    humidity_fallback: float = DEFAULT_HUMIDITY,
    pressure_fallback: float = DEFAULT_PRESSURE,
) -> list[float]:
    """Extract a single feature vector from the latest state of raw sensor readings."""
    rows = list(readings)
    if not rows:
        raise ValueError("Cannot extract features from empty readings.")

    target_room, target_sensor = _select_channel(rows, room=room, sensor_id=sensor_id)

    indexed = list(enumerate(rows))
    indexed.sort(key=lambda item: (_parse_iso_time(item[1]["time"]), item[0]))

    temps: list[float] = []
    latest_humidity: float | None = None
    latest_pressure: float | None = None

    for _, row in indexed:
        if row.get("room") != target_room:
            continue
        metric = row.get("metric")
        value = float(row["value"])
        if metric == "temperature" and row.get("sensor_id") == target_sensor:
            temps.append(value)
        elif metric == "humidity" and (
            row.get("sensor_id") == target_sensor or latest_humidity is None
        ):
            latest_humidity = value
        elif metric == "pressure" and (
            row.get("sensor_id") == target_sensor or latest_pressure is None
        ):
            latest_pressure = value

    return make_feature_vector(
        temps,
        humidity=latest_humidity,
        pressure=latest_pressure,
        lag=lag,
        humidity_fallback=humidity_fallback,
        pressure_fallback=pressure_fallback,
    )


def build_training_dataset(
    readings: Iterable[dict],
    *,
    room: str | None = None,
    sensor_id: str | None = None,
    lag: int = DEFAULT_LAG,
    humidity_fallback: float = DEFAULT_HUMIDITY,
    pressure_fallback: float = DEFAULT_PRESSURE,
) -> tuple[list[list[float]], list[float]]:
    """Build supervised (X, y) pairs where each row predicts the next temperature."""
    rows = list(readings)
    if not rows:
        raise ValueError("Cannot build training dataset from empty readings.")

    target_room, target_sensor = _select_channel(rows, room=room, sensor_id=sensor_id)

    indexed = list(enumerate(rows))
    indexed.sort(key=lambda item: (_parse_iso_time(item[1]["time"]), item[0]))

    temps: list[float] = []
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
            hum_at_step.append(latest_humidity)
            pres_at_step.append(latest_pressure)

    if len(temps) <= lag:
        raise ValueError(
            f"Need more than {lag} temperature readings for ({target_room}, {target_sensor}); "
            f"got {len(temps)}."
        )

    features: list[list[float]] = []
    targets: list[float] = []
    for idx in range(lag - 1, len(temps) - 1):
        window = temps[idx - lag + 1 : idx + 1]
        vec = make_feature_vector(
            window,
            humidity=hum_at_step[idx],
            pressure=pres_at_step[idx],
            lag=lag,
            humidity_fallback=humidity_fallback,
            pressure_fallback=pressure_fallback,
        )
        features.append(vec)
        targets.append(temps[idx + 1])

    return features, targets
