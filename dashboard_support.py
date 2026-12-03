"""The browser boundary: read a snapshot, check its shape, prepare display data.

This module has no Streamlit dependency and NEVER starts sensor acquisition.
V3 and V4 are the small reader/presentation exercises. Other helpers are supplied.
"""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from records import UNITS
from trend_analysis import finite_number, instant

MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
MAX_RAW_TAIL_LINES = 20000


def validate_snapshot(document: dict) -> dict:
    """WORKED: check the fields used by the page; allow additional metadata.

Reject inconsistent counts or curve lengths rather than drawing a misleading
plot. This checks the interface, not whether the publisher's arithmetic is right.
"""
    try:
        series, points, summary = (document[k] for k in ("series", "points", "summary"))
        if not all(isinstance(series[k], str) and series[k].strip()
                   for k in ("room", "sensor_id", "metric", "unit")):
            raise ValueError("The series identity must contain non-empty text.")
        if UNITS.get(series["metric"]) != series["unit"]:
            raise ValueError("Unsupported metric/unit pair.")
        if not isinstance(points, list):
            raise ValueError("points must be an array.")
        times = []
        for point in points:
            times.append(instant(point["time"]))
            if not finite_number(point["value"]):
                raise ValueError("Point values must be finite numbers.")
        if times != sorted(times):
            raise ValueError("Snapshot points must be ordered by time.")
        count = summary["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count != len(points):
            raise ValueError("Summary count must equal the number of displayed points.")
        for name in ("mean", "minimum", "maximum", "median", "sample_sd"):
            value = summary[name]
            if value is not None and not finite_number(value):
                raise ValueError(f"Invalid summary field: {name}.")
        if document.get("status") not in {"running", "completed", "interrupted", "failed"}:
            raise ValueError("Unrecognised recorded run status.")
        if document.get("source_mode", "simulation") not in {"files", "simulation", "demo"}:
            raise ValueError("Unrecognised source mode.")
        for name in ("published_at", "started_at"):
            if document.get(name) is not None:
                instant(document[name])
        interval = document.get("expected_interval_seconds")
        if interval is not None and (not finite_number(interval) or interval <= 0):
            raise ValueError("The expected interval must be positive.")
        analysis = document.get("analysis")
        if analysis is not None:
            size = analysis["moving_average_samples"]
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("Invalid moving-average sample count.")
            for curve in (analysis["moving_average"], analysis["trend"]["fitted_values"]):
                if not isinstance(curve, list) or len(curve) != len(points):
                    raise ValueError("Analysis curves must align with displayed points.")
                if not all(v is None or finite_number(v) for v in curve):
                    raise ValueError("Analysis curves must contain finite values or null.")
            for name in ("slope_per_minute", "value_at_start"):
                v = analysis["trend"][name]
                if v is not None and not finite_number(v):
                    raise ValueError("Invalid linear-trend result.")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Not a dashboard snapshot: required fields are missing or malformed.") from error
    return document


def read_snapshot(path: Path) -> dict:
    """SOLUTION V3: read ONE JSON document, then validate it. Do not cache the file.

Read at most MAX_SNAPSHOT_BYTES + 1 bytes; reject an oversized file. The caller
handles missing/invalid files and retains the last good view. Do not return {} on
failure: that would hide an error. Do not modify or write the source file.
"""
    with Path(path).open("rb") as stream:
        content = stream.read(MAX_SNAPSHOT_BYTES + 1)
    if len(content) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Snapshot too large. Select latest.json, not raw.jsonl.")
    return validate_snapshot(json.loads(content.decode("utf-8")))


def chart_columns(snapshot: dict) -> dict:
    """SOLUTION V4: arrange existing results into equal-length plotting columns.

Convert timestamp strings to aware UTC datetimes. Always include the measured
values. Add moving-average and fitted-trend columns only when analysis exists.
Do not calculate statistics again, change the snapshot, or invent timestamps.
"""
    points = snapshot["points"]
    columns = {"Time (UTC)": [instant(p["time"]) for p in points],
               "Measurement": [p["value"] for p in points]}
    analysis = snapshot.get("analysis")
    if analysis is not None:
        columns["Moving average"] = list(analysis["moving_average"])
        columns["Linear trend"] = list(analysis["trend"]["fitted_values"])
    return columns


def freshness(snapshot: dict, now: datetime) -> tuple[str, str]:
    """WORKED: describe measurement age, not an invented collector heartbeat.

Completed file results are historical, not broken live feeds. A saved 'running'
status alone is never proof that the collector is still alive.
"""
    status = snapshot["status"]
    if status == "failed":
        return "error", "Collector reported a failure. These are the last saved results."
    if snapshot.get("source_mode") in {"files", "demo"}:
        return "info", "Offline result: historical timestamps are expected."
    if status != "running":
        return "info", f"Acquisition {status}. This is the final saved window."
    points = snapshot["points"]
    stamp = points[-1]["time"] if points else snapshot.get("started_at", snapshot.get("published_at"))
    if stamp is None:
        return "warning", "Running is the last saved status; data age is unavailable."
    age = (now.astimezone(timezone.utc) - instant(stamp)).total_seconds()
    if age < -2:
        return "warning", "Timestamp is in the future. Check the computer clocks."
    threshold = max(5.0, 3.0 * (snapshot.get("expected_interval_seconds") or 5.0))
    if age > threshold:
        return "warning", f"Stale data: no selected measurement for {age:.1f} s (limit {threshold:g} s)."
    if not points:
        return "info", "Waiting for the first selected measurement."
    return "success", f"Recent measurement: {max(age, 0):.1f} s old. Saved status: running."


def _iter_raw_records(snapshot_path: Path):
    """Yield parsed JSON objects from the sibling raw.jsonl file if present."""
    if snapshot_path is None:
        return
    raw_path = Path(snapshot_path).parent / "raw.jsonl"
    if not raw_path.is_file():
        return
    try:
        with raw_path.open("r", encoding="utf-8") as stream:
            tail = deque(stream, maxlen=MAX_RAW_TAIL_LINES)
    except OSError:
        return
    for line in tail:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            yield rec


def list_session_channels(snapshot_path: Path) -> list[dict]:
    """Discover available (room, metric, sensor_id) channels in the session's raw.jsonl."""
    seen: dict[tuple[str, str], dict] = {}
    for rec in _iter_raw_records(snapshot_path):
        room = rec.get("room")
        metric = rec.get("metric")
        if not isinstance(room, str) or not room.strip():
            continue
        if not isinstance(metric, str) or metric not in UNITS:
            continue
        key = (room, metric)
        if key not in seen:
            sensor_id = rec.get("sensor_id") or f"{room.lower().replace(' ', '_')}_{metric}"
            seen[key] = {
                "room": room,
                "metric": metric,
                "sensor_id": str(sensor_id),
                "unit": UNITS[metric],
            }
    return list(seen.values())


def build_channel_snapshot(
    base_snapshot: dict,
    snapshot_path: Path,
    room: str,
    metric: str,
    window_size: int = 60,
) -> dict:
    """Build a snapshot dict for the chosen (room, metric) from the session's raw.jsonl."""
    base_series = base_snapshot.get("series", {})
    if base_series.get("room") == room and base_series.get("metric") == metric:
        return base_snapshot

    matched: list[tuple[datetime, str, float]] = []
    sensor_id = None
    total_records = 0

    for rec in _iter_raw_records(snapshot_path):
        total_records += 1
        if rec.get("room") != room or rec.get("metric") != metric:
            continue
        ts = rec.get("time") or rec.get("timestamp")
        val = rec.get("value")
        if not isinstance(ts, str) or not finite_number(val):
            continue
        try:
            dt = instant(ts)
        except ValueError:
            continue
        if rec.get("sensor_id"):
            sensor_id = str(rec["sensor_id"])
        matched.append((dt, ts, float(val)))

    if not matched:
        return base_snapshot

    matched.sort(key=lambda item: item[0])
    window = matched[-max(1, int(window_size)):]
    points = [{"time": ts, "value": val} for _, ts, val in window]
    values = [val for _, _, val in window]

    summary = {
        "count": len(values),
        "mean": statistics.mean(values),
        "minimum": min(values),
        "maximum": max(values),
        "median": statistics.median(values),
        "sample_sd": statistics.stdev(values) if len(values) >= 2 else None,
    }

    resolved_sensor = sensor_id or f"{room.lower().replace(' ', '_')}_{metric}"
    unit = UNITS.get(metric, base_series.get("unit", ""))

    return {
        "series": {
            "room": room,
            "sensor_id": resolved_sensor,
            "metric": metric,
            "unit": unit,
        },
        "points": points,
        "summary": summary,
        "status": base_snapshot.get("status", "running"),
        "source_mode": base_snapshot.get("source_mode", "simulation"),
        "published_at": base_snapshot.get("published_at"),
        "started_at": base_snapshot.get("started_at"),
        "expected_interval_seconds": base_snapshot.get("expected_interval_seconds"),
        "records_saved": total_records or base_snapshot.get("records_saved"),
        "selected_records": len(matched),
        "analysis": None,
    }
