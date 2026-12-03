"""Pure calculations for the Warnings view and the header's "feels like" value.

No Streamlit, files, clocks or logging here: numbers in, numbers/dicts out, so
every function can be tested without a browser or a running sensor.

Input convention: a *sensor* is one room's latest values, the same dictionary
that heatmap_support.resolve_room_temperatures() returns:
    {"room": "Kitchen", "temp": 22.1, "humidity": 54.0, "particle_count": 34.0, ...}
Missing measurements are None and are skipped, never treated as zero. A reading
that is not a usable number (text, NaN, a negative particle count...) is treated
as missing too and reported in the room's "problems" list, so one faulty sensor
cannot break the whole view. measured_only() turns "not measured by a live
sensor" into None, so demo/estimated values never raise a warning.

The mold and air-quality scales are simple teaching heuristics, not medical or
building-science standards. All thresholds are constants below so the group can
adjust them in one place.
"""
from __future__ import annotations

from math import exp, isfinite

# --- Air particles (the project's `particle_count` metric, unit ug/m3) -------
# (upper bound inclusive, key, label, severity). Loosely based on common PM2.5
# guideline values (WHO 24 h: 15; US EPA 24 h: 35).
PARTICLE_LEVELS = (
    (15.0, "good", "Good", 0),
    (35.0, "moderate", "Moderate", 1),
    (55.0, "high", "High", 2),
    (float("inf"), "very_high", "Very high", 3),
)

# --- Mold risk (percentage 0-100) --------------------------------------------
MOLD_RH_START = 60.0   # below this relative humidity the risk is 0 %
MOLD_RH_FULL = 85.0    # at or above this humidity the humidity factor is 100 %
MOLD_LEVELS = (
    (25.0, "low", "Low", 0),
    (50.0, "moderate", "Moderate", 1),
    (75.0, "high", "High", 2),
    (float("inf"), "severe", "Severe", 3),
)

SEVERITY_LABELS = {0: "OK", 1: "Moderate", 2: "High", 3: "Critical"}


def _finite(value, name: str) -> float:
    """Return value as float; reject booleans, text, NaN and infinity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _valid(value, name: str, problems: list, minimum: float | None = None):
    """Return value as a float, or None (and note the problem) if it is unusable."""
    if value is None:
        return None
    try:
        number = _finite(value, name)
    except ValueError:
        problems.append(name)
        return None
    if minimum is not None and number < minimum:
        problems.append(name)
        return None
    return number


def _safe(function, *args):
    """Call a calculation; None if the inputs are outside what it can handle."""
    try:
        return function(*args)
    except (ValueError, ArithmeticError):  # ArithmeticError: overflow, division by zero
        return None


def apparent_temperature(temp_c: float, humidity_pct: float) -> float:
    """Feels-like temperature in C, indoors (no wind, no sun).

    Steadman's apparent temperature as used by the Australian Bureau of
    Meteorology: AT = T + 0.33 * e - 4.00 with wind speed 0, where
    e = RH/100 * 6.105 * exp(17.27 * T / (237.7 + T)) is the vapour pressure
    in hPa. Humid air feels warmer, dry air feels cooler.
    """
    temp = _finite(temp_c, "temperature")
    humidity = _clamp(_finite(humidity_pct, "humidity"), 0.0, 100.0)
    vapour = humidity / 100.0 * 6.105 * exp(17.27 * temp / (237.7 + temp))
    return temp + 0.33 * vapour - 4.0


def mold_risk_percent(temp_c: float, humidity_pct: float) -> float:
    """Mold growth risk as a percentage, from humidity and temperature.

    Mold needs both moisture and mild warmth, so the risk is the product of:
    - humidity factor: 0 below 60 % RH, rising linearly to 1 at 85 % RH;
    - temperature factor: 0 at 5 C or less, rising to 1 at 20 C, flat up to 32 C,
      then falling to 0 at 40 C.
    """
    temp = _finite(temp_c, "temperature")
    humidity = _clamp(_finite(humidity_pct, "humidity"), 0.0, 100.0)
    humidity_factor = _clamp((humidity - MOLD_RH_START) / (MOLD_RH_FULL - MOLD_RH_START))
    if temp < 20.0:
        temp_factor = _clamp((temp - 5.0) / 15.0)
    elif temp <= 32.0:
        temp_factor = 1.0
    else:
        temp_factor = _clamp((40.0 - temp) / 8.0)
    return round(100.0 * humidity_factor * temp_factor, 1)


def _classify(value: float, levels: tuple) -> dict:
    for upper, key, label, severity in levels:
        if value <= upper:
            return {"level": key, "label": label, "severity": severity}
    raise AssertionError("The last level has an infinite bound.")  # pragma: no cover


def particle_level(value: float) -> dict:
    """Classify a particle concentration (ug/m3) into level/label/severity."""
    amount = _finite(value, "particle concentration")
    if amount < 0:
        raise ValueError("particle concentration cannot be negative.")
    return _classify(amount, PARTICLE_LEVELS)


def mold_level(percent: float) -> dict:
    """Classify a mold risk percentage into level/label/severity."""
    return _classify(_finite(percent, "mold risk"), MOLD_LEVELS)


def room_status(sensor: dict) -> dict:
    """All derived values for one room. Unavailable or unusable inputs become None."""
    problems: list[str] = []
    temp = _valid(sensor.get("temp"), "temperature", problems)
    humidity = _valid(sensor.get("humidity"), "humidity", problems)
    particles = _valid(sensor.get("particle_count"), "particle concentration",
                       problems, minimum=0.0)

    feels = None
    mold = None
    if temp is not None and humidity is not None:
        feels = _safe(apparent_temperature, temp, humidity)
        if feels is None:
            problems.append("temperature/humidity out of range")
        else:
            feels = round(feels, 1)
        mold = _safe(mold_risk_percent, temp, humidity)
    particle = particle_level(particles) if particles is not None else None
    mold_info = mold_level(mold) if mold is not None else None

    severities = [x["severity"] for x in (particle, mold_info) if x is not None]
    return {
        "room": sensor.get("room", "Unknown room"),
        "temp": temp,
        "humidity": humidity,
        "particle_count": particles,
        "feels_like": feels,
        "mold_risk": mold,
        "mold": mold_info,
        "particles": particle,
        "severity": max(severities, default=0),
        "problems": problems,
    }


def collect_alerts(sensors: list[dict]) -> list[dict]:
    """Active warnings (severity >= 1) for all rooms, worst first, then by room."""
    alerts = []
    for sensor in sensors:
        status = room_status(sensor)
        if status["particles"] and status["particles"]["severity"] >= 1:
            info = status["particles"]
            alerts.append({
                "room": status["room"], "kind": "particles", "severity": info["severity"],
                "level": info["level"],
                "message": f'{status["room"]}: air particles {info["label"].lower()} '
                           f'({status["particle_count"]:.1f} ug/m3)',
            })
        if status["mold"] and status["mold"]["severity"] >= 1:
            info = status["mold"]
            alerts.append({
                "room": status["room"], "kind": "mold", "severity": info["severity"],
                "level": info["level"],
                "message": f'{status["room"]}: mold risk {info["label"].lower()} '
                           f'({status["mold_risk"]:.0f} %, humidity {status["humidity"]:.0f} %)',
            })
    alerts.sort(key=lambda a: (-a["severity"], a["room"], a["kind"]))
    return alerts


def house_summary(sensors: list[dict]) -> dict:
    """House-wide averages for the persistent header.

    avg_temp averages every room that reports a temperature. avg_feels_like
    averages only rooms that also report humidity. Both are None if no room
    qualifies, so the page can show a dash instead of an invented number.
    """
    temps: list[float] = []
    feels: list[float] = []
    for sensor in sensors:
        ignored: list[str] = []
        temp = _valid(sensor.get("temp"), "temperature", ignored)
        humidity = _valid(sensor.get("humidity"), "humidity", ignored)
        if temp is None:
            continue
        temps.append(temp)
        if humidity is not None:
            value = _safe(apparent_temperature, temp, humidity)
            if value is not None:
                feels.append(value)
    return {
        "avg_temp": round(sum(temps) / len(temps), 1) if temps else None,
        "avg_feels_like": round(sum(feels) / len(feels), 1) if feels else None,
        "rooms_with_temperature": len(temps),
        "rooms_total": len(sensors),
    }


def measured_only(sensors: list[dict]) -> list[dict]:
    """Copy of `sensors` where only values from a live sensor are kept.

    heatmap_support.resolve_room_temperatures() fills gaps with fixed demo values
    and an "Estimated gradient" temperature so the floorplan always has colours.
    That is right for a picture, wrong for a warning: a made-up humidity must
    never produce a mold alert. A value is kept when
    - temp: the room has a live temperature (is_live);
    - humidity / particle_count: the metric appears in the room's live "stats".
    Everything else becomes None. A sensor without an "is_live" key is plain
    measured data and is returned unchanged.
    """
    result = []
    for sensor in sensors:
        if "is_live" not in sensor:
            result.append(sensor)
            continue
        measured = sensor.get("stats") or {}
        clean = dict(sensor)
        if not sensor["is_live"]:
            clean["temp"] = None
            if "temperature" in clean:
                clean["temperature"] = None
        for key in ("humidity", "particle_count"):
            if key not in measured:
                clean[key] = None
        result.append(clean)
    return result
