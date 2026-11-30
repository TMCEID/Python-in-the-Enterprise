"""Interactive 3D/4D WebGL architectural heatmap for the whole house.

Self-contained module (no Streamlit dependency) following dashboard_support.py
conventions: UI reruns never trigger sensor acquisition.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path

METRIC_META: dict[str, dict] = {
    "temperature": {
        "label": "Temperature",
        "unit": "°C",
        "min_span": 3.0,
        "pad": 0.8,
        "stops": [
            [0.00, [43, 108, 176]],    # #2b6cb0
            [0.30, [56, 161, 105]],    # #38a169
            [0.55, [104, 185, 132]],   # #68b984
            [0.78, [214, 158, 46]],    # #d69e2e
            [1.00, [197, 48, 48]],     # #c53030
        ],
        "css_gradient": "linear-gradient(90deg, #2b6cb0 0%, #38a169 30%, #68b984 55%, #d69e2e 78%, #c53030 100%)",
    },
    "humidity": {
        "label": "Relative Humidity",
        "unit": "%",
        "min_span": 12.0,
        "pad": 3.0,
        "stops": [
            [0.00, [183, 121, 31]],    # #b7791f
            [0.35, [214, 158, 46]],    # #d69e2e
            [0.55, [49, 151, 149]],    # #319795
            [0.80, [49, 130, 206]],    # #3182ce
            [1.00, [43, 108, 176]],    # #2b6cb0
        ],
        "css_gradient": "linear-gradient(90deg, #b7791f 0%, #d69e2e 35%, #319795 55%, #3182ce 80%, #2b6cb0 100%)",
    },
    "particle_count": {
        "label": "Particulate Matter (PM)",
        "unit": "ug/m3",
        "min_span": 14.0,
        "pad": 3.0,
        "stops": [
            [0.00, [47, 133, 90]],     # #2f855a
            [0.38, [74, 154, 168]],    # #4a9aa8
            [0.62, [214, 158, 46]],    # #d69e2e
            [0.82, [221, 107, 32]],    # #dd6b20
            [1.00, [197, 48, 48]],     # #c53030
        ],
        "css_gradient": "linear-gradient(90deg, #2f855a 0%, #4a9aa8 38%, #d69e2e 62%, #dd6b20 82%, #c53030 100%)",
    },
    "pressure": {
        "label": "Atmospheric Pressure",
        "unit": "hPa",
        "min_span": 2.0,
        "pad": 0.5,
        "stops": [
            [0.00, [76, 81, 191]],     # #4c51bf
            [0.35, [49, 130, 206]],    # #3182ce
            [0.55, [113, 128, 150]],   # #718096
            [0.78, [214, 158, 46]],    # #d69e2e
            [1.00, [197, 48, 48]],     # #c53030
        ],
        "css_gradient": "linear-gradient(90deg, #4c51bf 0%, #3182ce 35%, #718096 55%, #d69e2e 78%, #c53030 100%)",
    },
}

FLOORPLANS: dict[str, dict] = {
    "Apartment (5 rooms)": {
        "width": 10.0,
        "height": 8.0,
        "rooms": [
            {"name": "Living Room", "id": "ENV-LR-01", "x0": 0.0, "y0": 0.0, "x1": 5.5, "y1": 4.5, "sx": 2.75, "sy": 2.25, "offset": 0.8},
            {"name": "Kitchen", "id": "ENV-KT-02", "x0": 5.5, "y0": 0.0, "x1": 10.0, "y1": 4.5, "sx": 7.75, "sy": 2.25, "offset": 1.6},
            {"name": "Bedroom", "id": "ENV-BR-03", "x0": 0.0, "y0": 4.5, "x1": 3.5, "y1": 8.0, "sx": 1.75, "sy": 6.25, "offset": -1.6},
            {"name": "Hallway", "id": "ENV-HW-04", "x0": 3.5, "y0": 4.5, "x1": 6.5, "y1": 8.0, "sx": 5.0, "sy": 6.25, "offset": -0.7},
            {"name": "Bathroom", "id": "ENV-BT-05", "x0": 6.5, "y0": 4.5, "x1": 10.0, "y1": 8.0, "sx": 8.25, "sy": 6.25, "offset": 2.1},
        ],
        "doors": [
            {"x0": 4.3, "y0": 4.5, "x1": 5.1, "y1": 4.5},
            {"x0": 5.5, "y0": 1.8, "x1": 5.5, "y1": 2.7},
            {"x0": 3.5, "y0": 5.8, "x1": 3.5, "y1": 6.6},
            {"x0": 6.5, "y0": 5.8, "x1": 6.5, "y1": 6.6},
        ],
        "windows": [
            {"x0": 1.1, "y0": 0.0, "x1": 4.3, "y1": 0.0},
            {"x0": 6.7, "y0": 0.0, "x1": 8.9, "y1": 0.0},
            {"x0": 0.8, "y0": 8.0, "x1": 2.7, "y1": 8.0},
        ],
    },
    "Family House (6 rooms)": {
        "width": 12.0,
        "height": 8.0,
        "rooms": [
            {"name": "South Lounge", "id": "ENV-SL-01", "x0": 0.0, "y0": 0.0, "x1": 6.0, "y1": 4.5, "sx": 3.0, "sy": 2.25, "offset": 1.2},
            {"name": "Kitchen", "id": "ENV-KT-02", "x0": 6.0, "y0": 0.0, "x1": 9.5, "y1": 4.5, "sx": 7.75, "sy": 2.25, "offset": 1.8},
            {"name": "Sunroom", "id": "ENV-SR-03", "x0": 9.5, "y0": 0.0, "x1": 12.0, "y1": 4.5, "sx": 10.75, "sy": 2.25, "offset": 2.7},
            {"name": "North Bedroom", "id": "ENV-NB-04", "x0": 0.0, "y0": 4.5, "x1": 4.5, "y1": 8.0, "sx": 2.25, "sy": 6.25, "offset": -1.9},
            {"name": "Foyer / Hall", "id": "ENV-FH-05", "x0": 4.5, "y0": 4.5, "x1": 8.0, "y1": 8.0, "sx": 6.25, "sy": 6.25, "offset": -1.0},
            {"name": "Bathroom", "id": "ENV-BT-06", "x0": 8.0, "y0": 4.5, "x1": 12.0, "y1": 8.0, "sx": 10.0, "sy": 6.25, "offset": 1.5},
        ],
        "doors": [
            {"x0": 5.0, "y0": 4.5, "x1": 5.9, "y1": 4.5},
            {"x0": 6.0, "y0": 1.8, "x1": 6.0, "y1": 2.7},
            {"x0": 9.5, "y0": 1.8, "x1": 9.5, "y1": 2.7},
            {"x0": 4.5, "y0": 5.8, "x1": 4.5, "y1": 6.6},
            {"x0": 8.0, "y0": 5.8, "x1": 8.0, "y1": 6.6},
        ],
        "windows": [
            {"x0": 1.2, "y0": 0.0, "x1": 4.8, "y1": 0.0},
            {"x0": 9.9, "y0": 0.0, "x1": 11.6, "y1": 0.0},
            {"x0": 1.0, "y0": 8.0, "x1": 3.5, "y1": 8.0},
        ],
    },
}


def read_session_room_sensors(snapshot_path: Path | None) -> dict[str, dict]:
    """Read latest values plus rolling min/mean/max per room and metric from raw.jsonl."""
    if snapshot_path is None:
        return {}
    raw_file = Path(snapshot_path).resolve().parent / "raw.jsonl"
    if not raw_file.is_file():
        return {}

    latest_by_room: dict[str, dict] = {}
    history: dict[str, dict[str, list[float]]] = {}
    try:
        with raw_file.open("r", encoding="utf-8") as handle:
            recent_lines = deque(handle, maxlen=1200)
        for line in recent_lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            metric = str(rec.get("metric", "")).strip()
            room_key = str(rec.get("room", "")).strip().lower()
            val = float(rec["value"])
            room_entry = latest_by_room.setdefault(room_key, {"sensor_id": str(rec.get("sensor_id", ""))})

            if metric == "temperature":
                prev_val = room_entry.get("temp", val)
                room_entry["temp"] = round(val, 2)
                room_entry["delta"] = round(val - prev_val, 2)
                room_entry["sensor_id"] = str(rec.get("sensor_id", room_entry["sensor_id"]))
                history.setdefault(room_key, {}).setdefault("temperature", []).append(val)
            elif metric in {"humidity", "particle_count", "pressure"}:
                room_entry[metric] = round(val, 1)
                history.setdefault(room_key, {}).setdefault(metric, []).append(val)

        for rk, metrics_map in history.items():
            stats_out = {}
            for m_name, vals in metrics_map.items():
                if vals:
                    stats_out[m_name] = {
                        "min": round(min(vals), 1),
                        "mean": round(sum(vals) / len(vals), 1),
                        "max": round(max(vals), 1),
                    }
            latest_by_room[rk]["stats"] = stats_out
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return latest_by_room


def read_session_4d_frames(
    snapshot_path: Path | None,
    plan_name: str,
    current_sensors: list[dict],
    max_frames: int = 24,
) -> list[dict]:
    """Build chronological 4D frames across all rooms from raw.jsonl."""
    plan = FLOORPLANS.get(plan_name, FLOORPLANS["Apartment (5 rooms)"])
    room_names = [r["name"] for r in plan["rooms"]]
    live_frame = {
        "label": "Live",
        "rooms": {
            s["room"]: {
                "temp": s["temp"],
                "humidity": s["humidity"],
                "particle_count": s["particle_count"],
                "pressure": s["pressure"],
            }
            for s in current_sensors
        },
    }

    if snapshot_path is None:
        return [live_frame]
    raw_file = Path(snapshot_path).resolve().parent / "raw.jsonl"
    if not raw_file.is_file():
        return [live_frame]

    buckets: dict[str, dict[str, dict[str, float]]] = {}
    try:
        with raw_file.open("r", encoding="utf-8") as handle:
            lines = deque(handle, maxlen=2000)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ts = str(rec.get("time", ""))[:19]
            room_raw = str(rec.get("room", "")).strip()
            metric = str(rec.get("metric", "")).strip()
            if not ts or not room_raw:
                continue
            val = float(rec["value"])
            m_key = "temp" if metric == "temperature" else metric
            if m_key not in {"temp", "humidity", "particle_count", "pressure"}:
                continue
            buckets.setdefault(ts, {}).setdefault(room_raw.lower(), {})[m_key] = round(val, 2)
    except (OSError, ValueError, KeyError, TypeError):
        return [live_frame]

    if len(buckets) < 2:
        return [live_frame]

    sorted_ts = sorted(buckets.keys())[-max_frames:]
    running_state = {r: dict(live_frame["rooms"][r]) for r in room_names}
    frames = []
    for ts in sorted_ts:
        snap_bucket = buckets[ts]
        for r in room_names:
            rk = r.lower()
            if rk in snap_bucket:
                running_state[r].update(snap_bucket[rk])
        time_label = ts.split("T")[-1] if "T" in ts else ts
        frames.append({
            "label": time_label,
            "rooms": {r: dict(running_state[r]) for r in room_names},
        })

    frames[-1]["label"] = "Live"
    return frames


def resolve_room_temperatures(
    snapshot: dict | None,
    plan_name: str = "Apartment (5 rooms)",
    extra_readings: dict[str, float] | None = None,
    previous_temps: dict[str, float] | None = None,
    live_session_sensors: dict[str, dict] | None = None,
) -> list[dict]:
    """Resolve ambient telemetry and rolling room statistics for each room."""
    plan = FLOORPLANS.get(plan_name, FLOORPLANS["Apartment (5 rooms)"])
    base_temp = 20.5
    snapshot_delta = 0.0

    if snapshot and snapshot.get("points"):
        series = snapshot.get("series", {})
        points = snapshot["points"]
        if series.get("metric") == "temperature":
            base_temp = float(points[-1]["value"])
            if len(points) >= 2:
                snapshot_delta = round(float(points[-1]["value"]) - float(points[-2]["value"]), 2)

    live_map = live_session_sensors or {}
    prev = previous_temps or {}
    sensors = []

    default_humidity = {"living room": 46.0, "kitchen": 54.0, "bedroom": 48.5, "hallway": 44.0, "bathroom": 68.0}
    default_particles = {"living room": 14.5, "kitchen": 34.0, "bedroom": 9.2, "hallway": 18.0, "bathroom": 12.0}
    default_pressure = {"living room": 1014.2, "kitchen": 1014.0, "bedroom": 1014.3, "hallway": 1014.1, "bathroom": 1013.9}

    for room in plan["rooms"]:
        name = room["name"]
        key = name.lower()
        live_entry = live_map.get(key, {})

        if "temp" in live_entry:
            temp = live_entry["temp"]
            delta = round(temp - prev[name], 2) if name in prev else live_entry.get("delta", 0.0)
            sensor_id = live_entry.get("sensor_id") or room["id"]
            source = "Live stream (raw.jsonl)"
            is_live = True
        else:
            temp = round(base_temp + room["offset"], 2)
            delta = round(temp - prev[name], 2) if name in prev else snapshot_delta
            sensor_id = room["id"]
            source = "Estimated gradient"
            is_live = False

        humidity = live_entry.get("humidity", default_humidity.get(key, 48.0))
        particle_count = live_entry.get("particle_count", default_particles.get(key, 15.0))
        pressure = live_entry.get("pressure", default_pressure.get(key, 1014.0))

        sensors.append({
            "room": name,
            "sensor_id": sensor_id,
            "x": room["sx"],
            "y": room["sy"],
            "temp": temp,
            "temperature": temp,
            "delta": delta,
            "humidity": humidity,
            "particle_count": particle_count,
            "pressure": pressure,
            "stats": live_entry.get("stats", {}),
            "source": source,
            "is_live": is_live,
        })
    return sensors


def metric_extrema(sensors: list[dict], metric: str = "temperature") -> tuple[dict, dict, float]:
    """Return (highest_room, lowest_room, spread) for the selected environmental metric."""
    key = "temp" if metric == "temperature" else metric
    highest = max(sensors, key=lambda s: float(s.get(key) or 0.0))
    lowest = min(sensors, key=lambda s: float(s.get(key) or 0.0))
    spread = round(float(highest.get(key) or 0.0) - float(lowest.get(key) or 0.0), 2)
    return highest, lowest, spread


def render_interactive_heatmap_html(
    sensors: list[dict],
    plan_name: str = "Apartment (5 rooms)",
    show_labels: bool = True,
    active_metric: str = "temperature",
    selected_room: str | None = None,
    snapshot_path: Path | None = None,
) -> str:
    """Render an interactive 3D/4D WebGL architectural house heatmap with orbit, zoom & timeline."""
    plan = FLOORPLANS.get(plan_name, FLOORPLANS["Apartment (5 rooms)"])
    w_m, h_m = plan["width"], plan["height"]
    meta = METRIC_META.get(active_metric, METRIC_META["temperature"])
    val_key = "temp" if active_metric == "temperature" else active_metric

    frames = read_session_4d_frames(snapshot_path, plan_name, sensors, max_frames=24)

    all_vals = []
    for fr in frames:
        for r_vals in fr["rooms"].values():
            if val_key in r_vals and r_vals[val_key] is not None:
                all_vals.append(float(r_vals[val_key]))
    if not all_vals:
        all_vals = [float(s.get(val_key) or 0.0) for s in sensors]

    v_min = round(min(all_vals) - meta["pad"], 1)
    v_max = round(max(all_vals) + meta["pad"], 1)
    if v_max - v_min < meta["min_span"]:
        mid = (v_max + v_min) / 2.0
        v_min = round(mid - meta["min_span"] / 2.0, 1)
        v_max = round(mid + meta["min_span"] / 2.0, 1)

    payload = json.dumps({
        "width": w_m,
        "height": h_m,
        "vMin": v_min,
        "vMax": v_max,
        "metric": active_metric,
        "valKey": val_key,
        "unit": meta["unit"],
        "label": meta["label"],
        "stops": meta["stops"],
        "selectedRoom": (selected_room or "").strip().lower(),
        "showLabels": show_labels,
        "rooms": plan["rooms"],
        "doors": plan["doors"],
        "windows": plan.get("windows", []),
        "sensors": sensors,
        "frames": frames,
    })

    max_frame_idx = len(frames) - 1
    timeline_display = "flex" if len(frames) > 1 else "none"

    return f"""
    <div id="scene-wrap" style="position:relative; width:100%; height:630px; background:#111215; border-radius:6px; border:1px solid #27272a; overflow:hidden; font-family:-apple-system,BlinkMacSystemFont,'Inter','Segoe UI',Roboto,sans-serif; user-select:none;">
      <div id="webgl-mount" style="width:100%; height:100%; cursor:grab;"></div>
      <div id="labels-layer" style="position:absolute; inset:0; pointer-events:none; overflow:hidden;"></div>

      <!-- Top-right camera reset button -->
      <div style="position:absolute; right:14px; top:14px;">
        <button id="btn-reset-cam" style="cursor:pointer; background:#18181b; border:1px solid #3f3f46; color:#e4e4e7; border-radius:4px; padding:5px 11px; font-size:12px; font-weight:500;">
          Reset View
        </button>
      </div>

      <!-- Bottom-left 4D timeline scrubber -->
      <div style="display:{timeline_display}; position:absolute; left:14px; bottom:14px; align-items:center; gap:10px; background:#18181b; border:1px solid #27272a; border-radius:4px; padding:7px 12px; color:#f4f4f5;">
        <span style="font-size:11px; font-weight:500; color:#a1a1aa;">History</span>
        <input id="time-slider" type="range" min="0" max="{max_frame_idx}" value="{max_frame_idx}" style="width:160px; accent-color:#e4e4e7; cursor:pointer;"/>
        <span id="time-label" style="font-size:12px; font-weight:600; font-variant-numeric:tabular-nums; color:#f4f4f5; min-width:54px; text-align:right;">Live</span>
      </div>

      <!-- Clean architectural Hover Tooltip -->
      <div id="hm-tooltip" style="display:none; position:fixed; pointer-events:none; z-index:9999; width:310px; box-sizing:border-box; background:#18181b; border:1px solid #3f3f46; border-radius:6px; padding:14px 16px; color:#f4f4f5; box-shadow:0 8px 24px rgba(0,0,0,0.45);">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:6px;">
          <span id="tt-room" style="font-weight:600; font-size:14px; color:#fafafa; white-space:nowrap;"></span>
          <span id="tt-id" style="font-size:11px; color:#a1a1aa; background:#27272a; padding:2px 6px; border-radius:3px; font-variant-numeric:tabular-nums; white-space:nowrap;"></span>
        </div>

        <div id="tt-primary" style="display:block; font-size:22px; font-weight:600; font-variant-numeric:tabular-nums; line-height:1.2; margin-bottom:4px; color:#ffffff; white-space:nowrap;"></div>
        <div id="tt-room-range" style="display:block; font-size:11.5px; color:#a1a1aa; font-variant-numeric:tabular-nums; line-height:1.35; margin-bottom:10px; padding-bottom:9px; border-bottom:1px solid #27272a;"></div>

        <!-- House Scale Position Bar -->
        <div style="margin-bottom:11px;">
          <div style="display:flex; justify-content:space-between; align-items:center; font-size:10.5px; color:#a1a1aa; margin-bottom:4px; font-variant-numeric:tabular-nums; white-space:nowrap;">
            <span>Min {v_min:.1f}</span>
            <span id="tt-scale-pct" style="color:#e4e4e7; font-weight:500;"></span>
            <span>Max {v_max:.1f}</span>
          </div>
          <div style="position:relative; width:100%; height:5px; border-radius:2px; background:{meta["css_gradient"]};">
            <div id="tt-scale-pin" style="position:absolute; top:-3px; width:2px; height:11px; background:#ffffff; transform:translateX(-50%);"></div>
          </div>
        </div>

        <div id="tt-extra" style="display:grid; grid-template-columns:1fr 1fr; gap:8px 14px; font-size:12px; font-variant-numeric:tabular-nums; background:#111215; padding:9px 11px; border-radius:4px; margin-bottom:8px; border:1px solid #27272a;"></div>
        <div id="tt-source" style="font-size:11px; color:#71717a;"></div>
      </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
      (function() {{
        const DATA = {payload};
        const mount = document.getElementById('webgl-mount');
        const labelsLayer = document.getElementById('labels-layer');
        const tooltip = document.getElementById('hm-tooltip');

        if (typeof THREE === 'undefined') {{
          mount.innerHTML = '<div style="color:#a1a1aa;padding:32px;">WebGL library unavailable offline.</div>';
          return;
        }}

        const W = mount.clientWidth || 1100;
        const H = mount.clientHeight || 630;

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(38, W / H, 0.1, 100);

        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
        renderer.setSize(W, H);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        mount.appendChild(renderer.domElement);

        let spherical = {{ radius: 15.2, theta: 0.68, phi: 0.88 }};
        let target = new THREE.Vector3(0, 0.4, 0);
        const defaultSpherical = {{ ...spherical }};
        const defaultTarget = target.clone();

        function updateCamera() {{
          spherical.phi = Math.max(0.22, Math.min(1.42, spherical.phi));
          spherical.radius = Math.max(6.5, Math.min(28.0, spherical.radius));
          const sinPhi = Math.sin(spherical.phi);
          camera.position.set(
            target.x + spherical.radius * sinPhi * Math.sin(spherical.theta),
            target.y + spherical.radius * Math.cos(spherical.phi),
            target.z + spherical.radius * sinPhi * Math.cos(spherical.theta)
          );
          camera.lookAt(target);
        }}
        updateCamera();

        scene.add(new THREE.AmbientLight(0xf4f4f5, 0.82));
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.65);
        dirLight.position.set(8, 16, 10);
        scene.add(dirLight);
        const fillLight = new THREE.DirectionalLight(0xd4d4d8, 0.25);
        fillLight.position.set(-10, 8, -8);
        scene.add(fillLight);

        const gridHelper = new THREE.GridHelper(22, 22, 0x27272a, 0x18181b);
        gridHelper.position.y = -0.36;
        scene.add(gridHelper);

        const houseW = DATA.width;
        const houseD = DATA.height;
        const halfW = houseW / 2.0;
        const halfD = houseD / 2.0;

        function toWorldX(mx) {{ return mx - halfW; }}
        function toWorldZ(my) {{ return my - halfD; }}

        const slabGeo = new THREE.BoxGeometry(houseW + 0.36, 0.34, houseD + 0.36);
        const slabMat = new THREE.MeshStandardMaterial({{ color: 0x18181b, roughness: 0.75, metalness: 0.1 }});
        const slab = new THREE.Mesh(slabGeo, slabMat);
        slab.position.y = -0.18;
        scene.add(slab);

        const slabEdge = new THREE.LineSegments(
          new THREE.EdgesGeometry(slabGeo),
          new THREE.LineBasicMaterial({{ color: 0x3f3f46 }})
        );
        slabEdge.position.copy(slab.position);
        scene.add(slabEdge);

        function rampRgb(v) {{
          const ratio = Math.max(0, Math.min(1, (v - DATA.vMin) / Math.max(1e-6, DATA.vMax - DATA.vMin)));
          const stops = DATA.stops;
          for (let i = 0; i < stops.length - 1; i++) {{
            const [p0, c0] = stops[i];
            const [p1, c1] = stops[i + 1];
            if (ratio >= p0 && ratio <= p1) {{
              const f = (ratio - p0) / (p1 - p0);
              return [
                Math.round(c0[0] + f * (c1[0] - c0[0])),
                Math.round(c0[1] + f * (c1[1] - c0[1])),
                Math.round(c0[2] + f * (c1[2] - c0[2]))
              ];
            }}
          }}
          return stops[stops.length - 1][1];
        }}

        function rampColorObj(v) {{
          const [r, g, b] = rampRgb(v);
          return new THREE.Color(r / 255, g / 255, b / 255);
        }}

        const texW = 256, texH = 204;
        const heatCanvas = document.createElement('canvas');
        heatCanvas.width = texW;
        heatCanvas.height = texH;
        const hCtx = heatCanvas.getContext('2d');
        const floorTex = new THREE.CanvasTexture(heatCanvas);
        floorTex.minFilter = THREE.LinearFilter;
        floorTex.magFilter = THREE.LinearFilter;

        const floorGeo = new THREE.PlaneGeometry(houseW, houseD);
        floorGeo.rotateX(-Math.PI / 2);
        const floorMat = new THREE.MeshBasicMaterial({{ map: floorTex }});
        const floorMesh = new THREE.Mesh(floorGeo, floorMat);
        floorMesh.position.y = 0.005;
        scene.add(floorMesh);

        const wallMat = new THREE.MeshStandardMaterial({{
          color: 0x3f3f46,
          transparent: true,
          opacity: 0.32,
          roughness: 0.4,
          metalness: 0.05,
          depthWrite: false
        }});
        const wallEdgeMat = new THREE.LineBasicMaterial({{ color: 0x71717a, transparent: true, opacity: 0.65 }});

        function addWall(x0, z0, x1, z1, height, thickness) {{
          const dx = x1 - x0;
          const dz = z1 - z0;
          const len = Math.hypot(dx, dz);
          if (len < 0.05) return;
          const geo = new THREE.BoxGeometry(len, height, thickness);
          const mesh = new THREE.Mesh(geo, wallMat);
          mesh.position.set(toWorldX((x0 + x1) / 2), height / 2, toWorldZ((z0 + z1) / 2));
          mesh.rotation.y = -Math.atan2(dz, dx);
          scene.add(mesh);

          const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), wallEdgeMat);
          edges.position.copy(mesh.position);
          edges.rotation.copy(mesh.rotation);
          scene.add(edges);
        }}

        const backH = 1.65;
        const frontH = 0.45;
        addWall(0, 0, houseW, 0, backH, 0.12);
        addWall(0, 0, 0, houseD, backH, 0.12);
        addWall(houseW, 0, houseW, houseD, frontH, 0.12);
        addWall(0, houseD, houseW, houseD, frontH, 0.12);

        const winMat = new THREE.MeshBasicMaterial({{ color: 0x94a3b8, transparent: true, opacity: 0.35 }});
        for (const win of DATA.windows) {{
          const len = Math.hypot(win.x1 - win.x0, win.y1 - win.y0);
          const isBack = win.y0 === 0;
          const wh = isBack ? 0.85 : 0.24;
          const wy = isBack ? 0.95 : 0.24;
          const wGeo = new THREE.BoxGeometry(len, wh, 0.15);
          const wMesh = new THREE.Mesh(wGeo, winMat);
          wMesh.position.set(toWorldX((win.x0 + win.x1) / 2), wy, toWorldZ((win.y0 + win.y1) / 2));
          scene.add(wMesh);
        }}

        const partH = 0.62;
        for (const r of DATA.rooms) {{
          if (r.y1 < houseD) addWall(r.x0, r.y1, r.x1, r.y1, partH, 0.08);
          if (r.x1 < houseW) addWall(r.x1, r.y0, r.x1, r.y1, partH, 0.08);
        }}

        const doorMat = new THREE.MeshBasicMaterial({{ color: 0xe4e4e7 }});
        for (const d of DATA.doors) {{
          const len = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
          const dGeo = new THREE.BoxGeometry(len, 0.03, 0.14);
          const dMesh = new THREE.Mesh(dGeo, doorMat);
          dMesh.position.set(toWorldX((d.x0 + d.x1) / 2), 0.02, toWorldZ((d.y0 + d.y1) / 2));
          dMesh.rotation.y = -Math.atan2(d.y1 - d.y0, d.x1 - d.x0);
          scene.add(dMesh);
        }}

        const roomVisuals = [];
        const interactiveMeshes = [];

        for (const r of DATA.rooms) {{
          const sInfo = DATA.sensors.find(s => s.room.toLowerCase() === r.name.toLowerCase()) || DATA.sensors[0];
          const rw = (r.x1 - r.x0) * 0.86;
          const rd = (r.y1 - r.y0) * 0.86;
          const cx = toWorldX((r.x0 + r.x1) / 2);
          const cz = toWorldZ((r.y0 + r.y1) / 2);
          const isSelected = DATA.selectedRoom && r.name.toLowerCase() === DATA.selectedRoom;

          const prismGeo = new THREE.BoxGeometry(rw, 1.0, rd);
          const prismMat = new THREE.MeshStandardMaterial({{
            color: 0x71717a,
            transparent: true,
            opacity: isSelected ? 0.34 : 0.20,
            roughness: 0.35,
            depthWrite: false
          }});
          const prism = new THREE.Mesh(prismGeo, prismMat);
          prism.position.set(cx, 0.5, cz);
          prism.userData = {{ roomName: r.name }};
          scene.add(prism);
          interactiveMeshes.push(prism);

          const capEdge = new THREE.LineSegments(
            new THREE.EdgesGeometry(prismGeo),
            new THREE.LineBasicMaterial({{
              color: isSelected ? 0xffffff : 0xa1a1aa,
              transparent: true,
              opacity: isSelected ? 0.85 : 0.32
            }})
          );
          capEdge.position.copy(prism.position);
          scene.add(capEdge);

          const nodeMesh = new THREE.Mesh(
            new THREE.SphereGeometry(0.11, 16, 16),
            new THREE.MeshBasicMaterial({{ color: 0xf4f4f5 }})
          );
          nodeMesh.position.set(toWorldX(r.sx), 0.16, toWorldZ(r.sy));
          scene.add(nodeMesh);

          let labelEl = null;
          if (DATA.showLabels) {{
            labelEl = document.createElement('div');
            labelEl.style.cssText = `
              position:absolute; transform:translate(-50%,-100%);
              background:#18181b;
              border:1px solid ${{isSelected ? '#e4e4e7' : '#3f3f46'}};
              border-radius:4px; padding:4px 9px; color:#f4f4f5; text-align:left;
              box-shadow:0 2px 6px rgba(0,0,0,0.45); white-space:nowrap;
            `;
            labelsLayer.appendChild(labelEl);
          }}

          roomVisuals.push({{
            roomDef: r,
            sensorBase: sInfo,
            prism,
            capEdge,
            nodeMesh,
            labelEl,
            cx,
            cz,
            isSelected
          }});
        }}

        let activeFrameIdx = DATA.frames.length - 1;

        function applyFrame(frameIdx) {{
          activeFrameIdx = frameIdx;
          const frame = DATA.frames[frameIdx] || DATA.frames[DATA.frames.length - 1];
          const timeLbl = document.getElementById('time-label');
          if (timeLbl) timeLbl.textContent = frame.label;

          const samplePts = [];
          for (const rv of roomVisuals) {{
            const rName = rv.roomDef.name;
            const rMetrics = frame.rooms[rName] || {{}};
            const val = Number(rMetrics[DATA.valKey] ?? rv.sensorBase[DATA.valKey] ?? 0);
            const norm = Math.max(0.08, Math.min(1.0, (val - DATA.vMin) / Math.max(1e-6, DATA.vMax - DATA.vMin)));
            const col = rampColorObj(val);

            const hScale = 0.22 + norm * 1.15;
            rv.prism.scale.y = hScale;
            rv.prism.position.y = hScale / 2;
            rv.prism.material.color.copy(col);

            rv.capEdge.scale.y = hScale;
            rv.capEdge.position.y = hScale / 2;
            rv.nodeMesh.position.y = hScale + 0.08;

            rv.currentMetrics = rMetrics;
            rv.currentVal = val;

            if (rv.labelEl) {{
              const dotCol = rv.sensorBase.is_live ? '#22c55e' : '#71717a';
              rv.labelEl.innerHTML =
                `<div style="font-size:10.5px;font-weight:500;color:#a1a1aa;display:flex;align-items:center;gap:5px;">` +
                `<span style="width:6px;height:6px;border-radius:50%;background:${{dotCol}};flex-shrink:0;"></span>${{rName}}</div>` +
                `<div style="font-size:13px;font-weight:600;color:#fafafa;font-variant-numeric:tabular-nums;margin-top:1px;">${{val.toFixed(1)}} ${{DATA.unit}}</div>`;
            }}

            samplePts.push({{ x: rv.roomDef.sx, y: rv.roomDef.sy, v: val }});
          }}

          const img = hCtx.createImageData(texW, texH);
          for (let py = 0; py < texH; py++) {{
            const wy = (py + 0.5) / texH * houseD;
            for (let px = 0; px < texW; px++) {{
              const wx = (px + 0.5) / texW * houseW;
              let num = 0, den = 0;
              for (const sp of samplePts) {{
                const d2 = (wx - sp.x) ** 2 + (wy - sp.y) ** 2;
                if (d2 < 0.0001) {{ num = sp.v; den = 1; break; }}
                const w = 1.0 / Math.pow(d2, 1.3);
                num += w * sp.v;
                den += w;
              }}
              const [r, g, b] = rampRgb(num / den);
              const idx = (py * texW + px) * 4;
              img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
            }}
          }}
          hCtx.putImageData(img, 0, 0);
          floorTex.needsUpdate = true;
        }}

        applyFrame(activeFrameIdx);

        const slider = document.getElementById('time-slider');
        if (slider) {{
          slider.addEventListener('input', (e) => {{
            applyFrame(parseInt(e.target.value, 10));
          }});
        }}

        document.getElementById('btn-reset-cam').addEventListener('click', () => {{
          spherical = {{ ...defaultSpherical }};
          target.copy(defaultTarget);
          updateCamera();
        }});

        let isDragging = false;
        let dragButton = 0;
        let prevMouse = {{ x: 0, y: 0 }};
        const raycaster = new THREE.Raycaster();
        const mouseNdc = new THREE.Vector2();

        mount.addEventListener('contextmenu', (e) => e.preventDefault());

        mount.addEventListener('mousedown', (e) => {{
          isDragging = true;
          dragButton = e.button;
          prevMouse = {{ x: e.clientX, y: e.clientY }};
          mount.style.cursor = 'grabbing';
        }});

        window.addEventListener('mouseup', () => {{
          isDragging = false;
          mount.style.cursor = 'grab';
        }});

        mount.addEventListener('dblclick', () => {{
          spherical = {{ ...defaultSpherical }};
          target.copy(defaultTarget);
          updateCamera();
        }});

        mount.addEventListener('wheel', (e) => {{
          e.preventDefault();
          spherical.radius += e.deltaY * 0.012;
          updateCamera();
        }}, {{ passive: false }});

        mount.addEventListener('mousemove', (e) => {{
          const rect = mount.getBoundingClientRect();
          if (isDragging) {{
            const dx = e.clientX - prevMouse.x;
            const dy = e.clientY - prevMouse.y;
            prevMouse = {{ x: e.clientX, y: e.clientY }};
            if (dragButton === 2 || e.shiftKey) {{
              const panSpeed = 0.012 * (spherical.radius / 14.0);
              const right = new THREE.Vector3(Math.cos(spherical.theta), 0, -Math.sin(spherical.theta));
              const forward = new THREE.Vector3(-Math.sin(spherical.theta), 0, -Math.cos(spherical.theta));
              target.addScaledVector(right, -dx * panSpeed);
              target.addScaledVector(forward, dy * panSpeed);
            }} else {{
              spherical.theta -= dx * 0.0075;
              spherical.phi -= dy * 0.0075;
            }}
            updateCamera();
            tooltip.style.display = 'none';
            return;
          }}

          mouseNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
          mouseNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
          raycaster.setFromCamera(mouseNdc, camera);
          const hits = raycaster.intersectObjects(interactiveMeshes, false);

          if (hits.length > 0) {{
            const hitName = hits[0].object.userData.roomName;
            const rv = roomVisuals.find(item => item.roomDef.name === hitName);
            if (rv) {{
              mount.style.cursor = 'pointer';
              const m = rv.currentMetrics || {{}};
              const metricStats = (rv.sensorBase.stats || {{}})[DATA.metric] || {{}};
              const pct = Math.max(0, Math.min(100, ((rv.currentVal - DATA.vMin) / Math.max(1e-6, DATA.vMax - DATA.vMin)) * 100));
              const dec = DATA.metric === 'pressure' ? 1 : 2;

              document.getElementById('tt-room').textContent = rv.roomDef.name;
              document.getElementById('tt-id').textContent = rv.sensorBase.sensor_id;
              document.getElementById('tt-primary').textContent = `${{rv.currentVal.toFixed(dec)}} ${{DATA.unit}}`;

              const rangeEl = document.getElementById('tt-room-range');
              if (metricStats.min !== undefined && metricStats.max !== undefined) {{
                rangeEl.style.display = 'block';
                rangeEl.textContent = `Min ${{metricStats.min}} · Avg ${{metricStats.mean}} · Max ${{metricStats.max}} ${{DATA.unit}}`;
              }} else {{
                rangeEl.style.display = 'none';
              }}

              document.getElementById('tt-scale-pct').textContent = `${{Math.round(pct)}}% of range`;
              document.getElementById('tt-scale-pin').style.left = `${{pct.toFixed(1)}}%`;

              const tVal = m.temp !== undefined ? `${{Number(m.temp).toFixed(1)}} °C` : '—';
              const hVal = m.humidity !== undefined ? `${{Number(m.humidity).toFixed(1)}} %` : '—';
              const pVal = m.particle_count !== undefined ? `${{Number(m.particle_count).toFixed(1)}} µg/m³` : '—';
              const prVal = m.pressure !== undefined ? `${{Number(m.pressure).toFixed(1)}} hPa` : '—';

              document.getElementById('tt-extra').innerHTML =
                `<div><div style="color:#71717a;font-size:11px;margin-bottom:2px;">Temperature</div><div style="font-weight:600;color:#e4e4e7;">${{tVal}}</div></div>` +
                `<div><div style="color:#71717a;font-size:11px;margin-bottom:2px;">Humidity</div><div style="font-weight:600;color:#e4e4e7;">${{hVal}}</div></div>` +
                `<div><div style="color:#71717a;font-size:11px;margin-bottom:2px;">Particles</div><div style="font-weight:600;color:#e4e4e7;">${{pVal}}</div></div>` +
                `<div><div style="color:#71717a;font-size:11px;margin-bottom:2px;">Air pressure</div><div style="font-weight:600;color:#e4e4e7;">${{prVal}}</div></div>`;

              document.getElementById('tt-source').textContent = rv.sensorBase.source;
              tooltip.style.display = 'block';
              tooltip.style.left = Math.min(window.innerWidth - 330, e.clientX + 16) + 'px';
              tooltip.style.top = Math.min(window.innerHeight - 255, e.clientY + 16) + 'px';
            }}
          }} else {{
            mount.style.cursor = 'grab';
            tooltip.style.display = 'none';
          }}
        }});

        mount.addEventListener('mouseleave', () => {{
          tooltip.style.display = 'none';
        }});

        const projVec = new THREE.Vector3();
        function animate() {{
          requestAnimationFrame(animate);
          renderer.render(scene, camera);

          if (DATA.showLabels) {{
            const cw = mount.clientWidth || W;
            const ch = mount.clientHeight || H;
            for (const rv of roomVisuals) {{
              if (!rv.labelEl) continue;
              projVec.copy(rv.nodeMesh.position);
              projVec.y += 0.16;
              projVec.project(camera);
              const sx = (projVec.x * 0.5 + 0.5) * cw;
              const sy = (-projVec.y * 0.5 + 0.5) * ch;
              rv.labelEl.style.left = `${{sx.toFixed(1)}}px`;
              rv.labelEl.style.top = `${{sy.toFixed(1)}}px`;
            }}
          }}
        }}
        animate();
      }})();
    </script>
    """