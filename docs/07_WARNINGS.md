# 7. Warnings, "feels like" and the house header

This part of the dashboard turns the room sensors into three things: a header
(average temperature, feels-like temperature, number of active warnings), a
**Warnings** tab (air particles and mold risk per room) and a per-room table.
It sits next to the **AI prediction** tab, which keeps its own low-temperature
warning.

## Where the code is

| File | Role |
|---|---|
| `warnings_support.py` | Pure calculations. No Streamlit, files or clocks. |
| `warnings_view.py` | Drawing only: `render_header`, `render_warnings`, `render_warnings_section`. |
| `warnings_preview.py` | Stand-alone page for trying the view (demo values or a recorded session). |
| `checks/test_warnings.py` | Unit tests, drawing tests and tests that run the real `dashboard.py`. |

`dashboard.py` creates `header_slot = st.container()` at the top of the page and
calls `render_warnings_section(sensors, render_predictions, header_container=header_slot)`
once the room sensors are known.

## Only measured values raise warnings

`heatmap_support.resolve_room_temperatures()` fills gaps with fixed demo values and
an estimated temperature so the floorplan always has colours. That is fine for a
picture and wrong for a warning, so `measured_only()` keeps:

- the temperature of rooms with a live temperature (`is_live`);
- humidity and particle count only if that metric appears in the room's live `stats`.

Everything else is `None` and is shown as `—`. A room without humidity can
therefore never produce a mold alert. If nothing is measured the page says so
instead of "all normal". Readings that are not usable numbers (text, NaN, negative
particle count) are ignored and listed under the table; they never break the page.

For the particle and mold alerts to be live, the collector config needs
`particle_count` sensors: `config/house_heatmap_live.json` has one per room
(a test checks this).

## Thresholds currently in use (to agree as a group)

| Quantity | Value | Where |
|---|---|---|
| Low temperature warning | below 19 °C (adjustable) | sidebar of `dashboard.py` |
| Air particles | good ≤ 15, moderate ≤ 35, high ≤ 55, very high above (ug/m3) | `PARTICLE_LEVELS` in `warnings_support.py` |
| Mold: humidity factor | 0 below 60 % RH, 1 at 85 % RH or more | `MOLD_RH_START`, `MOLD_RH_FULL` |
| Mold: temperature factor | 0 at 5 °C or less, 1 from 20 to 32 °C, 0 at 40 °C | inside `mold_risk_percent` |
| Mold: levels | low ≤ 25 %, moderate ≤ 50 %, high ≤ 75 %, severe above | `MOLD_LEVELS` |

The particle bands follow common PM2.5 guideline values (WHO 24 h: 15, US EPA
24 h: 35). The mold scale and the feels-like value (Steadman apparent temperature
without wind) are teaching heuristics, not safety standards.

## Running it

```
python run.py config/house_heatmap_live.json                      # terminal 1: collector
python -m streamlit run dashboard.py --server.address=127.0.0.1   # terminal 2: dashboard
python -m streamlit run warnings_preview.py --server.address=127.0.0.1 --server.port 8502
```

The last line is optional. Each `streamlit run` is a separate page on its own
port; inside the dashboard you move between views with the **AI prediction** and
**Warnings** tabs.
