"""Checks for warnings_support.py and the Warnings view. No browser is needed.

Run from the project folder:
    python -m unittest discover -s checks -p "test_warnings.py" -v
"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings_support as ws  # noqa: E402
from heatmap_support import FLOORPLANS, resolve_room_temperatures  # noqa: E402


def room(name, temp=21.0, humidity=45.0, particles=10.0):
    return {"room": name, "temp": temp, "humidity": humidity, "particle_count": particles}


class ApparentTemperatureTests(unittest.TestCase):
    def test_known_value(self):
        # e = 0.45 * 6.105 * exp(17.27 * 21 / 258.7) = 11.16 hPa; 21 + 0.33 * e - 4 = 20.68
        self.assertAlmostEqual(ws.apparent_temperature(21.0, 45.0), 20.68, places=2)

    def test_dry_air_is_four_degrees_cooler(self):
        self.assertAlmostEqual(ws.apparent_temperature(22.0, 0.0), 18.0)

    def test_humid_air_feels_warmer_than_dry_air(self):
        self.assertGreater(ws.apparent_temperature(24.0, 80.0), ws.apparent_temperature(24.0, 30.0))

    def test_humidity_outside_range_is_clamped(self):
        self.assertEqual(ws.apparent_temperature(20.0, 150.0), ws.apparent_temperature(20.0, 100.0))

    def test_rejects_invalid_numbers(self):
        for bad in (True, "20", None, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ws.apparent_temperature(bad, 50.0)
            with self.assertRaises(ValueError):
                ws.apparent_temperature(20.0, bad)


class MoldRiskTests(unittest.TestCase):
    def test_no_risk_at_or_below_threshold_humidity(self):
        self.assertEqual(ws.mold_risk_percent(22.0, 60.0), 0.0)
        self.assertEqual(ws.mold_risk_percent(22.0, 30.0), 0.0)

    def test_full_risk_when_warm_and_very_humid(self):
        self.assertEqual(ws.mold_risk_percent(22.0, 85.0), 100.0)
        self.assertEqual(ws.mold_risk_percent(22.0, 100.0), 100.0)

    def test_halfway_humidity_gives_half_risk(self):
        self.assertEqual(ws.mold_risk_percent(22.0, 72.5), 50.0)

    def test_cold_rooms_have_no_risk(self):
        self.assertEqual(ws.mold_risk_percent(5.0, 90.0), 0.0)
        self.assertEqual(ws.mold_risk_percent(-3.0, 90.0), 0.0)

    def test_cool_rooms_have_reduced_risk(self):
        self.assertEqual(ws.mold_risk_percent(12.5, 85.0), 50.0)

    def test_very_hot_rooms_have_no_risk(self):
        self.assertEqual(ws.mold_risk_percent(40.0, 90.0), 0.0)

    def test_risk_grows_with_humidity(self):
        values = [ws.mold_risk_percent(22.0, h) for h in (55, 65, 75, 85)]
        self.assertEqual(values, [0.0, 20.0, 60.0, 100.0])

    def test_levels(self):
        self.assertEqual(ws.mold_level(0)["level"], "low")
        self.assertEqual(ws.mold_level(25)["level"], "low")
        self.assertEqual(ws.mold_level(25.1)["level"], "moderate")
        self.assertEqual(ws.mold_level(60)["level"], "high")
        self.assertEqual(ws.mold_level(100)["level"], "severe")


class ParticleLevelTests(unittest.TestCase):
    def test_boundaries(self):
        cases = [(0, "good"), (15, "good"), (15.1, "moderate"), (35, "moderate"),
                 (35.1, "high"), (55, "high"), (55.1, "very_high"), (500, "very_high")]
        for value, expected in cases:
            self.assertEqual(ws.particle_level(value)["level"], expected, value)

    def test_severity_increases(self):
        severities = [ws.particle_level(v)["severity"] for v in (5, 20, 40, 80)]
        self.assertEqual(severities, [0, 1, 2, 3])

    def test_negative_or_invalid_values_are_rejected(self):
        for bad in (-0.1, float("nan"), True, "12"):
            with self.assertRaises(ValueError):
                ws.particle_level(bad)


class RoomStatusTests(unittest.TestCase):
    def test_complete_room(self):
        status = ws.room_status(room("Bathroom", temp=22.6, humidity=68.0, particles=12.0))
        self.assertEqual(status["mold_risk"], 32.0)
        self.assertEqual(status["mold"]["level"], "moderate")
        self.assertEqual(status["particles"]["level"], "good")
        self.assertEqual(status["severity"], 1)

    def test_missing_humidity_is_unknown_not_zero(self):
        status = ws.room_status(room("Hall", humidity=None, particles=40.0))
        self.assertIsNone(status["feels_like"])
        self.assertIsNone(status["mold_risk"])
        self.assertEqual(status["severity"], 2)  # still driven by the particles

    def test_nothing_measured_is_ok(self):
        status = ws.room_status({"room": "Attic", "temp": None, "humidity": None,
                                 "particle_count": None})
        self.assertEqual(status["severity"], 0)


class AlertsAndSummaryTests(unittest.TestCase):
    def test_alerts_are_sorted_worst_first_and_ok_rooms_are_silent(self):
        sensors = [
            room("Bedroom"),
            room("Kitchen", particles=62.0),                    # very high -> severity 3
            room("Bathroom", temp=22.0, humidity=88.0),         # severe mold -> severity 3
            room("Hallway", particles=20.0),                    # moderate  -> severity 1
        ]
        alerts = ws.collect_alerts(sensors)
        self.assertEqual([(a["room"], a["kind"], a["severity"]) for a in alerts], [
            ("Bathroom", "mold", 3), ("Kitchen", "particles", 3), ("Hallway", "particles", 1)])
        self.assertTrue(all(a["message"].startswith(a["room"]) for a in alerts))

    def test_no_alerts_for_healthy_house(self):
        self.assertEqual(ws.collect_alerts([room("A"), room("B")]), [])

    def test_house_summary_averages(self):
        summary = ws.house_summary([room("A", temp=20.0, humidity=0.0),
                                    room("B", temp=22.0, humidity=0.0)])
        self.assertEqual(summary["avg_temp"], 21.0)
        self.assertEqual(summary["avg_feels_like"], 17.0)  # dry air: temperature - 4
        self.assertEqual((summary["rooms_with_temperature"], summary["rooms_total"]), (2, 2))

    def test_feels_like_ignores_rooms_without_humidity(self):
        summary = ws.house_summary([room("A", temp=20.0, humidity=0.0),
                                    room("B", temp=30.0, humidity=None)])
        self.assertEqual(summary["avg_temp"], 25.0)
        self.assertEqual(summary["avg_feels_like"], 16.0)

    def test_empty_house_gives_none(self):
        summary = ws.house_summary([])
        self.assertIsNone(summary["avg_temp"])
        self.assertIsNone(summary["avg_feels_like"])

    def test_works_on_the_real_heatmap_data_structure(self):
        sensors = resolve_room_temperatures(None)  # fixed demo values, 5 rooms
        alerts = ws.collect_alerts(sensors)
        self.assertEqual({(a["room"], a["kind"]) for a in alerts},
                         {("Kitchen", "particles"), ("Hallway", "particles"),
                          ("Bathroom", "mold")})
        summary = ws.house_summary(sensors)
        self.assertEqual(summary["rooms_total"], 5)
        self.assertIsNotNone(summary["avg_feels_like"])


class RobustnessTests(unittest.TestCase):
    """One faulty reading must never break the other rooms or the whole view."""

    def test_unusable_readings_become_none_and_are_reported(self):
        for bad in (-5.0, float("nan"), float("inf"), "abc", True):
            with self.subTest(bad=bad):
                status = ws.room_status(room("Kitchen", particles=bad))
                self.assertIsNone(status["particle_count"])
                self.assertIsNone(status["particles"])
                self.assertEqual(status["problems"], ["particle concentration"])
                self.assertIsNotNone(status["mold_risk"])      # the rest still works

    def test_extreme_temperature_does_not_crash(self):
        status = ws.room_status(room("A", temp=-237.8, humidity=50.0))  # exp() overflows
        self.assertIsNone(status["feels_like"])
        self.assertIn("temperature/humidity out of range", status["problems"])

    def test_a_faulty_sensor_does_not_hide_the_alerts_of_other_rooms(self):
        sensors = [room("Broken", temp="x", humidity=float("nan"), particles=-1.0),
                   room("Kitchen", particles=62.0)]
        alerts = ws.collect_alerts(sensors)
        self.assertEqual([(a["room"], a["kind"]) for a in alerts], [("Kitchen", "particles")])

    def test_house_summary_skips_unusable_rooms(self):
        summary = ws.house_summary([room("A", temp=20.0), room("B", temp=float("nan")),
                                    room("C", temp=22.0, humidity="wet")])
        self.assertEqual(summary["avg_temp"], 21.0)
        self.assertEqual(summary["rooms_with_temperature"], 2)
        self.assertEqual(summary["rooms_total"], 3)


class MeasuredOnlyTests(unittest.TestCase):
    """Demo and estimated values must never raise a warning."""

    @staticmethod
    def live_room(name, measured, **values):
        sensor = {"room": name, "temp": 22.0, "humidity": 80.0, "particle_count": 60.0,
                  "is_live": True, "stats": {m: {"min": 0, "mean": 0, "max": 0} for m in measured}}
        sensor.update(values)
        return sensor

    def test_unmeasured_metrics_of_a_live_room_become_none(self):
        (clean,) = ws.measured_only([self.live_room("Kitchen", ["temperature"])])
        self.assertEqual(clean["temp"], 22.0)
        self.assertIsNone(clean["humidity"])
        self.assertIsNone(clean["particle_count"])

    def test_measured_metrics_are_kept(self):
        (clean,) = ws.measured_only(
            [self.live_room("Kitchen", ["temperature", "humidity", "particle_count"])])
        self.assertEqual((clean["temp"], clean["humidity"], clean["particle_count"]),
                         (22.0, 80.0, 60.0))

    def test_room_without_live_temperature_loses_its_estimated_temperature(self):
        sensor = self.live_room("Hall", [], is_live=False, temperature=22.0)
        (clean,) = ws.measured_only([sensor])
        self.assertIsNone(clean["temp"])
        self.assertIsNone(clean["temperature"])

    def test_plain_data_without_is_live_is_returned_unchanged(self):
        sensors = [room("A")]
        self.assertEqual(ws.measured_only(sensors), sensors)

    def test_input_is_not_modified(self):
        sensor = self.live_room("Kitchen", ["temperature"])
        ws.measured_only([sensor])
        self.assertEqual(sensor["humidity"], 80.0)

    def test_live_kitchen_with_only_a_thermometer_raises_no_made_up_alerts(self):
        # Reproduces the merge problem: demo humidity 54 / particles 34 for the kitchen.
        live = {"kitchen": {"temp": 22.0, "sensor_id": "K1",
                            "stats": {"temperature": {"min": 22, "mean": 22, "max": 22}}}}
        sensors = resolve_room_temperatures(None, live_session_sensors=live)
        self.assertTrue(ws.collect_alerts(sensors))                       # demo values alone alert
        measured = ws.measured_only(sensors)
        self.assertEqual(ws.collect_alerts(measured), [])
        summary = ws.house_summary(measured)
        self.assertEqual(summary["rooms_with_temperature"], 1)
        self.assertEqual(summary["avg_temp"], 22.0)
        self.assertIsNone(summary["avg_feels_like"])                      # no humidity measured


class ConfigGuardTests(unittest.TestCase):
    def test_live_house_config_simulates_particles_in_every_room(self):
        config = json.loads((Path(__file__).resolve().parent.parent
                             / "config" / "house_heatmap_live.json").read_text(encoding="utf-8"))
        with_particles = {s["room"] for s in config["simulation"]["sensors"]
                          if s["metric"] == "particle_count"}
        rooms = {r["name"] for r in FLOORPLANS["Apartment (5 rooms)"]["rooms"]}
        self.assertEqual(with_particles, rooms)


class ViewSmokeTests(unittest.TestCase):
    """Run the drawing functions against a stand-in for Streamlit."""

    def setUp(self):
        self.st = MagicMock()
        self.st.columns.side_effect = lambda n, *a, **k: [MagicMock() for _ in range(n)]
        sys.modules.pop("warnings_view", None)
        patcher = patch.dict(sys.modules, {"streamlit": self.st})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(sys.modules.pop, "warnings_view", None)
        import warnings_view
        self.view = warnings_view

    def test_header_and_warnings_draw_without_errors(self):
        sensors = [room("Kitchen", particles=62.0), room("Bathroom", temp=22.0, humidity=88.0),
                   room("Bedroom")]
        self.view.render_header(sensors)
        self.view.render_warnings(sensors)
        self.assertEqual(self.st.error.call_count, 2)   # the two critical alerts
        self.st.dataframe.assert_called_once()
        rows = self.st.dataframe.call_args.args[0]
        self.assertEqual([r["Room"] for r in rows], ["Kitchen", "Bathroom", "Bedroom"])

    def test_healthy_house_shows_success(self):
        self.view.render_warnings([room("A"), room("B")])
        self.st.success.assert_called_once()
        self.st.error.assert_not_called()

    def test_missing_data_shows_dashes(self):
        sensors = [{"room": "A", "temp": None, "humidity": None, "particle_count": None}]
        self.view.render_header(sensors)
        self.view.render_warnings(sensors)  # must not raise


    def test_no_measurements_says_so_instead_of_all_clear(self):
        sensors = [{"room": "A", "temp": None, "humidity": None, "particle_count": None}]
        self.view.render_warnings(sensors)
        self.st.info.assert_called_once()
        self.st.success.assert_not_called()

    def test_rooms_without_data_are_named(self):
        sensors = [room("A"), {"room": "B", "temp": None, "humidity": None, "particle_count": None}]
        self.view.render_warnings(sensors)
        captions = " ".join(str(c.args[0]) for c in self.st.caption.call_args_list)
        self.assertIn("No measurements from: B", captions)

    def test_unusable_readings_are_reported_not_raised(self):
        self.view.render_warnings([room("A", particles=-3.0)])
        captions = " ".join(str(c.args[0]) for c in self.st.caption.call_args_list)
        self.assertIn("Ignored unusable readings: A (particle concentration)", captions)

    def test_section_draws_header_and_two_tabs_with_fixed_labels(self):
        self.st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
        predictions = MagicMock()
        live = {"is_live": True, "stats": {"temperature": {}, "humidity": {}, "particle_count": {}}}
        self.view.render_warnings_section([dict(room("Kitchen", particles=62.0), **live)],
                                          predictions)
        self.st.tabs.assert_called_once_with(["AI prediction", "Warnings"])
        predictions.assert_called_once_with()
        self.assertEqual(self.st.columns.call_args_list[0].args[0], 4)   # header + warning counter

    def test_section_can_draw_the_header_into_a_reserved_container(self):
        self.st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
        slot = MagicMock()
        self.view.render_warnings_section([room("A")], None, header_container=slot)
        slot.__enter__.assert_called_once()      # header drawn inside the container

    def test_section_without_predictions_still_draws_warnings(self):
        self.st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
        self.view.render_warnings_section([room("A")], None)
        self.st.info.assert_called_once()
        self.st.dataframe.assert_called_once()


try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit is optional (requirements-dashboard.txt)
    AppTest = None

ROOT = Path(__file__).resolve().parent.parent


def _write_session(folder: Path, records: list[tuple]) -> Path:
    """A minimal session: the repo's demo snapshot plus a raw.jsonl with chosen readings."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "latest.json").write_text(
        (ROOT / "data" / "dashboard_demo.json").read_text(encoding="utf-8"), encoding="utf-8")
    with (folder / "raw.jsonl").open("w", encoding="utf-8") as handle:
        for index, (room_name, sensor_id, metric, value) in enumerate(records):
            handle.write(json.dumps({
                "time": f"2026-01-01T12:00:{index:02d}+00:00", "room": room_name,
                "sensor_id": sensor_id, "metric": metric, "value": value,
                "unit": {"temperature": "C", "humidity": "%", "particle_count": "ug/m3"}[metric],
            }) + "\n")
    return folder / "latest.json"


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class DashboardIntegrationTests(unittest.TestCase):
    """Run the real dashboard.py (Streamlit's headless AppTest) on a controlled session."""

    def open_dashboard(self, latest: Path):
        app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=90).run()
        app.selectbox(key="snapshot_choice").set_value("Custom path").run()
        app.text_input(key="snapshot_path").set_value(str(latest)).run()
        self.assertEqual([e.value for e in app.exception], [])
        return app

    @staticmethod
    def header(app):
        return {m.label: m.value for m in app.metric
                if m.label in ("Average temperature", "Feels like", "Rooms reporting",
                               "Active warnings")}

    def test_live_readings_raise_warnings_and_header_is_on_top(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            latest = _write_session(Path(tmp), [
                ("Kitchen", "K1", "temperature", 22.0), ("Kitchen", "K1", "particle_count", 62.0),
                ("Bathroom", "B1", "temperature", 22.0), ("Bathroom", "B1", "humidity", 88.0),
                ("Bedroom", "D1", "temperature", 21.0),   # thermometer only
            ])
            app = self.open_dashboard(latest)
        self.assertEqual([t.label for t in app.tabs], ["AI prediction", "Warnings"])
        self.assertEqual(self.header(app)["Active warnings"], "2")
        self.assertEqual(self.header(app)["Rooms reporting"], "3/5")
        messages = " ".join(e.value for e in app.error)
        self.assertIn("Kitchen: air particles very high", messages)
        self.assertIn("Bathroom: mold risk", messages)
        self.assertNotIn("Bedroom", messages)              # no humidity measured -> no mold alert
        labels = [m.label for m in app.metric]
        self.assertLess(labels.index("Average temperature"), labels.index("Latest [C]"))

    def test_session_without_environment_sensors_makes_up_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            latest = _write_session(Path(tmp), [("Kitchen", "K1", "temperature", 22.0)])
            app = self.open_dashboard(latest)
        self.assertEqual(self.header(app)["Active warnings"], "0")
        self.assertEqual(len([e for e in app.error]), 0)


if __name__ == "__main__":
    unittest.main()
