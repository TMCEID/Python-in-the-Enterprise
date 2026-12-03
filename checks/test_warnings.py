"""Checks for warnings_support.py and the Warnings view. No browser is needed.

Run from the project folder:
    python -m unittest discover -s checks -p "test_warnings.py" -v
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings_support as ws  # noqa: E402
from heatmap_support import resolve_room_temperatures  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
