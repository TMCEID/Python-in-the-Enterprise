"""Tests for the temperature_prediction ML package."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from temperature_prediction import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    NextTemperatureModel,
    evaluate_rooms_status,
    predict_dashboard_rooms,
    predict_next_temperature,
    run_generator_prediction_demo,
    train_from_file,
    train_from_generators,
    train_from_readings,
)


def _trending_readings(n_steps: int = 20) -> list[dict]:
    """Create deterministic trending temperature, humidity, and pressure records."""
    rows: list[dict] = []
    for i in range(n_steps):
        ts = f"2026-10-01T12:{i:02d}:00+00:00"
        humidity = 40.0 + 0.5 * i
        pressure = 1010.0 + 0.1 * i
        # Temperature increases smoothly as a linear function of step + humidity
        temp = 20.0 + 0.3 * i
        rows.append(
            {
                "time": ts,
                "room": "laboratory",
                "sensor_id": "station-01",
                "metric": "humidity",
                "value": humidity,
                "unit": "%",
            }
        )
        rows.append(
            {
                "time": ts,
                "room": "laboratory",
                "sensor_id": "station-01",
                "metric": "pressure",
                "value": pressure,
                "unit": "hPa",
            }
        )
        rows.append(
            {
                "time": ts,
                "room": "laboratory",
                "sensor_id": "station-01",
                "metric": "temperature",
                "value": temp,
                "unit": "C",
            }
        )
    return rows


class TemperaturePredictionTests(unittest.TestCase):
    def test_predicts_linear_trend_accurately(self) -> None:
        readings = _trending_readings(25)
        model, metrics = train_from_readings(
            readings,
            room="laboratory",
            sensor_id="station-01",
            alpha=1e-4,
            save_path=None,
        )
        self.assertLess(metrics["mae"], 0.05)
        predicted = predict_next_temperature(
            recent_temperatures=[26.6, 26.9, 27.2],
            humidity=52.0,
            pressure=1012.4,
            model=model,
        )
        # True next step is 27.5 C
        self.assertAlmostEqual(predicted, 27.5, delta=0.05)

    def test_predict_from_readings_and_warmup_padding(self) -> None:
        readings = _trending_readings(15)
        model, _ = train_from_readings(readings, alpha=0.01, save_path=None)

        full_pred = predict_next_temperature(readings, model=model)
        self.assertIsInstance(full_pred, float)

        # Warm-up with only 1 temperature value should still return a finite float
        warmup_pred = predict_next_temperature(recent_temperatures=[21.0], model=model)
        self.assertIsInstance(warmup_pred, float)

    def test_model_save_and_load_roundtrip(self) -> None:
        readings = _trending_readings(18)
        model, _ = train_from_readings(readings, alpha=0.5, save_path=None)
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "model.json"
            model.save(artifact)
            loaded = NextTemperatureModel.load(artifact)

            p1 = predict_next_temperature(
                recent_temperatures=[21.0, 21.3, 21.6],
                humidity=44.0,
                pressure=1011.0,
                model=model,
            )
            p2 = predict_next_temperature(
                recent_temperatures=[21.0, 21.3, 21.6],
                humidity=44.0,
                pressure=1011.0,
                model_path=artifact,
            )
            self.assertAlmostEqual(p1, p2, places=9)
            self.assertEqual(loaded.feature_names, model.feature_names)

    def test_train_from_project_generators_and_demo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "gen_model.json"
            model, metrics = train_from_generators(
                PROJECT_ROOT / "config" / "dashboard_live.json",
                n_readings=120,
                save_path=model_path,
            )
            self.assertTrue(model_path.exists())
            self.assertGreater(metrics["n_samples"], 0)
            self.assertGreater(model.metadata["training_samples"], 10)

            steps = run_generator_prediction_demo(
                PROJECT_ROOT / "config" / "dashboard_live.json",
                n_readings=25,
                model_path=model_path,
            )
            self.assertGreater(len(steps), 0)
            for step in steps:
                self.assertIn("predicted", step)
                self.assertIn("actual", step)

    def test_train_from_sample_csv_and_default_artifact(self) -> None:
        model, metrics = train_from_file(
            PROJECT_ROOT / "data" / "readings.csv",
            fmt="csv",
            room="laboratory",
            sensor_id="station-01",
            alpha=1e-3,
            save_path=None,
        )
        self.assertLess(metrics["mae"], 0.1)
        self.assertTrue(DEFAULT_MODEL_PATH.exists())
        pred = predict_next_temperature(
            recent_temperatures=[21.2, 21.6, 22.0],
            humidity=45.0,
            pressure=1011.0,
        )
        self.assertIsInstance(pred, float)

    def test_evaluate_rooms_status_warning_and_ok(self) -> None:
        readings = _trending_readings(10)
        # Add a cold second room ("basement") that should trigger WARNING
        for i in range(5):
            readings.append(
                {
                    "time": f"2026-10-01T12:{i:02d}:00+00:00",
                    "room": "basement",
                    "sensor_id": "station-02",
                    "metric": "temperature",
                    "value": 14.0 + 0.1 * i,
                    "unit": "C",
                }
            )
        model, _ = train_from_readings(readings, room="laboratory", sensor_id="station-01", save_path=None)
        statuses = evaluate_rooms_status(readings, low_temp_threshold=18.0, model=model)
        by_room = {s["room"]: s for s in statuses}
        self.assertEqual(by_room["laboratory"]["status"], "OK")
        self.assertFalse(by_room["laboratory"]["is_warning"])
        self.assertEqual(by_room["basement"]["status"], "WARNING")
        self.assertTrue(by_room["basement"]["is_warning"])

    def test_dashboard_helpers_and_series_comparison(self) -> None:
        from temperature_prediction import dashboard_app, predict_series_and_next

        sources = dashboard_app._discover_sources()
        self.assertGreater(len(sources), 0)
        csv_rows = dashboard_app._load_readings(PROJECT_ROOT / "data" / "readings.csv")
        model, _ = train_from_readings(csv_rows, room="laboratory", sensor_id="station-01", save_path=None)

        statuses = evaluate_rooms_status(csv_rows, low_temp_threshold=22.5, model=model)
        by_room = {s["room"]: s for s in statuses}
        self.assertEqual(by_room["laboratory"]["status"], "WARNING")
        self.assertEqual(by_room["office"]["status"], "OK")

        series = predict_series_and_next(csv_rows, room="laboratory", sensor_id="station-01", model=model)
        self.assertGreater(len(series["points"]), 1)
        self.assertIsNotNone(series["walk_forward_mae"])
        self.assertIsInstance(series["next_temperature"], float)

    def test_predict_dashboard_rooms_for_demo_and_floorplan(self) -> None:
        from dashboard_support import read_snapshot
        from heatmap_support import resolve_room_temperatures

        demo_path = PROJECT_ROOT / "data" / "dashboard_demo.json"
        snapshot = read_snapshot(demo_path)
        sensors = resolve_room_temperatures(snapshot)
        statuses = predict_dashboard_rooms(
            snapshot,
            demo_path,
            sensors,
            low_temp_threshold=21.5,
        )
        self.assertEqual(len(statuses), len(sensors))
        by_room = {s["room"]: s for s in statuses}
        # Bedroom sits at 20.27 C (below 21.5 C) while Living Room sits at 22.67 C
        self.assertEqual(by_room["Bedroom"]["status"], "WARNING")
        self.assertEqual(by_room["Living Room"]["status"], "OK")


if __name__ == "__main__":
    unittest.main()
