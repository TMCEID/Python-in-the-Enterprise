"""Pure-Python Ridge Regression model and prediction function for next temperature."""
from __future__ import annotations

import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Iterable, Sequence

from temperature_prediction.features import (
    DEFAULT_HUMIDITY,
    DEFAULT_LAG,
    DEFAULT_PRESSURE,
    FEATURE_NAMES,
    extract_latest_features,
    make_feature_vector,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "temperature_model.json"


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Linear system is singular; increase Ridge alpha.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _to_delta_features(row: Sequence[float]) -> list[float]:
    """Convert [t0, t1, t2, mean_val, delta, hum, pres] into shift-invariant delta features."""
    t0, t1, t2, mean_val, delta, hum, pres = (float(v) for v in row)
    return [
        t0 - mean_val,
        t1 - mean_val,
        t2 - mean_val,
        delta,
        t1 - t2,
        hum,
        pres,
    ]


class NextTemperatureModel:
    """Standardized Ridge regression model predicting the next temperature delta."""

    def __init__(self, alpha: float = 1.0, lag: int = DEFAULT_LAG) -> None:
        if alpha <= 0 or not isfinite(alpha):
            raise ValueError("Ridge alpha must be a positive finite number.")
        self.alpha = float(alpha)
        self.lag = int(lag)
        self.feature_names: list[str] = [
            "temp_dev_0",
            "temp_dev_1",
            "temp_dev_2",
            "temp_delta_1",
            "temp_delta_2",
            "humidity",
            "pressure",
        ]
        self.feature_means: list[float] = []
        self.feature_stds: list[float] = []
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.metadata: dict = {}
        self.is_fitted: bool = False

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        metadata: dict | None = None,
    ) -> "NextTemperatureModel":
        """Fit standardized Ridge regression weights on (X, T_{t+1} - T_t) pairs."""
        n_samples = len(features)
        if n_samples == 0 or n_samples != len(targets):
            raise ValueError("features and targets must be non-empty and equal length.")

        n_features = len(features[0])
        if n_features != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features per row, got {n_features}.")

        delta_features = [_to_delta_features(row) for row in features]
        delta_targets = [float(y) - float(row[0]) for row, y in zip(features, targets)]

        means = [
            sum(row[j] for row in delta_features) / n_samples for j in range(n_features)
        ]
        stds = []
        for j in range(n_features):
            var = sum((row[j] - means[j]) ** 2 for row in delta_features) / n_samples
            std = sqrt(var)
            stds.append(std if std > 1e-12 else 1.0)

        y_mean = sum(delta_targets) / n_samples
        x_norm = [
            [(row[j] - means[j]) / stds[j] for j in range(n_features)]
            for row in delta_features
        ]
        y_centered = [dy - y_mean for dy in delta_targets]

        # Normal equations: (X^T X + alpha * I) w = X^T y
        xtx = [[0.0] * n_features for _ in range(n_features)]
        xty = [0.0] * n_features
        for i in range(n_samples):
            xi = x_norm[i]
            yi = y_centered[i]
            for j in range(n_features):
                xty[j] += xi[j] * yi
                for k in range(j, n_features):
                    xtx[j][k] += xi[j] * xi[k]

        for j in range(n_features):
            xtx[j][j] += self.alpha
            for k in range(j):
                xtx[j][k] = xtx[k][j]

        weights = _solve_linear_system(xtx, xty)

        self.feature_means = means
        self.feature_stds = stds
        self.weights = weights
        self.bias = y_mean
        self.metadata = dict(metadata or {})
        self.is_fitted = True
        return self

    def predict_features(self, feature_row: Sequence[float]) -> float:
        """Predict next temperature from a single unstandardized feature vector."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted or loaded before predicting.")
        if len(feature_row) != len(self.weights):
            raise ValueError(
                f"Expected {len(self.weights)} features, got {len(feature_row)}."
            )
        delta_row = _to_delta_features(feature_row)
        predicted_delta = self.bias
        for value, mean, std, weight in zip(
            delta_row, self.feature_means, self.feature_stds, self.weights
        ):
            predicted_delta += ((value - mean) / std) * weight
        return float(feature_row[0]) + float(predicted_delta)

    def predict_batch(self, features: Sequence[Sequence[float]]) -> list[float]:
        """Predict next temperatures for a batch of feature rows."""
        return [self.predict_features(row) for row in features]

    def evaluate(
        self, features: Sequence[Sequence[float]], targets: Sequence[float]
    ) -> dict[str, float]:
        """Compute MAE, RMSE, and R^2 on an evaluation dataset."""
        preds = self.predict_batch(features)
        n = len(targets)
        if n == 0 or len(preds) != n:
            raise ValueError("Evaluation set must be non-empty and match predictions.")
        errors = [p - float(y) for p, y in zip(preds, targets)]
        mae = sum(abs(e) for e in errors) / n
        mse = sum(e * e for e in errors) / n
        rmse = sqrt(mse)
        y_mean = sum(targets) / n
        ss_tot = sum((float(y) - y_mean) ** 2 for y in targets)
        ss_res = sum(e * e for e in errors)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        return {"n_samples": n, "mae": mae, "rmse": rmse, "r2": r2}

    @property
    def humidity_default(self) -> float:
        if self.is_fitted and len(self.feature_means) >= 6:
            return self.feature_means[5]
        return DEFAULT_HUMIDITY

    @property
    def pressure_default(self) -> float:
        if self.is_fitted and len(self.feature_means) >= 7:
            return self.feature_means[6]
        return DEFAULT_PRESSURE

    def to_dict(self) -> dict:
        """Serialize model parameters and metadata to a JSON-safe dictionary."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted model.")
        return {
            "model_type": "ridge_regression",
            "alpha": self.alpha,
            "lag": self.lag,
            "feature_names": self.feature_names,
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
            "weights": self.weights,
            "bias": self.bias,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NextTemperatureModel":
        """Restore a model from a serialized dictionary."""
        model = cls(alpha=float(data["alpha"]), lag=int(data["lag"]))
        model.feature_names = list(data["feature_names"])
        model.feature_means = [float(v) for v in data["feature_means"]]
        model.feature_stds = [float(v) for v in data["feature_stds"]]
        model.weights = [float(v) for v in data["weights"]]
        model.bias = float(data["bias"])
        model.metadata = dict(data.get("metadata", {}))
        model.is_fitted = True
        return model

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Save the fitted model to JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return destination

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "NextTemperatureModel":
        """Load a saved model from JSON."""
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def predict_next_temperature(
    readings: Iterable[dict] | None = None,
    *,
    recent_temperatures: Sequence[float] | None = None,
    humidity: float | None = None,
    pressure: float | None = None,
    room: str | None = None,
    sensor_id: str | None = None,
    model: NextTemperatureModel | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> float:
    """Predict and return the next temperature (in Celsius) as a float.

    Pass EITHER:
    - `readings`: an iterable/list of sensor reading dicts (from `simulate_sensors`,
      `raw.jsonl`, or `readings.csv`), OR
    - `recent_temperatures`: a sequence of recent temperature floats (oldest to newest),
      optionally with current `humidity` (%) and `pressure` (hPa).

    If `model` is omitted, the saved model at `model_path` is loaded automatically.
    """
    if readings is None and recent_temperatures is None:
        raise ValueError("Provide either `readings` or `recent_temperatures`.")
    if readings is not None and recent_temperatures is not None:
        raise ValueError("Provide either `readings` or `recent_temperatures`, not both.")

    active_model = model if model is not None else NextTemperatureModel.load(model_path)

    if readings is not None:
        feature_row = extract_latest_features(
            readings,
            room=room,
            sensor_id=sensor_id,
            lag=active_model.lag,
            humidity_fallback=active_model.humidity_default,
            pressure_fallback=active_model.pressure_default,
        )
    else:
        feature_row = make_feature_vector(
            recent_temperatures,  # type: ignore[arg-type]
            humidity=humidity,
            pressure=pressure,
            lag=active_model.lag,
            humidity_fallback=active_model.humidity_default,
            pressure_fallback=active_model.pressure_default,
        )

    return active_model.predict_features(feature_row)
