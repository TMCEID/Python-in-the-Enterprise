"""CLI entry point for training and running the next-temperature ML model."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from temperature_prediction.model import DEFAULT_MODEL_PATH  # noqa: E402
from temperature_prediction.pipeline import (  # noqa: E402
    DEFAULT_SIMULATION_CONFIG,
    predict_from_session,
    run_generator_prediction_demo,
    train_from_file,
    train_from_generators,
    train_from_session,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the next-temperature machine learning model."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="Train and save the temperature prediction model.")
    train_cmd.add_argument(
        "--source",
        choices=("generators", "session", "csv"),
        default="generators",
        help="Training data source (default: generators).",
    )
    train_cmd.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Optional config, session/jsonl, or CSV path depending on --source.",
    )
    train_cmd.add_argument("--readings", type=int, default=600, help="Generated readings count.")
    train_cmd.add_argument("--room", type=str, default=None, help="Target room name.")
    train_cmd.add_argument("--sensor-id", type=str, default=None, help="Target sensor ID.")
    train_cmd.add_argument("--alpha", type=float, default=1.0, help="Ridge L2 regularization.")
    train_cmd.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)

    pred_cmd = sub.add_parser("predict", help="Predict next temperature from a session.")
    pred_cmd.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Session directory or raw.jsonl path (defaults to latest session).",
    )
    pred_cmd.add_argument("--room", type=str, default=None)
    pred_cmd.add_argument("--sensor-id", type=str, default=None)
    pred_cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)

    demo_cmd = sub.add_parser("demo", help="Stream generator readings and print predictions.")
    demo_cmd.add_argument("--config", type=Path, default=DEFAULT_SIMULATION_CONFIG)
    demo_cmd.add_argument("--readings", type=int, default=30)
    demo_cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)

    args = parser.parse_args()

    if args.command == "train":
        if args.source == "generators":
            cfg = args.path or DEFAULT_SIMULATION_CONFIG
            model, metrics = train_from_generators(
                cfg,
                n_readings=args.readings,
                room=args.room,
                sensor_id=args.sensor_id,
                alpha=args.alpha,
                save_path=args.model_out,
            )
        elif args.source == "session":
            if args.path is None:
                parser.error("--path is required when --source=session.")
            model, metrics = train_from_session(
                args.path,
                room=args.room,
                sensor_id=args.sensor_id,
                alpha=args.alpha,
                save_path=args.model_out,
            )
        else:
            csv_path = args.path or (PROJECT_ROOT / "data" / "readings.csv")
            model, metrics = train_from_file(
                csv_path,
                fmt="csv",
                room=args.room,
                sensor_id=args.sensor_id,
                alpha=args.alpha,
                save_path=args.model_out,
            )
        print(f"Saved model to: {args.model_out}")
        print(f"Samples: {model.metadata.get('training_samples')} | Metrics: {metrics}")
        return 0

    if args.command == "predict":
        predicted = predict_from_session(
            args.session,
            room=args.room,
            sensor_id=args.sensor_id,
            model_path=args.model,
        )
        print(f"Predicted next temperature: {predicted:.3f} C")
        return 0

    steps = run_generator_prediction_demo(
        args.config,
        n_readings=args.readings,
        model_path=args.model,
    )
    for idx, step in enumerate(steps, start=1):
        print(
            f"Step {idx:02d} | predicted={step['predicted']:.3f} C | "
            f"actual={step['actual']:.3f} C | abs_err={step['abs_error']:.3f} C"
        )
    if steps:
        mean_err = sum(s["abs_error"] for s in steps) / len(steps)
        print(f"Mean absolute error across {len(steps)} steps: {mean_err:.3f} C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
