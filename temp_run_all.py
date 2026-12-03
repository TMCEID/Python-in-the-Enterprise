"""Temporary helper to run all sensor generator configs before launching the dashboard.

Delete this file once you no longer need it.

Examples:
    python temp_run_all.py
    python temp_run_all.py --fast
    python temp_run_all.py --fast --no-dashboard
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

from logging_service import configure_logging
from run_configuration import load_run_config
from run_stream import run_simulation

ROOT = Path(__file__).resolve().parent

GENERATOR_CONFIGS = [
    "config/simulation_quick.json",
    "config/simulation_10_readings.json",
    "config/simulation_continuous.json",
    "config/dashboard_live.json",
]


def run_all_generators(max_continuous_readings: int, fast: bool) -> list[Path]:
    """Run every simulation configuration in sequence and return created session folders."""
    sessions: list[Path] = []
    for relative_path in GENERATOR_CONFIGS:
        config_path = ROOT / relative_path
        config = load_run_config(config_path)
        configure_logging(config["logging"]["level"], config["logging"]["path"])

        if config["simulation"]["max_readings"] is None:
            config["simulation"]["max_readings"] = max_continuous_readings

        if fast:
            for sensor in config["simulation"]["sensors"]:
                sensor["interval_seconds"] = min(sensor["interval_seconds"], 0.25)

        print(f"\n=== Running generator: {relative_path} (max_readings={config['simulation']['max_readings']}) ===", flush=True)
        session_dir = run_simulation(config)
        sessions.append(session_dir)
    return sessions


def launch_dashboard(latest_snapshot: Path) -> int:
    """Start the Streamlit dashboard pointed at the newest generated snapshot."""
    if importlib.util.find_spec("streamlit") is None:
        print(
            "\nStreamlit is not installed in this Python environment.\n"
            "Install it first with:\n"
            "    python -m pip install -r requirements-dashboard.txt\n"
            "Then run:\n"
            f'    python -m streamlit run dashboard.py --server.address=127.0.0.1 -- "{latest_snapshot}"',
            file=sys.stderr,
        )
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "dashboard.py"),
        "--server.address=127.0.0.1",
        "--",
        str(latest_snapshot),
    ]
    print(f"\n=== Starting dashboard for: {latest_snapshot} ===", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Temporary script to run all sensor generators before starting the dashboard."
    )
    parser.add_argument(
        "--max-readings",
        type=int,
        default=10,
        help="Reading limit applied to continuous configs so they finish before the dashboard starts (default: 10).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Cap sensor intervals at 0.25s in memory for a quick test run.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Only run the generators and skip launching Streamlit.",
    )
    args = parser.parse_args()

    if args.max_readings < 1:
        parser.error("--max-readings must be at least 1.")

    sessions = run_all_generators(args.max_readings, args.fast)
    latest_snapshot = sessions[-1] / "latest.json"
    print(f"\nAll {len(sessions)} generator sessions finished. Latest snapshot: {latest_snapshot}")

    if args.no_dashboard:
        return 0
    return launch_dashboard(latest_snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
