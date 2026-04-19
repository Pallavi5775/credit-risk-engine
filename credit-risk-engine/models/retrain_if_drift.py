import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def run_cmd(cmd: list[str]) -> int:
    logging.info("Running command: %s", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def run_once(args) -> bool:
    """Runs one monitor + optional retrain cycle. Returns True when retraining happened."""
    monitor_cmd = [
        sys.executable,
        "-m",
        "monitoring.model_monitor",
        "--reference",
        args.reference,
        "--recent",
        args.recent,
        "--bundle",
        args.bundle,
        "--output",
        args.monitor_output,
    ]
    monitor_code = run_cmd(monitor_cmd)

    drift_detected = monitor_code == 2
    if args.force:
        drift_detected = True

    if not drift_detected:
        logging.info("No drift detected. Skipping retraining.")
        print("No drift detected. Skipping retraining.")
        return False

    logging.warning("Drift detected (or forced). Starting retraining pipeline.")
    train_cmd = [
        sys.executable,
        "models/train.py",
        "--training-data",
        args.reference,
        "--recent-data",
        args.recent,
        "--rolling-window-rows",
        str(args.rolling_window_rows),
        "--snapshot-baseline",
        "--snapshot-dir",
        args.snapshot_dir,
    ]
    if args.challenger_diversity:
        train_cmd.append("--challenger-diversity")
    train_code = run_cmd(train_cmd)
    if train_code != 0:
        raise SystemExit(train_code)

    status = {
        "retrained": True,
        "reason": "drift_detected" if not args.force else "forced",
        "drift_report": str(Path(args.monitor_output).resolve()),
        "bundle_path": str(Path(args.bundle).resolve()),
        "training_data": str(Path(args.reference).resolve()),
        "recent_data": str(Path(args.recent).resolve()),
        "rolling_window_rows": int(args.rolling_window_rows),
        "snapshot_dir": str(Path(args.snapshot_dir).resolve()),
        "challenger_diversity": bool(args.challenger_diversity),
    }
    print(json.dumps(status, indent=2))
    return True


def main():
    parser = argparse.ArgumentParser(description="Trigger retraining when drift is detected.")
    parser.add_argument("--reference", required=True, help="Reference CSV path")
    parser.add_argument("--recent", required=True, help="Recent CSV path")
    parser.add_argument("--bundle", default="models/saved/pd_bundle.pkl")
    parser.add_argument("--monitor-output", default="monitoring/latest_drift_report.json")
    parser.add_argument("--force", action="store_true", help="Retrain even if drift not detected")
    parser.add_argument("--loop", action="store_true", help="Run continuously on interval")
    parser.add_argument("--interval-seconds", type=int, default=3600, help="Interval for loop mode")
    parser.add_argument("--max-cycles", type=int, default=0, help="Stop after N cycles in loop mode (0 means infinite)")
    parser.add_argument(
        "--rolling-window-rows",
        type=int,
        default=5000,
        help="Rows to keep from merged reference+recent data for retraining (0 disables rolling window)",
    )
    parser.add_argument(
        "--snapshot-dir",
        default="data/baselines",
        help="Directory for automatic baseline snapshots before retraining",
    )
    parser.add_argument(
        "--challenger-diversity",
        action="store_true",
        help="Enable diversified challenger candidates during retraining",
    )
    args = parser.parse_args()

    if not args.loop:
        run_once(args)
        return

    cycles = 0
    logging.info(
        "Starting loop mode: interval_seconds=%s, max_cycles=%s",
        args.interval_seconds,
        args.max_cycles,
    )
    while True:
        cycles += 1
        logging.info("Loop cycle %s started", cycles)
        run_once(args)
        if args.max_cycles > 0 and cycles >= args.max_cycles:
            logging.info("Reached max cycles (%s). Stopping loop.", args.max_cycles)
            break
        time.sleep(max(1, args.interval_seconds))


if __name__ == "__main__":
    main()
