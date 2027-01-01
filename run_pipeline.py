import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(script: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(ROOT / script)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n=== Running: {' '.join(cmd)} ===")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"Step failed: {script} (exit code {res.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run football_sim pipeline.")
    parser.add_argument("--skip-ingest", action="store_true", help="Use existing SQLite matches.")
    parser.add_argument("--skip-train", action="store_true", help="Reuse saved models/.")
    args = parser.parse_args()

    if not args.skip_ingest:
        run_step("1_ingest.py")
    run_step("2_features.py")
    if not args.skip_train:
        run_step("3_train.py")
    run_step("4_simulate.py")
    run_step("5_evaluate.py")


if __name__ == "__main__":
    main()