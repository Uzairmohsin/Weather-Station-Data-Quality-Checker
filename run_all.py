"""Run the checker, validation and report in order, and prove inputs are unchanged.

    python run_all.py ridgeline_data_pack [--time-basis logger|utc] [--test]
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fingerprint(folder):
    """SHA-256 of every file, to show the original dataset was not modified."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--time-basis", choices=["logger", "utc"])
    parser.add_argument("--config", type=Path, help="JSON file overriding thresholds")
    parser.add_argument("--test", action="store_true", help="run unit tests first")
    args = parser.parse_args()
    if not args.folder.is_dir():
        sys.exit("Data folder not found. Extract any ZIP first.")
    folder = str(args.folder.resolve())
    # The validator reads settings from a file so all steps use the same choice.
    settings = Path("run_settings.json")
    try:
        values = json.loads(args.config.read_text("utf-8-sig")) if args.config else {}
    except (OSError, json.JSONDecodeError):
        sys.exit("The --config file is missing or is not valid JSON.")
    values["time_basis"] = args.time_basis or values.get("time_basis", "logger")
    settings.write_text(json.dumps(values), encoding="utf-8")
    steps = []
    if args.test:
        steps.append(("Unit tests", ["-m", "pytest", "-q", str(ROOT / "tests")]))
    steps += [
        ("1/3 checker", [str(ROOT / "checker.py"), folder, "--config",
                         str(settings.resolve()), "--review", "review_candidates.csv"]),
        ("2/3 validation", [str(ROOT / "validate_flags.py"), folder, "--config",
                            str(settings.resolve())]),
        ("3/3 report", [str(ROOT / "make_report.py"), folder])]
    before = fingerprint(args.folder)
    failed = None
    for label, command in steps:
        print(f"== {label}", flush=True)
        if subprocess.run([sys.executable, *command]).returncode:
            failed = label
            break
    settings.unlink(missing_ok=True)
    if fingerprint(args.folder) != before:
        sys.exit("WARNING: files in the data folder changed during the run.")
    print(f"Data folder unchanged ({len(before)} files, SHA-256 compared).")
    if failed:
        sys.exit(f"Stopped at step: {failed}. Earlier outputs may be out of date.")
    print("Finished: flags.csv, report.html, validation_output/ (private).")


if __name__ == "__main__":
    main()
