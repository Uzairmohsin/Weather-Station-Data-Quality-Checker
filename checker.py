"""Weather station data quality checker.

    python checker.py ridgeline_data_pack

Writes flags.csv in the current working directory. Times are the timestamp_utc
values as they appear in the station CSV files (see README.md).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

from checks.data_quality import CONFIG, PackError
from checks.decide import Decider, add_maintenance, to_table
from checks.notes import maintenance_lines
from checks.pipeline import analyse


def load_config(path=None):
    cfg = json.loads(json.dumps(CONFIG))
    if path:
        for key, value in json.loads(Path(path).read_text("utf-8")).items():
            if key not in cfg:
                raise PackError("unknown config key")
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    return cfg


def build_flags(folder, cfg):
    result = analyse(folder, cfg)
    flags, review = Decider(result, cfg).run()
    add_maintenance(flags, maintenance_lines(folder, result.stations), cfg)
    return to_table(flags), review, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", help="JSON file overriding thresholds")
    parser.add_argument("--review", help="also write unflagged candidates (local only)")
    parser.add_argument("--time-basis", choices=["logger", "utc"],
                        help="timestamps for clock-affected rows (default: logger)")
    parser.add_argument("--debug", action="store_true",
                        help="full traceback (may contain confidential data)")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        sys.exit("Data folder not found. Extract any ZIP first.")
    output = Path("flags.csv")
    if args.folder.resolve() in (output.resolve().parent,
                                 *output.resolve().parent.parents):
        sys.exit("Run from outside the data folder so the original data stays untouched.")
    try:
        cfg = load_config(args.config)
        if args.time_basis:
            cfg["time_basis"] = args.time_basis
        table, review, _ = build_flags(args.folder, cfg)
        table.to_csv(output, index=False)
        if args.review:
            pd.DataFrame(review).to_csv(args.review, index=False)
    except PackError as error:
        sys.exit(f"Failed: {error}.")
    except Exception as error:
        if args.debug:
            raise
        frame = traceback.extract_tb(error.__traceback__)
        root = Path(__file__).resolve().parent
        own = [f for f in frame
               if Path(f.filename).resolve().parent in (root, root / "checks")]
        place = (own or frame)[-1]
        sys.exit(f"Failed: {type(error).__name__} in {Path(place.filename).name} "
                 f"line {place.lineno}. Safe to share; use --debug locally.")
    counts = table["action"].value_counts().to_dict()
    print(f"Wrote flags.csv: {len(table)} rows {counts}. "
          f"{len(review)} candidates left for review.")


if __name__ == "__main__":
    main()
