"""validate_flags.py on SYNTHETIC data."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import checker
import validate_flags
from test_checker import build, sensor_faults


def test_raw_checks_agree_and_summary_leaks_nothing(tmp_path):
    def edit(number, table, fixes):
        if number == 1:
            table.loc[2000:, "pressure_hpa"] += 3.0
        return sensor_faults(number, table, fixes)
    build(tmp_path / "pack", edit=edit, clock=(0, 1440, pd.Timedelta("6h")))
    (tmp_path / "pack" / "notes.md").write_text("2031-05-11 ZZ-1 SECRETNOTE\n")
    table = validate_flags.validate(tmp_path / "pack", tmp_path / "out",
                                    checker.load_config())
    assert "NOT CONFIRMED" not in set(table.raw_check)
    assert (table[table.issue == "logger_clock_offset"].raw_check == "confirmed").all()
    steps = table[table.issue.isin(["calibration_step", "isolated_spike"])]
    other = steps[steps.station_id != "ZZ-1"]
    assert len(other) and set(other.raw_check) == {"confirmed"}
    # Logger times on a clock-corrected station are ambiguous for simple re-checks.
    shifted = table[(table.station_id == "ZZ-1")
                    & ~table.issue.str.startswith("logger_clock")]
    assert set(shifted.raw_check) <= {"manual"}
    text = (tmp_path / "out" / "SHAREABLE_validation.txt").read_text()
    for secret in ["ZZ-", "Fictional", "SECRETNOTE", "2031", "21.5", "074"]:
        assert secret not in text
    assert list((tmp_path / "out" / "plots").glob("*.png"))
