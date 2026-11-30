"""Robustness tests for unseen-data situations. SYNTHETIC data only."""
import pandas as pd
import pytest

import checker
from test_checker import acting, build, flags_for, pick, stamp


def shifted(column, amount, first, stop, station=1):
    def edit(number, table, fixes):
        if number == station:
            table.loc[first:stop - 1, column] += amount
        return table, fixes
    return edit


@pytest.mark.parametrize("column,amount,first,stop", [
    ("pressure_hpa", 3.0, 1008, 2304),  # fault repaired five days before the end
    ("temp_c", 4.0, 1152, 2016),        # fault in the middle only
])
def test_fault_that_ends_is_not_corrected_beyond_its_end(tmp_path, column, amount,
                                                        first, stop):
    table, _, times = flags_for(tmp_path, edit=shifted(column, amount, first, stop))
    rows = pick(table, "ZZ-2", channel=column)
    rows = rows[rows.action != "keep"]
    assert not rows.empty, "sustained fault was missed"
    day = pd.Timedelta("1D")
    assert (pd.to_datetime(rows.end_utc) <= times[stop - 1] + day).all()
    assert (pd.to_datetime(rows.start_utc) >= times[first] - day).all()
    covered = (pd.to_datetime(rows.end_utc) - pd.to_datetime(rows.start_utc)).sum()
    assert covered >= 0.8 * (times[stop - 1] - times[first])


def rewrite(folder, name, change):
    path = folder / name
    table = pd.read_csv(path, dtype=str)
    change(table).to_csv(path, index=False)


def run(folder):
    return checker.build_flags(folder, checker.load_config())[0]


def test_whole_number_columns(tmp_path):
    build(tmp_path / "pack")
    for number in range(1, 7):
        def integers(table):
            for column in ("pressure_hpa", "wind_kmh", "wind_dir_deg", "ghi_wm2"):
                table[column] = table[column].astype(float).round().astype(int)
            return table
        rewrite(tmp_path / "pack", f"ZZ-{number}.csv", integers)
    run(tmp_path / "pack")


def test_utc_suffix_timestamps(tmp_path):
    build(tmp_path / "pack")
    def suffix(table):
        table["timestamp_utc"] = table.timestamp_utc.str.replace(" ", "T") + ":00Z"
        return table
    rewrite(tmp_path / "pack", "ZZ-2.csv", suffix)
    assert acting(run(tmp_path / "pack")).empty


@pytest.mark.parametrize("content", ["", "timestamp_utc,temp_c,rh_pct,pressure_hpa,"
                                     "wind_kmh,wind_dir_deg,rain_mm,ghi_wm2\n"])
def test_one_unusable_station_file_does_not_stop_the_run(tmp_path, content):
    build(tmp_path / "pack")
    (tmp_path / "pack" / "ZZ-6.csv").write_text(content)
    rows = pick(run(tmp_path / "pack"), "ZZ-6", channel="all")
    assert (rows.action == "exclude").any()


def test_unrelated_empty_csv_is_ignored(tmp_path):
    build(tmp_path / "pack")
    (tmp_path / "pack" / "scratch.csv").write_text("")
    assert acting(run(tmp_path / "pack")).empty


@pytest.mark.parametrize("count", [1, 2])
def test_very_small_network_still_runs(tmp_path, count):
    build(tmp_path / "pack", ids=[f"ZZ-{n}" for n in range(1, count + 1)])
    run(tmp_path / "pack")


def test_merged_notes_stay_concise(tmp_path):
    def many(number, table, fixes):
        if number == 0:
            for first in range(300, 360, 2):
                table.loc[first, "temp_c"] = 95
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=many)
    assert table.note.str.len().max() <= 700


def test_time_basis_choice_changes_only_clock_affected_times(tmp_path):
    shift = pd.Timedelta("6h")
    times = build(tmp_path / "pack", clock=(0, 1440, shift))
    results = {}
    for basis in ("logger", "utc"):
        cfg = checker.load_config()
        cfg["time_basis"] = basis
        table = checker.build_flags(tmp_path / "pack", cfg)[0]
        results[basis] = pick(table, issue="logger_clock_offset").iloc[0]
    assert results["logger"].start_utc == stamp(times[0] + shift)
    assert results["utc"].start_utc == stamp(times[0])
    assert results["utc"].end_utc == stamp(times[1439])
    assert "true UTC" in results["logger"].note
    assert "logger times" in results["utc"].note


def test_input_files_are_not_modified(tmp_path):
    build(tmp_path / "pack", clock=(0, 1440, pd.Timedelta("6h")))
    before = {p.name: p.read_bytes() for p in (tmp_path / "pack").iterdir()}
    run(tmp_path / "pack")
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "pack").iterdir()}
