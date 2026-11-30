"""checker.py tests on SYNTHETIC data. They do not validate real-data flags."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import checker
from checks.decide import COLUMNS
from test_explore_data import LAT, LON, clean_station, rmc

STEP = pd.Timedelta("10min")
HEIGHTS = [500 + 40 * n for n in range(8)]


def build(folder, edit=None, ids=None, start="2031-05-01", clock=None):
    """clock = (first_row, last_row_exclusive, offset Timedelta) for station 0."""
    ids = ids or [f"ZZ-{n}" for n in range(1, 7)]
    rng = np.random.default_rng(1)
    times = pd.date_range(start, periods=20 * 144, freq=STEP)
    folder.mkdir(parents=True)
    meta = []
    for number, sid in enumerate(ids):
        meta.append({"station_id": sid, "name": f"Fictional {number}", "lat": LAT,
                     "lon": LON, "elevation_m": HEIGHTS[number],
                     "installed": "2030-01-01", "logger_interval_min": 10})
        table = clean_station(times, HEIGHTS[number], rng)
        offsets = pd.Series(pd.Timedelta(0), index=range(len(times)))
        if clock and number == 0:
            offsets.iloc[clock[0]:clock[1]] = clock[2]
            table["timestamp_utc"] = (times + pd.TimedeltaIndex(offsets)).strftime(
                "%Y-%m-%d %H:%M")
        fixes = [f"{times[i] + offsets[i]:%Y-%m-%d %H:%M:%S},{rmc(times[i])}"
                 for i in range(0, len(times), 6)]
        if edit:
            table, fixes = edit(number, table, fixes)
        table.to_csv(folder / f"{sid}.csv", index=False)
        (folder / f"{sid}.nmea").write_text("\n".join(fixes))
    pd.DataFrame(meta).to_csv(folder / "stations.csv", index=False)
    return times


def flags_for(tmp_path, **kwargs):
    times = build(tmp_path / "pack", **kwargs)
    table, review, _ = checker.build_flags(tmp_path / "pack", checker.load_config())
    return table, review, times


def pick(table, station="ZZ-1", **match):
    out = table[table.station_id == station]
    for key, value in match.items():
        out = out[out[key].str.contains(value, regex=False)]
    return out


def stamp(value):
    return value.strftime("%Y-%m-%d %H:%M")


def acting(table):
    return table[table.action != "keep"]


def test_clean_data_needs_no_action(tmp_path):
    table, _, _ = flags_for(tmp_path)
    assert acting(table).empty and list(table.columns) == COLUMNS


def sensor_faults(number, table, fixes):
    if number == 0:
        table.loc[300:340, "temp_c"] = 21.5
        table.loc[900, "temp_c"] += 12
        table.loc[1500:1503, "rh_pct"] = 101.5
        table.loc[1700:1703, "rh_pct"] = 140
        table = table.drop(range(2000, 2030))
        table = pd.concat([table, table.iloc[100:105]])
    return table, fixes


def test_sensor_and_record_faults(tmp_path):
    table, _, times = flags_for(tmp_path, edit=sensor_faults)
    stuck = pick(table, channel="temp_c", issue="stuck_value")
    assert stuck[["start_utc", "end_utc"]].values.tolist() == \
        [[stamp(times[300]), stamp(times[340])]]
    assert list(pick(table, issue="isolated_spike", channel="temp_c").action) == \
        ["exclude"]
    clipped = pick(table, issue="rh_slightly_above_100")
    assert list(clipped.action) == ["correct"] and "100.0" in clipped.note.iloc[0]
    assert (pick(table, channel="rh_pct", issue="outside").action == "exclude").all()
    gap = pick(table, issue="missing_timestamps")
    assert gap[["start_utc", "end_utc"]].values.tolist() == \
        [[stamp(times[2000]), stamp(times[2029])]]
    assert list(pick(table, issue="exact_duplicate").action) == ["correct"]


def test_keep_never_contradicts_an_action_on_the_same_channel(tmp_path):
    def mixed(number, table, fixes):
        if number == 0:
            table.loc[1500:1502, "rh_pct"] = 101.2
            table.loc[1501, "temp_c"] += 4
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=mixed)
    rows = pick(table, channel="rh_pct")
    for keep in rows[rows.action == "keep"].itertuples():
        clash = rows[(rows.action != "keep") & (rows.start_utc <= keep.end_utc)
                     & (rows.end_utc >= keep.start_utc)]
        assert clash.empty


def test_consecutive_readings_are_grouped(tmp_path):
    table, _, _ = flags_for(tmp_path, edit=sensor_faults)
    assert len(pick(table, issue="missing_timestamps")) == 1
    assert len(pick(table, issue="stuck_value", channel="temp_c")) == 1


def assert_single_correction(table, start, end, seconds):
    found = pick(table, issue="logger_clock_offset")
    assert len(found) == 1
    row = found.iloc[0]
    assert (row.action, row.channel) == ("correct", "all")
    assert (row.start_utc, row.end_utc) == (stamp(start), stamp(end))
    assert f"minus {seconds} s" in row.note
    # No knock-on flags from the same root cause.
    assert acting(table).issue.tolist() == ["logger_clock_offset"]


def test_clock_ahead_from_first_record(tmp_path):
    shift = pd.Timedelta("6h")
    table, _, times = flags_for(tmp_path, clock=(0, 1440, shift))
    assert_single_correction(table, times[0] + shift, times[1439] + shift, 21600)
    assert "36 to 0" in pick(table, issue="logger_clock").note.iloc[0]
    assert "Solar lag" in pick(table, issue="logger_clock").note.iloc[0]


def test_clock_behind_in_middle(tmp_path):
    shift = pd.Timedelta("-2h")
    table, _, times = flags_for(tmp_path, clock=(720, 1440, shift))
    assert_single_correction(table, times[720] + shift, times[1439] + shift, -7200)


def test_gps_offset_without_csv_jump_marks_uncertainty(tmp_path):
    def gps_only(number, table, fixes):
        if number == 0:
            for i in range(100, 200):
                logger, sentence = fixes[i].split(",", 1)
                moved = pd.Timestamp(logger) + pd.Timedelta("1h")
                fixes[i] = f"{moved:%Y-%m-%d %H:%M:%S},{sentence}"
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=gps_only)
    assert not pick(table, issue="clock_state_unknown").empty or \
        not pick(table, issue="logger_clock_unresolved").empty


def pressure_step(number, table, fixes):
    if number == 1:
        table.loc[1500:, "pressure_hpa"] += 3.0
    return table, fixes


def test_steady_pressure_step_is_correctable(tmp_path):
    table, _, times = flags_for(tmp_path, edit=pressure_step)
    row = pick(table, "ZZ-2", issue="calibration_step").iloc[0]
    assert row.action == "correct"
    assert abs(pd.Timestamp(row.start_utc) - times[1500]) <= 3 * STEP
    amount = float(row.note.split("Subtract ")[1].split()[0])
    assert amount == pytest.approx(3.0, abs=0.2)


def test_shared_weather_change_is_kept(tmp_path):
    def front(number, table, fixes):
        table.loc[1000:1002, "temp_c"] -= 8
        table.loc[1000:1002, "wind_kmh"] += 40
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=front)
    assert acting(table).empty
    assert (table.action == "keep").any()


@pytest.mark.parametrize("events,expected", [([1000], 0), ([1000, 1300], 1)])
def test_rain_gauge_needs_repeated_misses(tmp_path, events, expected):
    def rain(number, table, fixes):
        for first in (1000, 1300):
            if first in events and number != 2:
                table.loc[first:first + 11, "rain_mm"] = 0.6
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=rain)
    found = pick(table, "ZZ-3", issue="suspected_rain_gauge")
    assert (len(found) > 0) == bool(expected)


def test_occasional_bad_gps_lines_make_no_flag(tmp_path):
    def noise(number, table, fixes):
        fixes[10] = fixes[10][:-2] + "00"
        fixes[20] = "garbage"
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=noise)
    assert table[table.channel == "metadata"].empty


def test_missing_station_file(tmp_path):
    build(tmp_path / "pack")
    (tmp_path / "pack" / "ZZ-6.csv").unlink()
    table, _, _ = checker.build_flags(tmp_path / "pack", checker.load_config())
    assert list(pick(table, "ZZ-6", issue="station_data_file_missing").action) == \
        ["exclude"]


def test_results_do_not_depend_on_ids_or_dates(tmp_path):
    results = []
    for folder, ids, start in [("a", [f"ZZ-{n}" for n in range(1, 7)], "2031-05-01"),
                               ("b", [f"site_{c}" for c in "qwerty"], "2044-09-07")]:
        build(tmp_path / folder, edit=sensor_faults, ids=ids, start=start)
        table, _, _ = checker.build_flags(tmp_path / folder, checker.load_config())
        first = table[table.station_id == ids[0]]
        results.append(sorted(zip(first.channel, first.issue, first.action)))
    assert results[0] == results[1] and results[0]


def run_cli(cwd, *args):
    return subprocess.run([sys.executable, str(ROOT / "checker.py"), *args], cwd=cwd,
                          capture_output=True, text=True)


def test_command_line_writes_schema_and_time_format(tmp_path):
    build(tmp_path / "pack", edit=sensor_faults)
    done = run_cli(tmp_path, "pack")
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "flags.csv", dtype=str)
    assert list(table.columns) == COLUMNS
    assert set(table.action) <= {"exclude", "correct", "keep"}
    assert set(table.channel) <= {"temp_c", "rh_pct", "pressure_hpa", "wind_kmh",
                                  "wind_dir_deg", "rain_mm", "ghi_wm2", "all",
                                  "metadata"}
    for column in ("start_utc", "end_utc"):
        pd.to_datetime(table[column], format="%Y-%m-%d %H:%M")
    assert (table.start_utc <= table.end_utc).all() and table.note.str.len().gt(0).all()


@pytest.mark.parametrize("args", [["nowhere"], ["empty"]])
def test_command_line_fails_cleanly(tmp_path, args):
    (tmp_path / "empty").mkdir()
    done = run_cli(tmp_path, *args)
    assert done.returncode != 0 and "Traceback" not in done.stderr
    assert not (tmp_path / "flags.csv").exists()


def test_misses_during_network_storm_still_count(tmp_path):
    def storm(number, table, fixes):
        for first in (1000, 1300):
            if number != 2:
                table.loc[first:first + 11, "rain_mm"] = 2.0
                table.loc[first:first + 2, "wind_kmh"] += 40
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=storm)
    assert not pick(table, "ZZ-3", issue="suspected_rain_gauge").empty


def test_gps_side_timezone_is_not_applied_as_a_correction(tmp_path):
    def local_time(number, table, fixes):
        if number == 0:
            for i, line in enumerate(fixes):
                logger, sentence = line.split(",", 1)
                moved = pd.Timestamp(logger) + pd.Timedelta("5h30min")
                fixes[i] = f"{moved:%Y-%m-%d %H:%M:%S},{sentence}"
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=local_time)
    assert pick(table, action="correct", issue="clock").empty
    assert list(pick(table, issue="logger_clock_uncorroborated").action) == ["exclude"]


def test_nearby_humidity_overshoots_are_grouped(tmp_path):
    def overshoot(number, table, fixes):
        if number == 0:
            for first in (1500, 1510, 1520):
                table.loc[first:first + 1, "rh_pct"] = 101.0
        return table, fixes
    table, _, _ = flags_for(tmp_path, edit=overshoot)
    assert len(pick(table, issue="rh_slightly_above_100")) == 1


def test_stuck_high_humidity_excludes_whole_period(tmp_path):
    def high(number, table, fixes):
        if number == 0:
            table.loc[1500:1560, "rh_pct"] = 99.5 + (np.arange(61) % 2) * 0.3
            table.loc[1520:1522, "rh_pct"] = 101.0
        return table, fixes
    table, _, times = flags_for(tmp_path, edit=high)
    row = pick(table, channel="rh_pct", action="exclude",
               issue="saturated_while_peers_dry")
    assert len(row) == 1 and row.start_utc.iloc[0] <= stamp(times[1500])
    assert row.end_utc.iloc[0] >= stamp(times[1560])
