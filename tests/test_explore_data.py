"""Tests on SYNTHETIC data only. Passing does not validate flags on real data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import explore_data as ex

START = "2031-05-01"
IDS = [f"ZZ-{n}" for n in range(1, 7)]
LAT, LON = 18.0, 74.0


def nmea(body):
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}"


def rmc(when, lat=LAT, lon=LON, status="A"):
    def convert(value, width):
        return f"{int(value):0{width}d}{(value % 1) * 60:07.4f}"
    return nmea(f"GPRMC,{when:%H%M%S},{status},{convert(lat, 2)},N,"
                f"{convert(lon, 3)},E,0.0,0.0,{when:%d%m%y},,")


def clean_station(times, height, rng):
    n = len(times)
    hour = (times.hour + times.minute / 60).to_numpy() + LON / 15
    day = np.sin((hour - 9) / 24 * 2 * np.pi)
    elevation = ex.solar_elevation(times, LAT, LON)
    temp = 25 + 6 * day - 0.0065 * height + rng.normal(0, .15, n)
    pressure = (1010 + np.sin(np.arange(n) / 500)) * (1 - height / 44330) ** 5.255
    return pd.DataFrame({
        "timestamp_utc": times.strftime("%Y-%m-%d %H:%M"),
        "temp_c": temp.round(2),
        "rh_pct": (60 - 15 * day + rng.normal(0, .5, n)).round(2),
        "pressure_hpa": (pressure + rng.normal(0, .08, n)).round(2),
        "wind_kmh": (12 + rng.normal(0, 1.5, n)).round(2),
        "wind_dir_deg": ((200 + rng.normal(0, 8, n)) % 360).round(1),
        "rain_mm": 0.0,
        "ghi_wm2": (ex.clear_sky(elevation) * .9
                    + np.where(elevation > 0, rng.normal(0, 3, n), 0))
        .clip(lower=0).round(2).to_numpy()})


def build(folder, faults=True):
    rng = np.random.default_rng(1)
    times = pd.date_range(START, periods=20 * 144, freq="10min")
    (folder / "data").mkdir(parents=True)
    (folder / "gps").mkdir()
    meta = []
    for number, sid in enumerate(IDS):
        height = 500 + 40 * number
        meta.append({"station_id": sid, "name": f"Fictional {number}", "lat": LAT,
                     "lon": LON, "elevation_m": height, "installed": "2030-01-01",
                     "logger_interval_min": 10})
        table = clean_station(times, height, rng)
        fixes = [f"{t:%Y-%m-%d %H:%M:%S} {rmc(t)}"
                 for t in times[::36]]
        if faults and number == 0:
            table.loc[300:340, "temp_c"] = 21.5           # stuck
            table.loc[900, "temp_c"] += 12                # spike
            table.loc[1500, "rh_pct"] = 140               # impossible
            table = table.drop(range(2000, 2030))         # gap
            table = pd.concat([table, table.iloc[100:105]])  # exact duplicates
        if faults and number == 1:
            table.loc[1440:, "temp_c"] += 3.0             # calibration step
            table["pressure_hpa"] += 4.0                  # constant offset
        if faults and number == 2:                        # clock 2 h ahead, days 8-14
            part = slice(8 * 144, 14 * 144)
            moved = table["ghi_wm2"].shift(12).fillna(0)
            table.loc[part, "ghi_wm2"] = moved.loc[part]
        if faults and number == 3:
            table["rain_mm"] = 0.0
            fixes = [f"{t:%Y-%m-%d %H:%M:%S} {rmc(t, lat=LAT + .02)}"
                     for t in times[::36]]
            fixes += ["garbage", rmc(times[0])[:-2] + "00"]
        if faults and number != 3:                        # shared rain, missed by one
            table.loc[table.index.isin(range(1000, 1012)), "rain_mm"] = 0.6
        table.to_csv(folder / "data" / f"{sid}.csv", index=False)
        (folder / "gps" / f"{sid}.nmea").write_text("\n".join(fixes))
    pd.DataFrame(meta).to_csv(folder / "stations.csv", index=False)
    (folder / "notes.md").write_text("SECRETNOTE ZZ-1 serviced\n")


@pytest.fixture(scope="module")
def faulty(tmp_path_factory):
    root = tmp_path_factory.mktemp("faulty")
    build(root / "pack")
    return ex.run(root / "pack", root / "out", plots=True), root / "out"


def has(found, number, check, channel=None):
    return [f for f in found if f["station_id"] == IDS[number]
            and f["check"].startswith(check)
            and (channel is None or f["channel"] == channel)]


@pytest.mark.parametrize("number,check,channel", [
    (0, "stuck_value", "temp_c"), (0, "spike", "temp_c"),
    (0, "outside_plausible_limits", "rh_pct"), (0, "missing_timestamps", "all"),
    (0, "exact_duplicate_rows", "all"), (1, "step_change:temp_c", "temp_c"),
    (1, "persistent_offset:pressure_hpa", "pressure_hpa"),
    (2, "solar_timing_offset", "all"), (3, "rain_missed_or_low", "rain_mm"),
    (3, "gps_location_mismatch", "metadata"), (3, "gps_no_sentence", "metadata"),
    (3, "gps_bad_checksum", "metadata")])
def test_planted_fault_is_found(faulty, number, check, channel):
    assert has(faulty[0], number, check, channel)


def test_boundaries_and_grouping(faulty):
    times = pd.date_range(START, periods=20 * 144, freq="10min")
    stuck = has(faulty[0], 0, "stuck_value", "temp_c")
    assert [(f["start_utc"], f["end_utc"]) for f in stuck] == [(times[300], times[340])]
    gap = has(faulty[0], 0, "missing_timestamps")
    assert [(f["start_utc"], f["end_utc"]) for f in gap] == [(times[2000], times[2029])]
    clock = has(faulty[0], 2, "solar_timing_offset")
    assert len(clock) == 1 and "120 min ahead" in clock[0]["evidence"]


def test_shareable_summary_leaks_nothing(faulty):
    text = (faulty[1] / "SHAREABLE_summary.txt").read_text()
    for secret in ["ZZ-", "Fictional", "SECRETNOTE", "2031", "garbage", "074"]:
        assert secret not in text


def test_clean_data_has_no_candidates(tmp_path):
    build(tmp_path / "pack", faults=False)
    found = ex.run(tmp_path / "pack", tmp_path / "out", plots=False)
    assert [f for f in found if f["strength"] != "weak"] == []


def test_conflicting_and_backward_timestamps(tmp_path):
    table = clean_station(pd.date_range(START, periods=100, freq="10min"), 500,
                          np.random.default_rng(2))
    repeated = table.iloc[40:46].assign(temp_c=1.0)
    path = tmp_path / "a.csv"
    pd.concat([table.iloc[:46], repeated, table.iloc[46:]]).to_csv(path, index=False)
    frame, facts = ex.prepare(path, 10)
    assert len(frame) == 100
    assert len(facts["conflict_times"]) == 6 and len(facts["backward_times"]) == 1


@pytest.mark.parametrize("line,problem", [
    ("", "no_sentence"), ("$GPRMC,1", "no_checksum"),
    (nmea("GPRMC,000000,A,bad"), "malformed_fields"),
    (rmc(pd.Timestamp(START), status="V"), "invalid_fix")])
def test_bad_nmea(line, problem):
    assert ex.parse_nmea_line(line)["problem"] == problem


def test_clock_offset_wraps_midnight():
    record = {"logger_time": pd.Timestamp("2031-05-02 00:00:30"),
              "time": "235930", "date": None}
    assert ex.gps_offset_seconds(record) == 60


def test_output_inside_data_folder_is_refused(tmp_path):
    with pytest.raises(ValueError):
        ex.run(tmp_path, tmp_path / "out")


def test_line_shape_masks_content():
    shape = ex.line_shape("STATIONX 2031-05-01 " + nmea("GPRMC,123456,A,x"))
    assert "STATIONX" not in shape and "2031" not in shape and shape.endswith("*XX")


def test_timing_context_added(faulty):
    related = has(faulty[0], 2, "above_clear_sky") + has(faulty[0], 2, "light_at_night")
    assert related and all("timing offset" in f["context"] for f in related)
