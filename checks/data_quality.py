"""Loading, record integrity, plausibility limits and shared settings."""
import re

import numpy as np
import pandas as pd


CHANNELS = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg",
            "rain_mm", "ghi_wm2"]


# Starting thresholds. These are engineering assumptions, NOT sensor datasheet
# values. Override any of them with --config my_thresholds.json.
CONFIG = {
    # Broad plausibility limits: outside these a reading is very unlikely to be real.
    "limits": {"temp_c": [-40, 60], "rh_pct": [0, 100], "pressure_hpa": [500, 1085],
               "wind_kmh": [0, 200], "wind_dir_deg": [0, 360],
               "rain_mm": [0, 50], "ghi_wm2": [-5, 1500]},
    # Hours of identical readings before a channel counts as possibly stuck.
    "stuck_hours": {"temp_c": 3, "rh_pct": 3, "pressure_hpa": 6, "wind_kmh": 3,
                    "wind_dir_deg": 3, "rain_mm": 2, "ghi_wm2": 1},
    "calm_hours": 12,
    # Spike: distance from a 13-sample median above BOTH k robust sigmas and a floor.
    "spike_window": 13, "spike_k": 6,
    "spike_floor": {"temp_c": 3, "rh_pct": 15, "pressure_hpa": 1.5, "wind_kmh": 25},
    # Minimum persistent departure from other stations worth investigating.
    # wind and solar are natural-log ratios (0.35 is about 30%, 0.15 about 15%).
    "residual": {"temp_c": 1.5, "dewpoint_c": 2.0, "rh_pct": 8, "pressure_hpa": 1.0,
                 "wind_dir_deg": 25, "wind_kmh": 0.35, "ghi_wm2": 0.15},
    "min_peers": 3,
    "rain_event_mm": 2.0,
    "clock_min_corr": 0.9, "clock_min_lag_min": 45,
    # GPS clock episode: enough lines, and offsets that agree with each other.
    "clock_min_gps_lines": 5, "clock_max_scatter_s": 60,
    # Minimum share of bad or void GPS lines before it is reported as a problem.
    "gps_bad_fraction": 0.2,
    # A relative humidity overshoot up to this many points may be set to 100.
    "rh_clip_tolerance": 3.0, "rh_group_gap_hours": 6,
    # A step is correctable only if the residual is this steady on both sides.
    "step_max_scatter": {"temp_c": 0.5, "pressure_hpa": 0.5},
    # "logger": times as written in the CSV. "utc": clock-corrected where known.
    "time_basis": "logger",
    "calm_exclude_hours": 6, "spike_max_samples": 3, "merge_gap_samples": 2,
    "weather_keep_fraction": 0.75, "maintenance_window_days": 2,
    "gps_max_distance_m": 250, "gps_max_altitude_m": 50, "gps_max_offset_s": 60,
}


class PackError(ValueError):
    """A problem described in our own words, containing no data values."""


def match_file(station_id, paths):
    """Find the one file whose name holds the station ID as a whole token."""
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(station_id.lower())}(?![a-z0-9])")
    exact = [p for p in paths if p.stem.lower() == station_id.lower()]
    found = exact or [p for p in paths if pattern.search(p.stem.lower())]
    return found[0] if len(found) == 1 else None


def load_pack(folder):
    meta, data_files = None, []
    for path in sorted(folder.rglob("*.csv")):
        try:
            header = {c.strip() for c in
                      pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns}
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
            continue  # unrelated or unusable; a station without data is reported
        if {"station_id", "lat", "lon", "elevation_m"} <= header:
            if meta is not None:
                raise PackError("more than one station metadata file")
            meta = pd.read_csv(path, dtype={"station_id": str}, encoding="utf-8-sig")
            meta.columns = meta.columns.str.strip()
        elif {"timestamp_utc", *CHANNELS} <= header:
            data_files.append(path)
    if meta is None:
        raise PackError("station metadata file not found")
    nmea_files = sorted(folder.rglob("*.nmea"))
    stations = {}
    for row in meta.to_dict("records"):
        sid = str(row["station_id"]).strip()
        stations[sid] = {"meta": row, "csv": match_file(sid, data_files),
                         "nmea": match_file(sid, nmea_files)}
    if not any(s["csv"] for s in stations.values()):
        raise PackError("no data CSV filename matches any station_id")
    return stations


def parse_utc(text):
    """ISO 8601 text to naive UTC. Values without an offset are taken as UTC."""
    return pd.to_datetime(text.str.strip(), format="ISO8601", errors="coerce",
                          utc=True).dt.tz_localize(None)


def read_station(path):
    """Parsed rows in FILE ORDER, exact duplicates removed. Raw files are not modified."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip()
    frame = raw[["timestamp_utc", *CHANNELS]].copy()
    frame["timestamp_utc"] = parse_utc(frame["timestamp_utc"])
    unparsed_values = {}
    for name in CHANNELS:
        numbers = pd.to_numeric(frame[name], errors="coerce")
        unparsed_values[name] = int((numbers.isna() | np.isinf(numbers)).sum())
        frame[name] = numbers.astype(float).replace([np.inf, -np.inf], np.nan)
    bad_times = int(frame["timestamp_utc"].isna().sum())
    exact = frame.duplicated() & frame["timestamp_utc"].notna()
    exact_times = frame.loc[exact, "timestamp_utc"]
    frame = frame[~exact].dropna(subset=["timestamp_utc"]).reset_index(drop=True)
    if frame.empty:
        raise PackError("a station file has no parseable timestamps")
    frame["logger_utc"] = frame["timestamp_utc"]
    info = {"rows": len(raw), "bad_timestamps": bad_times,
            "exact_duplicates": int(exact.sum()),
            "exact_times": pd.DatetimeIndex(exact_times),
            "unparsed_values": unparsed_values}
    return frame, info


def sampling_step(frame, interval_min):
    if interval_min and interval_min > 0:
        step = pd.Timedelta(minutes=float(interval_min))
    else:
        step = frame["timestamp_utc"].sort_values().drop_duplicates().diff().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        raise PackError("cannot determine a sampling interval")
    return step


def to_grid(rows, info, step):
    """Return (regular-grid frame, integrity facts) from file-ordered rows."""
    backwards = rows["timestamp_utc"].diff() < pd.Timedelta(0)
    conflict = rows.loc[rows["timestamp_utc"].duplicated(keep=False), "timestamp_utc"]
    frame = rows.drop_duplicates("timestamp_utc").set_index("timestamp_utc").sort_index()
    grid = pd.date_range(frame.index[0], frame.index[-1], freq=step)
    facts = dict(info, step=step,
                 conflict_times=pd.DatetimeIndex(conflict.unique()),
                 backward_times=pd.DatetimeIndex(rows.loc[backwards, "timestamp_utc"]),
                 off_grid=frame.index.difference(grid))
    return frame.reindex(grid), facts


def prepare(path, interval_min):
    rows, info = read_station(path)
    return to_grid(rows, info, sampling_step(rows, interval_min))


def episodes(times, step, join=1):
    """Group timestamps into (start, end) intervals; join allows small gaps."""
    times = pd.DatetimeIndex(times).dropna().unique().sort_values()
    if not len(times):
        return []
    breaks = np.flatnonzero(np.diff(times.values) > (step * join).to_timedelta64()) + 1
    return [(times[g[0]], times[g[-1]])
            for g in np.split(np.arange(len(times)), breaks)]


def add(found, sid, channel, start, end, check, evidence, strength="moderate"):
    found.append({"station_id": sid, "channel": channel, "start_utc": start,
                  "end_utc": end, "check": check, "evidence": evidence,
                  "strength": strength, "context": ""})


def check_integrity(sid, frame, facts, span, cfg, found):
    step = facts["step"]
    for start, end in episodes(facts["exact_times"], step):
        add(found, sid, "all", start, end, "exact_duplicate_rows",
            "identical rows repeat", "strong")
    for start, end in episodes(facts["conflict_times"], step):
        add(found, sid, "all", start, end, "conflicting_duplicate_timestamps",
            "same timestamp, different values; analysis keeps the first row, which "
            "may be the wrong one. Check clock reset or re-upload", "strong")
    for when in facts["backward_times"]:
        add(found, sid, "all", when, when, "timestamp_goes_backwards",
            "file order steps back in time", "strong")
    for start, end in episodes(facts["off_grid"], step):
        add(found, sid, "all", start, end, "off_grid_timestamp",
            "timestamp does not fit the logger interval")
    full = pd.date_range(span[0], span[1], freq=step)
    present = frame.index[frame[CHANNELS].notna().any(axis=1)]
    for start, end in episodes(full.difference(present), step):
        count = int((end - start) / step) + 1
        add(found, sid, "all", start, end, "missing_timestamps",
            f"{count} expected records absent versus network time span", "strong")
    for name in CHANNELS:
        blank = frame.index[frame[name].isna() & frame.index.isin(present)]
        for start, end in episodes(blank, step):
            add(found, sid, name, start, end, "missing_value",
                "blank or non-numeric value", "strong")


def check_limits(sid, frame, step, cfg, found):
    for name, (low, high) in cfg["limits"].items():
        values = frame[name]
        for start, end in episodes(values.index[(values < low) | (values > high)], step):
            part = values[start:end]
            add(found, sid, name, start, end, "outside_plausible_limits",
                f"range {part.min():g} to {part.max():g}; limits {low} to {high}",
                "strong")
