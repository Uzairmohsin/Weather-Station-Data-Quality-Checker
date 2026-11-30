"""Run every detector in the right order and return the evidence."""
from collections import Counter
from types import SimpleNamespace

import pandas as pd

from .clock import apply_clock, clock_episodes, trusted_offsets
from .data_quality import (CHANNELS, PackError, add, check_integrity, check_limits,
                           load_pack, read_station, sampling_step, to_grid)
from .gps_checks import check_gps
from .sensor_checks import (add_context, check_persistent, check_rain_wind_humidity,
                            check_spikes, check_stuck, comparison_tables,
                            daily_residuals, network_weather)
from .solar_checks import (check_solar, check_solar_timing, relative_lags,
                           solar_day_lags, solar_elevation)


def analyse(folder, cfg, correct_clock=True):
    stations, found = load_pack(folder), []
    data, offsets, clocks, raw_grids, unusable = {}, {}, {}, {}, {}
    for sid, info in stations.items():
        if info["csv"] is None:
            continue
        try:
            rows, facts = read_station(info["csv"])
            step = sampling_step(rows, info["meta"].get("logger_interval_min"))
        except (PackError, ValueError, KeyError, UnicodeError) as error:
            unusable[sid] = type(error).__name__
            continue
        offsets[sid] = trusted_offsets(info["nmea"]) if info["nmea"] else []
        episodes = clock_episodes(offsets[sid], cfg)
        if correct_clock:
            corrected, clocks[sid] = apply_clock(rows, episodes, step, cfg)
            if any(r["applied"] for r in clocks[sid]):
                raw_grids[sid] = to_grid(rows, facts, step)[0]
            rows = corrected
        else:
            clocks[sid] = episodes
        data[sid] = to_grid(rows, facts, step)
    if not data:
        raise PackError("no station data could be loaded")
    span = (min(f.index[0] for f, _ in data.values()),
            max(f.index[-1] for f, _ in data.values()))
    for sid in stations:
        if sid not in data:
            add(found, sid, "all", span[0], span[1], "station_data_file_missing",
                f"data file could not be read ({unusable[sid]})" if sid in unusable
                else "no unique CSV filename matches this station_id", "strong")

    gps, shapes, lags, coordinates = {}, Counter(), {}, {}
    for sid, (frame, facts) in data.items():
        meta, step = stations[sid]["meta"], facts["step"]
        lat, lon = float(meta["lat"]), float(meta["lon"])
        coordinates[sid] = (lat, lon)
        elevation = solar_elevation(frame.index, lat, lon)
        check_integrity(sid, frame, facts, span, cfg, found)
        check_limits(sid, frame, step, cfg, found)
        check_stuck(sid, frame, step, elevation, cfg, found)
        check_spikes(sid, frame, step, cfg, found)
        check_solar(sid, frame, step, elevation, found)
        lags[sid] = solar_day_lags(frame["ghi_wm2"], step, elevation, lon, cfg)
        if stations[sid]["nmea"] is None:
            add(found, sid, "metadata", span[0], span[1], "gps_file_missing",
                "no unique NMEA filename matches this station_id", "strong")
        else:
            gps[sid], station_shapes = check_gps(
                sid, stations[sid]["nmea"], meta, span, cfg, found)
            shapes += station_shapes
    check_solar_timing(lags, cfg, found)

    # Solar timing before correction: independent evidence about each clock fix.
    solar_before = {}
    for sid, frame in raw_grids.items():
        lat, lon = coordinates[sid]
        step = data[sid][1]["step"]
        raw = solar_day_lags(frame["ghi_wm2"], step,
                             solar_elevation(frame.index, lat, lon), lon, cfg)
        solar_before[sid] = relative_lags({**lags, sid: raw}, sid, cfg["min_peers"])

    wide = comparison_tables(data, stations, cfg)
    residuals, persistent, weather = {}, [], []
    if len(data) >= 3:
        for sid, (_, facts) in data.items():
            residuals[sid] = daily_residuals(sid, wide, facts["step"], cfg)
            persistent += check_persistent(sid, residuals[sid], facts["step"], cfg, found)
            check_rain_wind_humidity(sid, data, wide, cfg, found)
        weather = network_weather(data, cfg)
    add_context(found, weather)
    return SimpleNamespace(
        stations=stations, data=data, found=found, gps=gps, shapes=shapes,
        clocks=clocks, offsets=offsets, span=span, weather=weather, wide=wide,
        residuals=residuals, persistent=persistent, lags=lags,
        solar_before=solar_before, relative_lags={
            sid: relative_lags(lags, sid, cfg["min_peers"]) for sid in lags})
