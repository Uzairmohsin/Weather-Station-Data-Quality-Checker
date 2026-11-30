"""Stuck, spike, cross-station, rain, wind, humidity and weather checks."""
import numpy as np
import pandas as pd

from .data_quality import CHANNELS, add, episodes

LAPSE = 0.0065  # standard atmosphere temperature lapse rate, degC per metre


def circular_mean(degrees):
    radians = np.radians(np.asarray(degrees, float))
    radians = radians[~np.isnan(radians)]
    if not len(radians):
        return np.nan
    return np.degrees(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())) % 360


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def dewpoint(temp, rh):
    gamma = np.log(rh.where((rh > 0) & (rh <= 100)) / 100) + 17.62 * temp / (243.12 + temp)
    return 243.12 * gamma / (17.62 - gamma)


def check_stuck(sid, frame, step, elevation, cfg, found):
    for name, hours in cfg["stuck_hours"].items():
        values = frame[name]
        run_id = (values.ne(values.shift()) | values.isna()).cumsum()
        for _, run in values.dropna().groupby(run_id):
            duration = (run.index[-1] - run.index[0] + step) / pd.Timedelta(hours=1)
            value, needed, strength = run.iloc[0], hours, "moderate"
            if name in ("rain_mm", "ghi_wm2") and value == 0:
                continue  # zeros are handled by the rain and solar checks
            if name == "rh_pct" and value >= 98:
                needed, strength = 24, "weak"  # fog or saturation can be real
            if name == "wind_kmh" and value == 0:
                needed, strength = cfg["calm_hours"], "weak"
            if name == "wind_dir_deg":
                if not (frame.loc[run.index, "wind_kmh"] > 2).mean() > 0.8:
                    continue  # a vane may legitimately rest in calm air
            if name == "rain_mm":
                strength = "weak"  # a tipping bucket repeats values in steady rain
            if duration >= needed:
                add(found, sid, name, run.index[0], run.index[-1], "stuck_value",
                    f"value {value:g} unchanged for {duration:.1f} h", strength)
    dark_day = (elevation > 10) & (frame["ghi_wm2"] <= 0)
    for start, end in episodes(frame.index[dark_day], step):
        if end - start + step >= pd.Timedelta(hours=1):
            add(found, sid, "ghi_wm2", start, end, "zero_solar_in_daylight",
                "zero or negative while the sun is above 10 degrees", "strong")


def check_spikes(sid, frame, step, cfg, found):
    window = cfg["spike_window"]
    for name, floor in cfg["spike_floor"].items():
        values = frame[name]
        middle = values.rolling(window, center=True, min_periods=window // 2 + 1).median()
        deviation = (values - middle).abs()
        mad = deviation.rolling(window, center=True, min_periods=window // 2 + 1).median()
        hit = deviation > np.maximum(cfg["spike_k"] * 1.4826 * mad, floor)
        for start, end in episodes(frame.index[hit], step):
            add(found, sid, name, start, end, "spike",
                f"largest departure from local median {deviation[start:end].max():.1f}")


def peer_median(wide, sid, minimum):
    others = wide.drop(columns=sid)
    return others.median(axis=1).where(others.count(axis=1) >= min(minimum, others.shape[1]))


def comparison_tables(data, stations, cfg):
    """Station-by-time tables, adjusted for elevation where physics supports it."""
    wide = {n: pd.DataFrame({s: f[n] for s, (f, _) in data.items()}) for n in CHANNELS}
    for name, (low, high) in cfg["limits"].items():
        wide[name] = wide[name].where((wide[name] >= low) & (wide[name] <= high))
    height = pd.Series({s: float(stations[s]["meta"]["elevation_m"]) for s in data})
    raw_temp, raw_rh = wide["temp_c"], wide["rh_pct"]
    wide["dewpoint_c"] = dewpoint(raw_temp, raw_rh) + 0.002 * height
    wide["temp_c"] = raw_temp + LAPSE * height
    # Network temperature (not each station's own) keeps a bad thermometer from
    # contaminating the pressure comparison.
    network_temp = wide["temp_c"].median(axis=1)
    for sid in data:
        column = network_temp - LAPSE * height[sid]
        factor = 1 - LAPSE * height[sid] / (column + 273.15 + LAPSE * height[sid])
        wide["pressure_hpa"].loc[:, sid] *= factor ** -5.257
    return wide


def daily_residuals(sid, wide, step, cfg):
    per_day = pd.Timedelta(days=1) / step
    out = {}

    def daily(series, minimum):
        grouped = series.resample("1D")
        return grouped.median().where(grouped.count() >= minimum)

    for name in ("temp_c", "dewpoint_c", "rh_pct", "pressure_hpa"):
        residual = wide[name][sid] - peer_median(wide[name], sid, cfg["min_peers"])
        out[name] = daily(residual, per_day / 2)
    for name, floor in (("wind_kmh", 1.0), ("ghi_wm2", 50.0)):
        own = wide[name][sid]
        peers = peer_median(wide[name], sid, cfg["min_peers"])
        both = own.notna() & peers.notna()
        a = own.where(both).resample("1D").mean()
        b = peers.where(both).resample("1D").mean()
        enough = both.resample("1D").sum() >= per_day / 2
        out[name] = np.log((a + 0.1) / (b + 0.1)).where(enough & (b > floor))
    direction, speed = wide["wind_dir_deg"], wide["wind_kmh"]
    radians = np.radians(direction.where(speed > 5).drop(columns=sid))
    peers = np.degrees(np.arctan2(np.sin(radians).sum(axis=1, min_count=1),
                                  np.cos(radians).sum(axis=1, min_count=1)))
    peers = peers.where(radians.count(axis=1) >= min(cfg["min_peers"], radians.shape[1]))
    difference = wrap(direction[sid].where(speed[sid] > 5) - peers)
    base = circular_mean(difference)
    centred = wrap(difference - base)
    out["wind_dir_deg"] = daily(centred, 12) + wrap(base)
    return pd.DataFrame(out)


def level_shift(y, threshold, line_error, steady_limit=None):
    """A sustained change in level that may start and, optionally, end.

    Returns None, or the affected day positions [first, stop) with both levels.
    The affected side is assumed to be the one farther from the other stations.
    """
    n = len(y)

    def error(parts):
        return sum(np.abs(part - np.median(part)).sum() for part in parts) / n

    one = min(((error([y[:k], y[k:]]), k) for k in range(5, n - 4)), default=None)
    two = None
    for i in range(3, n - 5):
        for j in range(i + 3, n - 2):
            outer = np.r_[y[:i], y[j:]]
            if abs(np.median(y[:i]) - np.median(y[j:])) > threshold / 2:
                continue
            if abs(np.median(y[i:j])) <= abs(np.median(outer)):
                continue
            value = error([y[i:j], outer])
            if two is None or value < two[0]:
                two = (value, i, j)

    def clear(value, difference):
        return abs(difference) > max(threshold, 3 * value) and value < line_error

    if two and (one is None or two[0] < 0.6 * one[0]):
        value, i, j = two
        if clear(value, np.median(y[i:j]) - np.median(np.r_[y[:i], y[j:]])):
            first, stop = i, j
        else:
            return None
    else:
        if one is None:
            return None
        value, k = one
        before, after = np.median(y[:k]), np.median(y[k:])
        if not clear(value, after - before):
            return None
        first, stop = (k, n) if abs(after) >= abs(before) else (0, k)

    inside = np.zeros(n, bool)
    inside[first:stop] = True
    level, reference = np.median(y[inside]), np.median(y[~inside])
    departed = np.abs(y - reference) > abs(level - reference) / 2
    # A fault repaired shortly before the end leaves normal days at an edge.
    while first < stop and not departed[first]:
        first += 1
    while stop > first and not departed[stop - 1]:
        stop -= 1
    if stop - first < 2:
        return None
    inside[:] = False
    inside[first:stop] = True
    level, reference = np.median(y[inside]), np.median(y[~inside])
    steady = True
    if steady_limit is not None:
        allowed = max(3 * steady_limit, 0.25 * abs(level - reference))
        for part, centre in ((y[inside], level), (y[~inside], reference)):
            # One mixed boundary day is tolerated on each side.
            deviations = np.sort(np.abs(part - centre))
            steady &= len(part) >= 3 and deviations[-2] <= allowed
    return {"first": first, "stop": stop, "level": float(level),
            "reference": float(reference), "steady": bool(steady),
            "days": (int((~inside).sum()), int(inside.sum())),
            "scatter": (float(np.median(np.abs(y[~inside] - reference))),
                        float(np.median(np.abs(y[inside] - level))))}


def check_persistent(sid, residuals, step, cfg, found):
    """Offsets, one step change, gradual drift and temporary departures."""
    rows = []
    for name, series in residuals.items():
        threshold = cfg["residual"][name]
        series = series.dropna()
        if len(series) < 10:
            continue
        y = series.to_numpy()
        x = (series.index - series.index[0]).days.to_numpy().astype(float)
        i, j = np.triu_indices(len(y), 1)
        slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
        line = np.median(y - slope * x) + slope * x
        line_error = np.abs(y - line).mean()
        shift = level_shift(y, threshold, line_error,
                            cfg["step_max_scatter"].get(name))
        change = slope * (x[-1] - x[0])
        median = float(np.median(y))
        rows.append({"station_id": sid, "measure": name, "median_residual": median,
                     "drift_over_period": change,
                     "step_size": shift["level"] - shift["reference"]
                     if shift else np.nan})
        unit = "log ratio" if name in ("wind_kmh", "ghi_wm2") else "units"
        day_end = pd.Timedelta(days=1) - step
        channel = "rh_pct" if name == "dewpoint_c" else name
        note = (" May reflect siting or wrong elevation (1 hPa is about 8.5 m)."
                if name == "pressure_hpa" else
                " Siting can cause real differences.")
        if name == "dewpoint_c":
            note += " Dew point depends on both temp_c and rh_pct."
        if abs(median) > threshold and np.mean(np.sign(y) == np.sign(median)) >= 0.8:
            add(found, sid, channel, series.index[0], series.index[-1] + day_end,
                f"persistent_offset:{name}",
                f"median residual to peers {median:+.2f} {unit}." + note)
        step_found = shift is not None
        if shift:
            first, stop = shift["first"], shift["stop"]
            begin, finish = series.index[first], series.index[stop - 1]
            add(found, sid, channel, begin, finish + day_end, f"step_change:{name}",
                f"difference from peers was {shift['level'] - shift['reference']:+.2f} "
                f"{unit} away from its other level (day resolution)." + note)
            found[-1]["step_info"] = dict(
                shift, first_day=begin, last_day=finish,
                open_start=first == 0, open_end=stop == len(y))
        if (not step_found and abs(change) > threshold
                and np.abs(y - line).mean() < 0.6 * np.abs(y - median).mean()):
            add(found, sid, channel, series.index[0], series.index[-1] + day_end,
                f"gradual_drift:{name}",
                f"trend in residual totals {change:+.2f} {unit}; start of drift is "
                "not identified." + note)
        if not step_found:
            odd = series.index[(series - median).abs() > threshold]
            for start, end in episodes(odd, pd.Timedelta(days=1)):
                if end > start:
                    add(found, sid, channel, start, end + day_end,
                        f"temporary_departure:{name}",
                        "two or more days unlike this station's usual difference."
                        + note, "weak")
    return rows


def check_rain_wind_humidity(sid, data, wide, cfg, found):
    frame, facts = data[sid]
    step, hour = facts["step"], pd.Timedelta(hours=1)
    rain = wide["rain_mm"][sid]
    peers = peer_median(wide["rain_mm"], sid, cfg["min_peers"])
    join = int(3 * hour / step)
    for start, end in episodes(peers.index[peers > 0], step, join):
        expected = peers[start:end].sum()
        local = rain[start - hour:end + hour]
        if expected >= cfg["rain_event_mm"] and local.notna().mean() > 0.8 \
                and local.sum() < 0.2 * expected:
            rh = frame["rh_pct"][start:end].median()
            add(found, sid, "rain_mm", start, end, "rain_missed_or_low",
                f"peer median {expected:.1f} mm, station {local.sum():.1f} mm, "
                f"station median RH {rh:.0f}%. Rain can be patchy; repeated misses "
                "support a blockage more than one event",
                "moderate" if local.sum() == 0 else "weak")
    others = wide["rain_mm"].drop(columns=sid)
    for start, end in episodes(rain.index[rain > 0], step, join):
        nearby = others[start - 3 * hour:end + 3 * hour]
        if nearby.notna().any().sum() >= cfg["min_peers"] and nearby.sum().max() == 0:
            local = frame[start - hour:end + hour]
            add(found, sid, "rain_mm", start, end, "rain_only_here",
                f"station {rain[start:end].sum():.1f} mm, peers dry within 3 h; local "
                f"max RH {local['rh_pct'].max():.0f}%, temp range "
                f"{local['temp_c'].max() - local['temp_c'].min():.1f} C, median solar "
                f"{local['ghi_wm2'].median():.0f}. Could be a real shower, drainage "
                "after blockage, irrigation or gauge fault", "weak")
    windy = (frame["wind_kmh"] <= 0.5) & (peer_median(
        wide["wind_kmh"], sid, cfg["min_peers"]).reindex(frame.index) > 8)
    humid = (frame["rh_pct"] >= 99) & (peer_median(
        wide["rh_pct"], sid, cfg["min_peers"]).reindex(frame.index) < 80)
    for mask, channel, check, text in (
            (windy, "wind_kmh", "calm_while_peers_windy",
             "possible stalled anemometer or sheltered site"),
            (humid, "rh_pct", "saturated_while_peers_dry",
             "possible humidity sensor fault, condensation or local fog")):
        for start, end in episodes(frame.index[mask], step, 2):
            if end - start >= 3 * hour:
                add(found, sid, channel, start, end, check, text)


def network_weather(data, cfg):
    """Hours in which many stations change sharply together (likely real weather)."""
    hits = {}
    for sid, (frame, _) in data.items():
        hourly = frame.resample("1h")
        rain = hourly["rain_mm"].sum(min_count=1)
        temp, pressure = hourly["temp_c"].mean(), hourly["pressure_hpa"].mean()
        hits[sid] = ((temp.diff().abs() >= 3) | (pressure.diff(3).abs() >= 3)
                     | (hourly["wind_kmh"].max() >= 40) | (rain >= 5))
    count = pd.DataFrame(hits).astype(float).sum(axis=1)
    needed = max(3, int(np.ceil(len(data) / 2)))
    table = pd.DataFrame(hits)
    return [(s, e + pd.Timedelta(minutes=59), int(count[s:e].max()),
             [sid for sid in table if table.loc[s:e, sid].fillna(False).any()])
            for s, e in episodes(count.index[count >= needed], pd.Timedelta(hours=1), 2)]


def add_context(found, weather):
    clock = [f for f in found if f["check"] == "solar_timing_offset"]
    for item in found:
        if item["check"] in ("above_clear_sky", "light_at_night",
                             "zero_solar_in_daylight"):
            if any(c["station_id"] == item["station_id"]
                   and item["start_utc"] <= c["end_utc"]
                   and item["end_utc"] >= c["start_utc"] for c in clock):
                item["context"] += (" Overlaps a solar timing offset: check timing "
                                    "before blaming the solar sensor.")
        # Missed rain is deliberately not discounted: storms expose blocked gauges.
        if item["check"] in ("spike", "above_clear_sky", "rain_only_here"):
            if any(item["start_utc"] <= end and item["end_utc"] >= start
                   for start, end, *_ in weather):
                item["context"] = ("overlaps multi-station weather change: "
                                   "consider keeping")
        if item["check"] == "spike":
            near = {o["station_id"] for o in found
                    if o["check"] == "spike" and o["channel"] == item["channel"]
                    and o["station_id"] != item["station_id"]
                    and abs(o["start_utc"] - item["start_utc"]) <= pd.Timedelta("30min")}
            if near:
                item["context"] += f" Similar spike at {len(near)} other station(s)."
