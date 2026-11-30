"""Turn detector evidence into flags. Anything not justified goes to review."""
import re

import numpy as np
import pandas as pd

from .data_quality import episodes
from .sensor_checks import peer_median, wrap

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


def _overlap(a, b, pad=pd.Timedelta(0)):
    return a["start"] <= b["end"] + pad and a["end"] >= b["start"] - pad


class Decider:
    def __init__(self, result, cfg):
        self.r, self.cfg = result, cfg
        self.flags, self.review = [], []

    def flag(self, sid, channel, start, end, issue, action, note, logger=False):
        self.flags.append({"station_id": sid, "channel": channel, "start": start,
                           "end": end, "issue": issue, "action": action,
                           "note": note, "logger": logger})

    def hold(self, item, reason):
        self.review.append(dict(item, not_flagged_because=reason))

    def of(self, sid, check):
        return [f for f in self.r.found
                if f["station_id"] == sid and f["check"].startswith(check)]

    # ------------------------------------------------------------ clock
    def clock(self):
        for sid, reports in self.r.clocks.items():
            for rep in reports:
                for a, b in rep["uncertain"]:
                    self.flag(sid, "all", a, b, "clock_state_unknown", "exclude",
                              "Between GPS lines showing different clock states and no "
                              "matching CSV time jump; true time cannot be assigned.", True)
                evidence = (f"{rep['lines']} agreeing GPS lines, median logger minus GPS "
                            f"{rep['offset_s']:+.0f} s (scatter {rep['scatter_s']:.0f} s)")
                if rep["applied"]:
                    support, before = self.solar_support(sid, rep)
                    jump = "CSV time jump" in (rep["start_basis"], rep["end_basis"])
                    minutes = rep["applied_s"] / 60
                    agrees = before is not None and abs(before - minutes) <= \
                        self.cfg["clock_min_lag_min"]
                    contradicts = before is not None and abs(minutes) >= \
                        2 * self.cfg["clock_min_lag_min"] and \
                        abs(before) < self.cfg["clock_min_lag_min"]
                    if contradicts or not (jump or agrees):
                        self.flag(sid, "all", rep["logger_start"], rep["logger_end"],
                                  "logger_clock_uncorroborated", "exclude",
                                  f"{evidence}, but " + ("solar timing contradicts it. "
                                  if contradicts else "no CSV time jump or solar "
                                  "evidence supports it. ") + support + " The GPS-side "
                                  "time stamp may not be the CSV clock; confirm first.",
                                  True)
                        continue
                    self.flag(sid, "all", rep["logger_start"], rep["logger_end"],
                              "logger_clock_offset", "correct",
                              f"True UTC = timestamp_utc minus {rep['applied_s']:.0f} s. "
                              f"{evidence}. Bounds: start {rep['start_basis']}, end "
                              f"{rep['end_basis']}. Reused timestamps "
                              f"{rep['repeated_before']} to {rep['repeated_after']}. "
                              + support, True)
                    shift = pd.Timedelta(seconds=rep["applied_s"])
                    self.flags[-1]["utc"] = (rep["logger_start"] - shift,
                                             rep["logger_end"] - shift)
                elif rep["lines"] >= self.cfg["clock_min_gps_lines"]:
                    self.flag(sid, "all", rep["first"], rep["last"],
                              "logger_clock_unresolved", "exclude",
                              f"{evidence}; not corrected because {rep['reason']}.", True)
            loose = [r for r in reports if r["lines"] < self.cfg["clock_min_gps_lines"]]
            if sum(r["lines"] for r in loose) >= self.cfg["clock_min_gps_lines"]:
                self.flag(sid, "all", min(r["first"] for r in loose),
                          max(r["last"] for r in loose), "logger_clock_unstable",
                          "exclude", "Repeated GPS clock offsets that do not agree with "
                          "each other; no single correction is justified.", True)

    def solar_support(self, sid, rep):
        days = self.r.solar_before.get(sid, {})
        low = rep["logger_start"] - pd.Timedelta(seconds=max(rep["applied_s"], 0))
        high = rep["logger_end"] - pd.Timedelta(seconds=min(rep["applied_s"], 0))
        before = {d: v for d, v in days.items() if low <= d <= high}
        after = [self.r.relative_lags[sid][d] for d in before
                 if d in self.r.relative_lags[sid]]
        if not before or not after:
            return "No usable solar days to cross-check.", None
        value = float(np.median(list(before.values())))
        return (f"Solar lag vs peers: {value:+.0f} min before, "
                f"{np.median(after):+.0f} min after correction ({len(after)} days).",
                value)

    def solar_timing(self, item):
        sid = item["station_id"]
        for rep in self.r.clocks.get(sid, []):
            if rep["applied"] and item["start_utc"] <= rep["logger_end"] \
                    and item["end_utc"] >= rep["logger_start"]:
                return self.hold(item, "solar still differs near a corrected period")
        lines = [o for when, o in self.r.offsets.get(sid, [])
                 if item["start_utc"] <= when <= item["end_utc"]]
        if len(lines) >= self.cfg["clock_min_gps_lines"] and np.mean(
                np.abs(lines) <= self.cfg["gps_max_offset_s"]) >= 0.9:
            return self.hold(item, f"contradicted by {len(lines)} GPS lines showing a "
                                   "correct logger clock")
        if item.get("days", 0) >= 3:
            self.flag(sid, "ghi_wm2", item["start_utc"], item["end_utc"],
                      "solar_timing_unexplained", "exclude",
                      item["evidence"] + "; GPS cannot confirm or rule out a clock error.")
        else:
            self.hold(item, "solar-only evidence over fewer than 3 days")

    # ------------------------------------------------------------ sensors
    def co_change(self, sid, item):
        frame = self.r.data[sid][0]
        pad = pd.Timedelta("30min")
        part = frame[item["start_utc"] - pad:item["end_utc"] + pad]
        spread = part.max() - part.min()
        tests = {"temp_c": [("rh_pct", 10)], "rh_pct": [("temp_c", 1.5)],
                 "wind_kmh": [("pressure_hpa", 1.5)],
                 "pressure_hpa": [("wind_kmh", 25), ("temp_c", 3)]}
        names = [n for n, limit in tests.get(item["channel"], []) if spread[n] >= limit]
        if part["rain_mm"].sum() > 0:
            names.append("rain_mm")
        return names

    def sensor(self, item):
        sid, channel, check = item["station_id"], item["channel"], item["check"]
        start, end = item["start_utc"], item["end_utc"]
        frame, facts = self.r.data[sid]
        step = facts["step"]
        samples = int((end - start) / step) + 1
        add = lambda issue, action, note, ch=channel: self.flag(
            sid, ch, start, end, issue, action, note)
        if check == "outside_plausible_limits":
            values = frame.loc[start:end, channel]
            top = 100 + self.cfg["rh_clip_tolerance"]
            stuck_high = any(start <= o["end_utc"] and end >= o["start_utc"]
                             for o in self.of(sid, "saturated_while_peers_dry"))
            if channel == "rh_pct" and values.min() > 100 and values.max() <= top \
                    and not stuck_high:
                add("rh_slightly_above_100", "correct",
                    "Set only rh_pct values above 100 in this interval to 100.0. Assumes "
                    f"saturation overshoot within {self.cfg['rh_clip_tolerance']:g} "
                    "points; not checked against a datasheet.")
            else:
                add("outside_plausible_limits", "exclude", item["evidence"] + ".")
        elif check == "stuck_value":
            if item["strength"] == "weak":
                return self.hold(item, "weak repeat: calm, fog or steady rain can do this")
            add("stuck_value", "exclude", item["evidence"] + ".")
        elif check in ("light_at_night", "zero_solar_in_daylight"):
            add(check, "exclude", item["evidence"] + " (after any clock correction).")
        elif check == "above_clear_sky":
            others = {o["station_id"] for o in self.r.found
                      if o["check"] == check and o["station_id"] != sid
                      and start <= o["end_utc"] and end >= o["start_utc"]}
            if len(others) >= 2:
                add("shared_bright_sky", "keep",
                    f"Above the clear-sky estimate, also at {len(others)} other stations "
                    "at overlapping times; shared sky or model limit is more likely.")
            else:
                self.hold(item, "brief excess not shared; cloud enhancement is possible")
        elif check == "spike":
            changed = self.co_change(sid, item)
            if item["context"]:
                add("shared_rapid_change", "keep", "Rapid change with support elsewhere: "
                    + item["context"].strip().rstrip(".") + ".")
            elif changed:
                add("rapid_change_with_other_channels", "keep",
                    f"{', '.join(changed)} also changed within 30 min; possible local "
                    "weather, not independently verified.")
            elif samples <= self.cfg["spike_max_samples"]:
                add("isolated_spike", "exclude", item["evidence"] +
                    "; no matching change at peers or in related channels.")
            else:
                self.hold(item, "longer excursion; inspect the plot")
        elif check == "saturated_while_peers_dry" and any(
                start <= o["end_utc"] and end >= o["start_utc"]
                for o in self.of(sid, "outside_plausible_limits")
                if o["channel"] == "rh_pct"):
            add(check, "exclude", "Near saturation while peers were much drier, with "
                "values above 100 in the same period; sensor stuck high is suspected.")
        elif check == "calm_while_peers_windy":
            if samples * step >= pd.Timedelta(hours=self.cfg["calm_exclude_hours"]):
                add("calm_while_peers_windy", "exclude",
                    f"Near-zero wind for {samples * step / pd.Timedelta(hours=1):.1f} h "
                    "while the peer median exceeded 8 km/h; stall or obstruction suspected.")
            else:
                self.hold(item, "short calm could be shelter")
        elif check == "gradual_drift:dewpoint_c":
            self.hold(item, "cannot attribute to temp_c or rh_pct")
        elif check.startswith("gradual_drift"):
            if item["strength"] == "weak":
                return self.hold(item, "weak evidence")
            add("gradual_drift", "exclude", item["evidence"])
        else:
            self.hold(item, "context only; not enough evidence for an action")

    def rain(self, sid):
        misses = sorted((f for f in self.of(sid, "rain_missed_or_low")
                         if f["strength"] == "moderate" and not f["context"]),
                        key=lambda f: f["start_utc"])
        for item in self.of(sid, "rain_missed_or_low"):
            if item not in misses or len(misses) < 2:
                self.hold(item, "needs two or more complete misses; rain can be patchy")
        if len(misses) >= 2:
            groups = [[misses[0]]]
            rain = self.r.data[sid][0]["rain_mm"]
            for item in misses[1:]:
                previous = groups[-1][-1]["end_utc"]
                if item["start_utc"] - previous <= pd.Timedelta("72h") \
                        and rain[previous:item["start_utc"]].sum() == 0:
                    groups[-1].append(item)
                else:
                    groups.append([item])
            for group in groups:
                self.flag(sid, "rain_mm", group[0]["start_utc"], group[-1]["end_utc"],
                          "suspected_rain_gauge_failure", "exclude",
                          f"{len(group)} of {len(misses)} complete misses while peers "
                          "recorded rain; blockage suspected, not confirmed. Do not "
                          "replace with peer values.")
        for item in self.of(sid, "rain_only_here"):
            frame = self.r.data[sid][0][item["start_utc"]:item["end_utc"]]
            if frame["rh_pct"].max() < 70 and \
                    item["end_utc"] - item["start_utc"] >= pd.Timedelta("2h"):
                self.flag(sid, "rain_mm", item["start_utc"], item["end_utc"],
                          "rain_in_dry_air", "exclude",
                          "Rain for 2 h or more with RH below 70% and peers dry; "
                          "drainage, irrigation or gauge fault are possible.")
            else:
                self.hold(item, "could be a real local shower")

    # ------------------------------------------------------------ cross-station
    def peer_difference(self, sid, name):
        wide = self.r.wide[name]
        return (wide[sid] - peer_median(wide, sid, self.cfg["min_peers"])).dropna()

    @staticmethod
    def locate_step(series, day):
        """Best two-level split of sample differences around an estimated day."""
        window = series[day - pd.Timedelta("1D"):day + pd.Timedelta("2D")]
        values, best = window.to_numpy(), None
        for k in range(12, len(values) - 12):
            error = (np.abs(values[:k] - np.median(values[:k])).sum()
                     + np.abs(values[k:] - np.median(values[k:])).sum())
            if best is None or error < best[0]:
                best = (error, window.index[k])
        return best[1] if best else day

    def step_change(self, item):
        sid, name = item["station_id"], item["check"].split(":")[1]
        frame, facts = self.r.data[sid]
        step, info = facts["step"], item["step_info"]
        if name == "dewpoint_c":
            return self.hold(item, "derived from temp_c and rh_pct; judged on those")
        correctable = name in self.cfg["step_max_scatter"]
        start, end = frame.index[0], frame.index[-1]
        if correctable:
            series = self.peer_difference(sid, name)
            if not info["open_start"]:
                start = self.locate_step(series, info["first_day"])
            if not info["open_end"]:
                end = self.locate_step(
                    series, info["last_day"] + pd.Timedelta("1D")) - step
        else:
            if not info["open_start"]:
                start = info["first_day"]
            if not info["open_end"]:
                end = item["end_utc"]
        if not correctable or not info["steady"] or min(info["days"]) < 3 \
                or info["days"][0] < 5:
            return self.flag(sid, item["channel"], start, end, "step_change", "exclude",
                             "Difference from peers changed level over this period; not "
                             "steady or not additive enough to correct. The side farther "
                             "from peers is assumed faulty; boundaries are approximate.")
        inside = series[start:end]
        change = inside.median() - series.drop(inside.index).median()
        if name == "pressure_hpa":  # convert sea-level difference to station level
            change *= (frame.loc[start:end, name] /
                       self.r.wide[name].loc[start:end, sid]).median()
        extent = ("persists to the end of the data" if info["open_end"]
                  else "ends within the data")
        self.flag(sid, item["channel"], start, end, "calibration_step", "correct",
                  f"Subtract {change:+.2f} from {item['channel']}. Offset from peers "
                  f"{extent}; daily scatter {info['scatter'][0]:.2f} outside and "
                  f"{info['scatter'][1]:.2f} inside. Assumes the side farther from peers "
                  "is wrong; confirm in maintenance records.")

    def persistent(self, item):
        sid, name = item["station_id"], item["check"].split(":")[1]
        related = [f for f in self.r.found if f["station_id"] == sid and f is not item
                   and f["check"].startswith(("persistent_offset", "step_change"))]
        if any(f["check"] == f"step_change:{name}" for f in related):
            return self.hold(item, "explained by the step on the same channel")
        if name == "dewpoint_c" and any(f["channel"] in ("temp_c", "rh_pct")
                                        for f in related):
            return self.hold(item, "same root cause as the temp_c or rh_pct finding")
        self.flag(sid, item["channel"], item["start_utc"], item["end_utc"],
                  "persistent_difference_unverified", "keep",
                  item["evidence"].split(". ")[0].rstrip(".") + ". Siting and "
                  "calibration cannot be separated; retained but not verified. "
                  "Report separately from network averages.")

    # ------------------------------------------------------------ run
    def run(self):
        self.clock()
        for sid in self.r.data:
            self.rain(sid)
        for item in self.r.found:
            sid, check = item["station_id"], item["check"]
            if check == "station_data_file_missing":
                self.flag(sid, "all", item["start_utc"], item["end_utc"], check,
                          "exclude", item["evidence"].capitalize() + ".", True)
            elif check == "exact_duplicate_rows":
                self.flag(sid, "all", item["start_utc"], item["end_utc"], check,
                          "correct", "Keep one copy of each row and delete the "
                          "byte-identical repeats; no values change.", True)
            elif check == "missing_timestamps":
                self.flag(sid, "all", item["start_utc"], item["end_utc"], check,
                          "exclude", item["evidence"] + ". Leave as a gap; do not "
                          "interpolate; mark summaries as incomplete.")
            elif check == "missing_value":
                self.flag(sid, item["channel"], item["start_utc"], item["end_utc"],
                          check, "exclude", "Blank or non-numeric; do not fill.")
            elif check == "conflicting_duplicate_timestamps":
                self.flag(sid, "all", item["start_utc"], item["end_utc"], check,
                          "exclude", "Different rows share a timestamp and no supported "
                          "clock correction separates them.")
            elif check == "gps_location_mismatch" or (
                    check.startswith("gps_") and item["strength"] == "strong"
                    and check not in ("gps_logger_time_offset", "gps_file_missing")):
                if item["strength"] == "strong" and pd.notna(item["start_utc"]):
                    self.flag(sid, "metadata", item["start_utc"], item["end_utc"], check,
                              "exclude", item["evidence"] + " Applies to location/GPS "
                              "metadata only; verify on site. Sensor values are not "
                              "excluded by this flag.", True)
                else:
                    self.hold(item, "minority of fixes; likely GPS scatter")
            elif check.startswith("gps_"):
                self.hold(item, "routine GPS noise or handled by the clock analysis")
            elif check == "solar_timing_offset":
                self.solar_timing(item)
            elif check.startswith("rain_"):
                continue
            elif check.startswith("step_change"):
                self.step_change(item)
            elif check.startswith("persistent_offset"):
                self.persistent(item)
            elif check in ("timestamp_goes_backwards", "off_grid_timestamp"):
                self.hold(item, "symptom; covered by clock or duplicate flags")
            else:
                self.sensor(item)
        self.weather_keeps()
        return self.finish()

    def weather_keeps(self):
        needed = int(np.ceil(self.cfg["weather_keep_fraction"] * len(self.r.data)))
        for start, end, peak, members in self.r.weather:
            if peak >= max(3, needed):
                for sid in members:
                    self.flag(sid, "all", start, end, "network_weather_event", "keep",
                              f"Up to {peak} of {len(self.r.data)} stations changed "
                              "sharply within one hour; consistent with real weather.")

    def to_logger(self, item):
        """Express a corrected-time interval using the CSV's own timestamps."""
        sid = item["station_id"]
        if item["logger"] or sid not in self.r.data:
            return [item]
        frame = self.r.data[sid][0]
        part = frame.loc[item["start"]:item["end"], "logger_utc"]
        shift = (part - part.index.to_series()).ffill().bfill()
        if shift.isna().all() or (shift == pd.Timedelta(0)).all():
            return [item]
        pieces = []
        for _, run in shift.groupby((shift != shift.shift()).cumsum()):
            piece = dict(item, start=run.index[0] + run.iloc[0],
                         end=run.index[-1] + run.iloc[0])
            if run.iloc[0] != pd.Timedelta(0):
                piece["utc"] = (run.index[0], run.index[-1])
            pieces.append(piece)
        return pieces

    def finish(self):
        flags = [p for f in self.flags for p in self.to_logger(f)]
        flags = self.merge(flags)
        self.apply_time_basis(flags)
        kept = []
        for item in flags:
            if item["action"] == "keep":
                clash = [o for o in flags if o["action"] != "keep"
                         and o["station_id"] == item["station_id"] and _overlap(item, o)]
                if any((o["action"] == "exclude" and o["channel"] == "all") or
                       o["channel"] == item["channel"] != "all" for o in clash):
                    continue
                if item["channel"] == "all" and any(
                        o["action"] == "exclude" for o in clash):
                    item["note"] += " Channels excluded by other rows are not covered."
            kept.append(item)
        return kept, self.review

    def apply_time_basis(self, flags):
        """Document clock-affected rows; optionally report them in corrected UTC.

        Overlap tests below must compare like with like, so the swap happens once
        for every row that has a known true time.
        """
        form = "%Y-%m-%d %H:%M"
        for item in flags:
            if self.cfg["time_basis"] == "utc" and item["logger"] \
                    and "utc" not in item and item["issue"] == "exact_duplicate_rows":
                logger = self.r.data[item["station_id"]][0]["logger_utc"]
                first = logger.index[logger == item["start"]]
                last = logger.index[logger == item["end"]]
                if len(first) and len(last) and first[0] <= last[0] \
                        and first[0] != item["start"]:
                    item["utc"] = (first[0], last[0])
            if "utc" not in item:
                continue
            low, high = (value.strftime(form) for value in item["utc"])
            if self.cfg["time_basis"] == "utc":
                original = (item["start"].strftime(form), item["end"].strftime(form))
                item["note"] += (f" Rows carry logger times {original[0]} to "
                                 f"{original[1]} in the CSV (before the clock reset).")
                item["start"], item["end"] = item["utc"]
            else:
                item["note"] += (f" start_utc/end_utc here are CSV logger times of the "
                                 f"rows before the clock reset; true UTC {low} to {high}.")

    def merge(self, flags):
        """Join touching flags that share a station, channel and action."""
        out = []
        order = sorted(flags, key=lambda f: (f["station_id"], f["channel"],
                                             f["action"], f["logger"], f["start"]))
        for item in order:
            last = out[-1] if out else None
            data = self.r.data.get(item["station_id"])
            step = data[1]["step"] if data else pd.Timedelta("10min")
            same = last and all(last[k] == item[k]
                                for k in ("station_id", "channel", "action"))
            # Different corrections are never blended into one row.
            gap = step * self.cfg["merge_gap_samples"]
            clip = (item["issue"] == "rh_slightly_above_100" and last is not None
                    and last["issue"] == item["issue"])
            if clip:
                gap = pd.Timedelta(hours=self.cfg["rh_group_gap_hours"])
            if same and item["start"] <= last["end"] + gap and (
                    clip or item["action"] == "exclude" or
                    (item["action"] == "keep" and item["issue"] == last["issue"])):
                last["end"] = max(last["end"], item["end"])
                if "utc" in last and "utc" in item:
                    last["utc"] = (min(last["utc"][0], item["utc"][0]),
                                   max(last["utc"][1], item["utc"][1]))
                if item["issue"] not in last["issue"].split("+"):
                    last["issue"] += "+" + item["issue"]
                    last["note"] += " Also: " + item["note"]
            else:
                out.append(dict(item))
        return out


def add_maintenance(flags, notes, cfg):
    """Point to dated note lines near a flag. Proximity is not proof of cause."""
    window = pd.Timedelta(days=cfg["maintenance_window_days"])
    for item in flags:
        if item["action"] == "keep":
            continue
        near = []
        for line in notes.get(item["station_id"], []):
            reference, text = line.split(": ", 1)
            for value in re.findall(r"\d{4}-\d\d-\d\d", text):
                date = pd.to_datetime(value, errors="coerce")
                if pd.notna(date) and any(abs(date - edge.normalize()) <= window
                                          for edge in (item["start"], item["end"])):
                    near.append(reference)
        if near:
            item["note"] += (f" Dated maintenance note near boundary: "
                             f"{', '.join(sorted(set(near)))} (check; not proof).")


def to_table(flags):
    rows = [{"station_id": f["station_id"], "channel": f["channel"],
             "start_utc": f["start"].strftime("%Y-%m-%d %H:%M"),
             "end_utc": f["end"].strftime("%Y-%m-%d %H:%M"), "issue": f["issue"],
             "action": f["action"], "note": f["note"]} for f in flags]
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ["station_id", "start_utc", "channel"]).reset_index(drop=True)
