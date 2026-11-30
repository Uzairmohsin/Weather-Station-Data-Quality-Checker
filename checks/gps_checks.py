"""NMEA parsing, GPS location and logger-clock evidence."""
import re
from collections import Counter

import numpy as np
import pandas as pd

from .data_quality import add


SENTENCE = re.compile(r"\$([A-Z]{2}[A-Z]{3}),[^$*]*(?:\*[0-9A-Fa-f]{2})?")


LOG_TIME = re.compile(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d(?:\.\d+)?)?")


def line_shape(line):
    """Mask all content, keeping only standard sentence tags and punctuation."""
    parts = re.split(r"(\$G[A-Z](?:RMC|GGA|GLL|GSA|GSV|VTG|ZDA))", line.strip()[:160])
    masked = "".join(p if i % 2 else re.sub(r"[^\W\d_]", "a", re.sub(r"\d", "9", p))
                     for i, p in enumerate(parts))
    return re.sub(r"\*[9a]{2}(?![9a])", "*XX", masked)


def degrees_from(value, hemisphere):
    if hemisphere not in ("N", "S", "E", "W"):
        raise ValueError("bad hemisphere")
    number = float(value)
    degrees, minutes = divmod(number, 100)
    result = degrees + minutes / 60
    if minutes >= 60 or result > (90 if hemisphere in "NS" else 180):
        raise ValueError("coordinate out of range")
    return -result if hemisphere in "SW" else result


def parse_nmea_line(line):
    """Return a record dict; 'problem' is empty when the sentence is usable."""
    record = {"type": None, "problem": "", "lat": None, "lon": None, "alt": None,
              "time": None, "date": None, "logger_time": None}
    match = SENTENCE.search(line)
    if not match:
        record["problem"] = "no_sentence"
        return record
    sentence, record["type"] = match.group(0), match.group(1)[2:]
    outside = line[:match.start()] + " " + line[match.end():]
    stamp = LOG_TIME.search(outside)
    if stamp:
        record["logger_time"] = pd.to_datetime(stamp.group(0), errors="coerce")
    if "*" not in sentence:
        record["problem"] = "no_checksum"
        return record
    body, given = sentence[1:].rsplit("*", 1)
    calculated = 0
    for character in body:
        calculated ^= ord(character)
    if calculated != int(given, 16):
        record["problem"] = "bad_checksum"
        return record
    fields = body.split(",")
    try:
        if record["type"] == "RMC":
            record["time"], record["date"] = fields[1], fields[9]
            if fields[2] != "A":
                record["problem"] = "invalid_fix"
                return record
            record["lat"] = degrees_from(fields[3], fields[4])
            record["lon"] = degrees_from(fields[5], fields[6])
        elif record["type"] == "GGA":
            record["time"] = fields[1]
            if fields[6] in ("", "0"):
                record["problem"] = "invalid_fix"
                return record
            record["lat"] = degrees_from(fields[2], fields[3])
            record["lon"] = degrees_from(fields[4], fields[5])
            if int(fields[7]) < 4 or float(fields[8]) > 5:
                record["problem"] = "weak_fix"
            record["alt"] = float(fields[9]) if fields[9] else None
    except (ValueError, IndexError):
        record["problem"] = "malformed_fields"
    return record


def gps_offset_seconds(record):
    """Logger time minus GPS time in seconds (positive: logger is ahead)."""
    logger, clock = record["logger_time"], record["time"]
    if logger is None or pd.isna(logger) or not clock:
        return None
    try:
        seconds = int(clock[:2]) * 3600 + int(clock[2:4]) * 60 + float(clock[4:])
        if record["date"]:
            day = pd.to_datetime(record["date"], format="%d%m%y")
            return (logger - day - pd.Timedelta(seconds=seconds)).total_seconds()
    except ValueError:
        return None
    of_day = (logger - logger.normalize()).total_seconds()
    return (of_day - seconds + 43200) % 86400 - 43200


def check_gps(sid, path, meta, span, cfg, found):
    lines = [t for t in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if t.strip()]
    records = [parse_nmea_line(t) for t in lines]
    table = pd.DataFrame(records, columns=list(parse_nmea_line("").keys()))
    table["line"] = np.arange(1, len(table) + 1)
    table["offset_s"] = [gps_offset_seconds(r) for r in records]
    lat0, lon0 = float(meta["lat"]), float(meta["lon"])
    north = (pd.to_numeric(table["lat"]) - lat0) * 111195
    east = (pd.to_numeric(table["lon"]) - lon0) * 111195 * np.cos(np.radians(lat0))
    table["north_m"], table["east_m"] = north, east
    table["distance_m"] = np.hypot(north, east)

    def report(mask, check, evidence, strength="moderate"):
        rows = table[mask]
        if rows.empty:
            return
        stamps = pd.to_datetime(rows["logger_time"], errors="coerce").dropna()
        when = (stamps.min(), stamps.max()) if len(stamps) else (pd.NaT, pd.NaT)
        add(found, sid, "metadata", *when, check,
            f"{len(rows)} line(s), first at file line {rows['line'].iloc[0]}. {evidence}",
            strength)

    for problem in sorted(set(table["problem"]) - {""}):
        share = float((table["problem"] == problem).mean())
        report(table["problem"] == problem, f"gps_{problem}",
               f"{share:.1%} of lines; sentences not trusted.",
               "strong" if share > cfg["gps_bad_fraction"] else "weak")
    good = table["problem"] == ""
    far = good & (table["distance_m"] > cfg["gps_max_distance_m"])
    if far.any():
        report(far, "gps_location_mismatch",
               f"Median distance {table.loc[far, 'distance_m'].median():.0f} m from "
               f"metadata; {far.sum()} of {good.sum()} usable lines. Could be moved "
               "station, wrong metadata or GPS error",
               "strong" if far.sum() > 0.5 * good.sum() else "moderate")
    altitude = pd.to_numeric(table["alt"]) - float(meta["elevation_m"])
    report(good & (altitude.abs() > cfg["gps_max_altitude_m"]), "gps_altitude_mismatch",
           "GPS altitude is less precise than position", "weak")
    offsets = pd.to_numeric(table["offset_s"])
    late = offsets.abs() > cfg["gps_max_offset_s"]
    if late.any():
        report(late, "gps_logger_time_offset",
               f"Median logger minus GPS {offsets[late].median():+.0f} s. Assumes the "
               "text timestamp beside the sentence is the logger clock in UTC", "strong")
    dates = pd.to_datetime(table["date"], format="%d%m%y", errors="coerce")
    slack = pd.Timedelta(days=2)
    report((dates < span[0] - slack) | (dates > span[1] + slack), "gps_date_outside_data",
           "GPS date is far outside the data period")
    return table, Counter(line_shape(t) for t in lines)
