"""Build report.html (A4, self-contained) from flags.csv and local validation.

    python make_report.py ridgeline_data_pack

Reads flags.csv (current folder), validation_output/flags_validated.csv and, if
present, review_decisions.json (your own decisions). Nothing is sent anywhere.
Station names and findings are CONFIDENTIAL.
"""
import argparse
import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from checks.data_quality import CHANNELS, PackError, load_pack, read_station
from checks.decide import COLUMNS

NAMES = {"temp_c": "Temperature", "rh_pct": "Humidity", "pressure_hpa": "Pressure",
         "wind_kmh": "Wind speed", "wind_dir_deg": "Wind direction",
         "rain_mm": "Rain", "ghi_wm2": "Sunshine", "all": "All readings",
         "metadata": "Location record"}

# issue: (plain description, effect, check on site or None if no visit is needed)
ISSUES = {
    "logger_clock_offset": ("Recorder clock was wrong", "Readings are filed under the wrong time",
        "Compare the recorder clock with GPS time; check time-sync settings and clock battery"),
    "logger_clock_unresolved": ("Recorder clock problem, not fixable from data", "Times cannot be trusted",
        "Compare the recorder clock with GPS time; check time-sync settings and clock battery"),
    "logger_clock_uncorroborated": ("Clock evidence disagrees", "Times cannot be trusted",
        "Find out which clock stamps the GPS lines and compare it with GPS time"),
    "logger_clock_unstable": ("Recorder clock unsteady", "Times cannot be trusted",
        "Check time-sync settings, clock battery and power"),
    "clock_state_unknown": ("Time uncertain around a clock change", "These times cannot be trusted", None),
    "stuck_value": ("Sensor repeated one value", "Real changes were not recorded",
        "Inspect the sensor, cable and connector; compare with a hand-held reference"),
    "outside_plausible_limits": ("Impossible readings", "These values cannot be used",
        "Inspect the sensor, cable and connector; compare with a hand-held reference"),
    "isolated_spike": ("Sudden unsupported jump", "These values cannot be used",
        "Look for a loose connection, water entry or electrical interference"),
    "step_change": ("Reading level shifted against other stations", "Affected values cannot be used",
        "Check mounting, surroundings and sensor against a reference"),
    "calibration_step": ("Sensor offset against other stations", "Usable only after the stated correction",
        "Compare the sensor with a reference; check for replacement or recalibration"),
    "gradual_drift": ("Slow drift against other stations", "Affected values cannot be used",
        "Clean the sensor and compare it with a reference"),
    "saturated_while_peers_dry": ("Humidity appears stuck high", "Humidity cannot be used",
        "Inspect the humidity sensor and its shield for water or dirt"),
    "calm_while_peers_windy": ("Wind sensor read calm in windy weather", "Wind would be underestimated",
        "Check that the cups turn freely and nothing blocks the wind"),
    "suspected_rain_gauge_failure": ("Possible blocked or failed rain gauge", "Rain totals would be too low",
        "Clear and inspect the funnel; check level, tipping mechanism and cable; pour-test"),
    "rain_in_dry_air": ("Rain recorded in dry air", "Rain totals may be too high",
        "Check for leaks, irrigation, vibration; pour-test the gauge"),
    "light_at_night": ("Sunshine recorded at night", "Sunshine data cannot be used",
        "Check the sunshine sensor, its wiring and the recorder time"),
    "zero_solar_in_daylight": ("No sunshine recorded in daylight", "Sunshine would be underestimated",
        "Check the sensor for covering, damage or loose wiring"),
    "solar_timing_unexplained": ("Sunshine timing unexplained", "Sunshine data cannot be used",
        "Check recorder time, sensor shading and recorded coordinates"),
    "rh_slightly_above_100": ("Humidity slightly above 100%", "Usable after capping at 100%", None),
    "missing_timestamps": ("Readings missing", "Totals and averages are incomplete",
        "Check power, storage and recorder logs for the cause of the gap"),
    "missing_value": ("Blank readings", "Values are unavailable", None),
    "exact_duplicate_rows": ("Rows recorded twice", "Usable after removing copies", None),
    "conflicting_duplicate_timestamps": ("Two different readings for one time", "Neither can be trusted",
        "Check recorder time settings and data-upload history"),
    "station_data_file_missing": ("No usable data file", "Nothing available from this station",
        "Recover the recorder data; check power and storage"),
    "gps_location_mismatch": ("GPS disagrees with recorded location", "Map position is uncertain",
        "Confirm the station position and correct the station record"),
}
PRIORITY_RULES = [
    "sensors (or station-wide systems) with a visit-addressable problem in the last 48 hours of data",
    "of those, ones with data that software cannot repair",
    "sensor-days lost to those problems",
]


# ---------------------------------------------------------------- evidence
def base_issues(text):
    return text.split("+")


def union_hours(intervals, step):
    total, current = pd.Timedelta(0), None
    for start, end in sorted((s, e + step) for s, e in intervals):
        if current is None or start > current[1]:
            if current:
                total += current[1] - current[0]
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    if current:
        total += current[1] - current[0]
    return total / pd.Timedelta(hours=1)


def load_inputs(folder, flags_path, validated_path):
    stations = load_pack(folder)
    flags = pd.read_csv(flags_path, dtype=str, keep_default_na=False)
    if list(flags.columns) != COLUMNS:
        raise PackError("flags.csv does not have the required columns")
    if not set(flags.action) <= {"exclude", "correct", "keep"}:
        raise PackError("flags.csv has an unknown action value")
    if not validated_path.exists():
        raise PackError("validation results not found; run validate_flags.py first")
    checked = pd.read_csv(validated_path, dtype=str, keep_default_na=False)
    for column in ("start_utc", "end_utc"):
        checked[column] = pd.to_datetime(checked[column]).dt.strftime("%Y-%m-%d %H:%M")
    key = lambda t: sorted(map(tuple, t[COLUMNS[:-1]].values.tolist()))
    if key(flags) != key(checked):
        raise PackError("validation results do not match flags.csv; rerun run_all.py "
                        "with the same settings")
    flags = flags.merge(checked[COLUMNS[:-1] + ["stable", "raw_check"]]
                        .drop_duplicates(COLUMNS[:-1]), on=COLUMNS[:-1], how="left")
    flags["start"] = pd.to_datetime(flags.start_utc)
    flags["end"] = pd.to_datetime(flags.end_utc)
    spans, steps = [], {}
    for sid, info in stations.items():
        try:
            rows, _ = read_station(info["csv"])
        except Exception:  # unusable files already appear in flags.csv
            continue
        times = rows.timestamp_utc.sort_values()
        spans.append((times.iloc[0], times.iloc[-1]))
        gap = times.drop_duplicates().diff().median()
        steps[sid] = gap if pd.notna(gap) else pd.Timedelta("10min")
    if not spans:
        raise PackError("no station data could be read")
    span = (min(s for s, _ in spans), max(e for _, e in spans))
    return stations, flags, steps, span


def load_review(path, stations):
    if not path.exists():
        return {}
    review = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in ("visit_station", "runner_up_station"):
        if review.get(key) and review[key] not in stations:
            raise PackError(f"review file: {key} is not a station_id in this dataset")
    if review.get("visit_station"):
        if not str(review.get("reason", "")).strip():
            raise PackError("review file: give your reason for the chosen visit_station")
        if review["visit_station"] == review.get("runner_up_station"):
            raise PackError("review file: visit and runner-up must be different stations")
    for item in review.get("rejected_flags", []):
        if not {"station_id", "channel", "start_utc", "reason"} <= set(item):
            raise PackError("review file: each rejected flag needs station_id, channel, "
                            "start_utc and reason")
    return review


def mark_rejected(flags, review):
    """Flags you disagree with stay visible but do not drive the recommendation."""
    flags["rejected"] = False
    for item in review.get("rejected_flags", []):
        match = ((flags.station_id == item["station_id"])
                 & (flags.channel == item["channel"])
                 & (flags.start_utc == item["start_utc"]))
        if not match.any():
            raise PackError("review file: a rejected flag matches no row in flags.csv")
        flags.loc[match, "rejected"] = True
    return flags


def channel_table(sid, flags, step, span):
    """For each channel: share excluded, and whether correction or caution applies."""
    period = (span[1] - span[0] + step) / pd.Timedelta(hours=1)
    own = flags[(flags.station_id == sid) & ~flags.rejected]
    out = {}
    for name in CHANNELS:
        part = own[own.channel.isin([name, "all"])]
        excluded = part[part.action == "exclude"]
        share = min(1.0, union_hours(zip(excluded.start, excluded.end), step) / period)
        out[name] = {
            "excluded": share,
            "correct": bool((part.action == "correct").any()),
            "unverified": bool(part.issue.str.contains("unverified").any()),
        }
    return out


def cell(info, limit):
    """Plain-language usability for the climate summary."""
    share = info["excluded"]
    mark = "†" if info["unverified"] else ""
    if share >= limit:
        return "no", f"Leave out ({share:.0%} bad){mark}"
    percent = "<1" if 0 < share < 0.01 else f"{share * 100:.0f}"
    if info["correct"]:
        extra = f", {percent}% out" if share else ""
        return "fix", f"Fix first{extra}{mark}"
    if share:
        return "gap", f"Use, {percent}% out{mark}"
    return ("check", "Use with care†") if mark else ("ok", "Use")


def rank_stations(flags, stations, steps, span):
    """Order stations by transparent rules (compared in turn), not a score."""
    ranked = []
    recent = span[1] - pd.Timedelta("48h")
    for sid in stations:
        own = flags[(flags.station_id == sid) & (flags.action != "keep")
                    & ~flags.rejected & (flags.raw_check != "NOT CONFIRMED")]
        open_items, lost = {}, set()
        for row in own.itertuples():
            if row.end < recent:
                continue
            if row.channel == "metadata":  # a record problem, not a failing sensor
                continue
            for issue in base_issues(row.issue):
                if ISSUES.get(issue, (None, None, None))[2] is None:
                    continue
                key = (row.channel, issue)
                open_items.setdefault(key, []).append(row)
                if row.action == "exclude":
                    lost.add(key)
        by_channel = {}
        for (channel, _), rows in open_items.items():
            for row in rows:
                if row.action == "exclude":
                    by_channel.setdefault(channel, []).append((row.start, row.end))
        step = steps.get(sid, pd.Timedelta("10min"))
        days = sum(union_hours(v, step) * (len(CHANNELS) if c == "all" else 1)
                   for c, v in by_channel.items()) / 24
        # One failing sensor seen by two checks still counts once.
        sensors = {channel for channel, _ in open_items}
        unrepairable = {channel for channel, _ in lost}
        ranked.append({"station_id": sid, "key": (len(sensors), len(unrepairable),
                                                  round(days, 2)),
                       "items": open_items})
    ranked.sort(key=lambda r: tuple(-v for v in r["key"]) + (r["station_id"],))
    return ranked


def compare(first, second):
    """First rule that separates two entries: (direction, word, rule index)."""
    for index, (a, b) in enumerate(zip(first["key"], second["key"])):
        if a != b:
            return (1, "more", index) if a > b else (-1, "fewer", index)
    return None


def comparison_sentence(chosen, runner, runner_name):
    result = compare(chosen, runner)
    name = f"<b>{escape(runner_name)}</b>"
    if result is None:
        return (f"The written rules do not separate it from the runner-up, {name}, so "
                "they give no reason to rank it higher.")
    direction, word, index = result
    numbers = f"({chosen['key'][index]:g} compared with {runner['key'][index]:g})"
    measure = ("sensor-days lost to visit-addressable problems" if index == 2
               else PRIORITY_RULES[index])
    if direction > 0:
        return (f"Under the written rules it ranks above the runner-up, {name}: it has "
                f"{word} {measure} {numbers}.")
    return (f"The written rules alone rank it below the runner-up, {name}: it has "
            f"{word} {measure} {numbers}. Its higher priority rests on the "
            "reviewer’s reason.")


# ---------------------------------------------------------------- HTML
def timeline(names, flags, span):
    width, left, row = 700, 150, 13
    total = max((span[1] - span[0]).total_seconds(), 1)
    height = row * len(names) + 16
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             'aria-label="When data is excluded or needs correction">']
    for number, (sid, name) in enumerate(names.items()):
        y = number * row
        parts.append(f'<text x="0" y="{y + 9}">{escape(name[:26])}</text>'
                     f'<rect x="{left}" y="{y + 1}" width="{width - left}" '
                     'height="10" fill="#eef0f2"/>')
        own = flags[(flags.station_id == sid) & ~flags.rejected]
        # Whole-station rows are tall; single-sensor rows are half height.
        for action, colour in (("correct", "#5b8fb9"), ("exclude", "#b4532a")):
            for item in own[(own.action == action)
                            & (own.channel != "metadata")].itertuples():
                x = left + (item.start - span[0]).total_seconds() / total * (width - left)
                x = min(max(x, left), width - 1)
                w = max((item.end - item.start).total_seconds() / total
                        * (width - left), 1.2)
                top, tall = (y + 1, 10) if item.channel == "all" else (
                    (y + 1, 5) if action == "exclude" else (y + 6, 5))
                parts.append(f'<rect x="{x:.1f}" y="{top}" width="{min(w, width - x):.1f}"'
                             f' height="{tall}" fill="{colour}"/>')
    parts.append(f'<text x="{left}" y="{height - 3}">{span[0]:%d %b %Y}</text>'
                 f'<text x="{width}" y="{height - 3}" text-anchor="end">'
                 f'{span[1]:%d %b %Y}</text></svg>')
    return "".join(parts)


def main_problems(flags, names, limit=6):
    """One line per station and kind of problem, largest data loss first."""
    rows = []
    used = flags[(flags.action != "keep") & ~flags.rejected].copy()
    used["first_issue"] = used.issue.str.split("+").str[0]
    for (sid, issue), part in used.groupby(["station_id", "first_issue"]):
        text = ISSUES.get(issue, (issue.replace("_", " "), "See flags.csv", None))
        sensors = ", ".join(sorted({NAMES.get(c, c) for c in part.channel}))
        hours = sum((e - s).total_seconds() / 3600
                    for s, e in zip(part.start, part.end))
        action = " and ".join(sorted(set(part.action)))
        doubt = (part.raw_check == "NOT CONFIRMED").any()
        fragile = (part.stable.astype(str).str.lower() != "true").any()
        certainty = ("Raw-data recheck disagrees" if doubt else
                     "Sensitive to settings" if fragile else
                     "Holds with stricter and looser settings")
        weight = hours * (len(CHANNELS) if (part.channel == "all").any() else 1)
        rows.append(((action != "correct", weight), [
            names[sid], f"{text[0]} ({sensors}; {len(part)} "
            f"period{'s' if len(part) > 1 else ''})", text[1], action, certainty]))
    rows.sort(key=lambda r: r[0], reverse=True)
    return [r[1] for r in rows[:limit]], max(0, len(rows) - limit)


def visit_plan(entry):
    tasks = []
    for (_, issue) in entry["items"]:
        task = ISSUES[issue][2]
        if task not in tasks:
            tasks.append(task)
    shown = tasks[:3]
    plan = [("0–10 min", "Safety check. Photograph the station. Note recorder time, "
                         "power and damage before touching anything.")]
    each = 40 // max(len(shown), 1)
    for number, task in enumerate(shown):
        plan.append((f"{10 + number * each}–{10 + (number + 1) * each} min", task + "."))
    plan.append(("50–60 min", "Confirm fresh readings arrive and are sensible. Record "
                              "what was found, changed and still unexplained."))
    return plan, len(tasks) - len(shown)


def build_html(stations, flags, steps, span, review, limit=0.5):
    names = {sid: str(info["meta"].get("name") or sid)
             for sid, info in stations.items()}
    ranked = rank_stations(flags, stations, steps, span)
    by_id = {r["station_id"]: r for r in ranked}
    candidates = [r for r in ranked if r["key"][0] > 0]
    rule_pick = candidates[0] if candidates else None
    tie = len(candidates) > 1 and candidates[0]["key"] == candidates[1]["key"]
    chosen_id = review.get("visit_station") or (
        rule_pick["station_id"] if rule_pick and not tie else None)
    runner_id = review.get("runner_up_station") or next(
        (r["station_id"] for r in ranked
         if r["station_id"] != chosen_id and r["key"][0] > 0), None)
    reviewed = bool(str(review.get("reviewed_by", "")).strip())

    cells = {sid: {c: cell(v, limit) for c, v in channel_table(
        sid, flags, steps.get(sid, pd.Timedelta("10min")), span).items()}
        for sid in stations}
    kinds = [kind for row in cells.values() for kind, _ in row.values()]
    counts = flags[~flags.rejected].action.value_counts()
    table = "".join(
        f"<tr><th>{escape(names[s])}<small>{escape(s)}</small></th>" +
        "".join(f'<td class="{k}">{escape(t)}</td>' for k, t in cells[s].values()) +
        "</tr>" for s in stations)
    heads = "".join(f"<th>{NAMES[c]}</th>" for c in CHANNELS)
    problems, more = main_problems(flags, names)
    problem_rows = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r)
                           + "</tr>" for r in problems) or \
        '<tr><td colspan="5">No problem met the rules for exclusion or correction.</td></tr>'

    def evidence(sid):
        lines = []
        for (channel, issue), rows in list(by_id[sid]["items"].items())[:3]:
            first, last = min(r.start for r in rows), max(r.end for r in rows)
            actions = " and ".join(sorted({r.action for r in rows}))
            lines.append(f"<li>{escape(ISSUES[issue][0])} — {NAMES.get(channel, channel)}, "
                         f"{first:%d %b %H:%M} to {last:%d %b %H:%M} ({actions}).</li>")
        return "<ul>" + "".join(lines) + "</ul>" if lines else ""

    if chosen_id is None:
        reason = ("The two leading stations are tied under the ranking rules. A person "
                  "must choose." if tie else
                  "The data shows no unresolved problem that a visit is known to fix. "
                  "This does not prove every station is healthy.")
        visit = f"<h2>Technician visit</h2><p><b>No automatic recommendation.</b> {reason}</p>"
    else:
        entry = by_id[chosen_id]
        by_person = bool(review.get("visit_station"))
        why = []
        if by_person:
            why.append(f"<b>Reviewer's choice.</b> {escape(str(review.get('reason', '')))}")
            if rule_pick and rule_pick["station_id"] != chosen_id:
                why.append("This differs from the rule-based ranking, which placed "
                           f"{escape(names[rule_pick['station_id']])} first.")
        if runner_id:
            why.append(comparison_sentence(entry, by_id[runner_id], names[runner_id]))
        else:
            why.append("No other station has an unresolved problem under these rules.")
        plan, extra = visit_plan(entry)
        steps_html = "".join(f"<tr><th>{a}</th><td>{escape(b)}</td></tr>" for a, b in plan)
        runner_html = (f"<p class='sub'>Runner-up evidence ({escape(names[runner_id])}):</p>"
                       + evidence(runner_id)) if runner_id else ""
        visit = (f"<h2>Technician visit: {escape(names[chosen_id])} "
                 f"<small>({escape(chosen_id)})</small></h2><p>{' '.join(why)}</p>"
                 f"<div class='two'><div><p class='sub'>Evidence at this station:</p>"
                 f"{evidence(chosen_id) or '<p>No rule-based evidence.</p>'}</div>"
                 f"<div>{runner_html}</div></div>"
                 + (f"<table class='plan'>{steps_html}</table>" if steps_html else "")
                 + (f"<p>{extra} further check(s) listed in flags.csv if time allows.</p>"
                    if extra > 0 else "")
                 + "<p class='sub'>Ranking rules, applied in order: " +
                 "; then ".join(PRIORITY_RULES) + ".</p>")

    doubts = [
        "These flags come from automatic rules. “Use” means no problem met the rules, "
        "not that the sensor has been proven accurate.",
        "Comparing stations cannot separate local weather or surroundings from sensor "
        "error with certainty. A fault shared by many stations may be missed.",
        "A problem present at the end of the data may have been fixed since "
        f"{span[1]:%d %b %Y}. Check recent readings before travelling.",
    ]
    failed = int((flags.raw_check == "NOT CONFIRMED").sum())
    manual = int((flags.raw_check == "manual").sum())
    fragile = int((flags.stable.astype(str).str.lower() != "true").sum())
    doubts.append(f"Of {len(flags)} flag rows, {manual} have no automatic raw-data "
                  f"recheck, {failed} disagree with it (not used for ranking), and "
                  f"{fragile} change under stricter or looser settings.")
    if flags.rejected.any():
        doubts.append(f"The reviewer rejected {int(flags.rejected.sum())} flag row(s); "
                      "they are not used here but remain in flags.csv.")
    doubts += [str(t) for t in review.get("uncertainties", [])][:3]

    utc_note = ""
    if flags.note.str.contains("logger times|CSV logger times", regex=True).any():
        utc_note = ("Where a recorder clock was wrong, apply the clock correction in "
                    "flags.csv before using those times. ")
    banner = "" if reviewed else ('<p class="draft">DRAFT: automatic findings, not yet '
                                  "reviewed by a person.</p>")
    reviewer = (f"Reviewed by {escape(str(review['reviewed_by']))}." if reviewed else "")
    summary = (f"{len(stations)} stations, data from {span[0]:%d %b %Y} to "
               f"{span[1]:%d %b %Y}. Of {len(kinds)} station-and-sensor combinations: "
               f"<b>{kinds.count('ok')}</b> had no problem found, "
               f"<b>{kinds.count('gap') + kinds.count('check')}</b> are usable with "
               f"gaps or care, <b>{kinds.count('fix')}</b> need a correction first, and "
               f"<b>{kinds.count('no')}</b> should be left out. flags.csv has "
               f"{counts.get('exclude', 0)} exclude, {counts.get('correct', 0)} correct "
               f"and {counts.get('keep', 0)} keep entries.")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weather network health</title><style>
@page {{ size: A4; margin: 11mm; }}
* {{ box-sizing: border-box; }}
body {{ font: 9.4pt/1.35 "Segoe UI", Arial, sans-serif; color: #1c2228;
  background: #fff; max-width: 188mm; margin: 0 auto; padding: 4mm; }}
h1 {{ font-size: 15pt; margin: 0 0 2px; }} h2 {{ font-size: 11pt; margin: 9px 0 3px;
  border-bottom: 1px solid #9aa4ad; break-after: avoid; }}
p {{ margin: 3px 0; }} ul {{ margin: 2px 0 2px 15px; padding: 0; }}
table {{ width: 100%; border-collapse: collapse; }} tr {{ break-inside: avoid; }}
th, td {{ border: 1px solid #c8ced4; padding: 2px 4px; text-align: left;
  vertical-align: top; }}
.matrix {{ font-size: 7.6pt; table-layout: fixed; }}
.matrix th:first-child {{ width: 22%; }} small {{ display: block; font-weight: normal;
  color: #56606a; }} h2 small {{ display: inline; }}
td.ok {{ background: #e7f0e9; }} td.gap, td.check {{ background: #f7f1dc; }}
td.fix {{ background: #e3edf5; }} td.no {{ background: #f3ddd3; font-weight: bold; }}
.list {{ font-size: 8.3pt; }} .plan th {{ width: 17%; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
.sub {{ color: #4a545e; font-size: 8.3pt; }}
.draft {{ border: 2px solid #b4532a; padding: 3px 6px; font-weight: bold; }}
svg {{ width: 100%; height: auto; }} svg text {{ font-size: 9px; fill: #1c2228; }}
section {{ break-inside: avoid; }}
* {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
</style></head><body>
<h1>Weather station network: data health</h1>
{banner}<p>{summary}</p>
<h2>What can go into the climate summary?</h2>
<p>{utc_note}<b>Use</b>: no problem found. <b>Use, n% out</b>: use after removing flagged
periods (n% of the time). <b>Fix first</b>: apply the method in flags.csv.
<b>Leave out</b>: {limit:.0%} or more of the period is excluded. † differs steadily from
other stations; cause unverified, so report it separately. Totals such as rainfall are
incomplete wherever periods are removed.</p>
<table class="matrix"><tr><th>Station</th>{heads}</tr>{table}</table>
<section><p class="sub">When problems occurred. Brown: exclude. Blue: correct. Full
height: whole station; half height: individual sensors. Short periods are widened.
Unmarked means no exclude or correct entry. Flagged-but-kept readings are retained.</p>
{timeline(names, flags, span)}</section>
<section><h2>Most important problems</h2>
<table class="list"><tr><th>Station</th><th>Problem</th><th>Why it matters</th>
<th>Action</th><th>How firm?</th></tr>{problem_rows}</table>
<p class="sub">Listed by amount of affected time; corrections after exclusions.
{f"{more} more problem group(s) are in flags.csv." if more else ""}
“Holds with stricter and looser settings” tests the rules, not the cause.
“Keep” entries are retained: some are likely real weather, others are unverified
differences; each note says which.</p></section>
<section>{visit}</section>
<section><h2>What we are not sure about</h2>
<ul>{"".join(f"<li>{escape(t)}</li>" for t in doubts)}</ul>
<p class="sub">{reviewer} Confidential: contains company station information.</p>
</section></body></html>
"""


def make_report(folder, flags_path=Path("flags.csv"),
                validated=Path("validation_output/flags_validated.csv"),
                review_path=Path("review_decisions.json"), out=Path("report.html")):
    target = out.resolve()
    if folder.resolve() in target.parents:
        raise PackError("the report must be written outside the data folder")
    stations, flags, steps, span = load_inputs(folder, flags_path, validated)
    review = load_review(review_path, stations)
    flags = mark_rejected(flags, review)
    out.write_text(build_html(stations, flags, steps, span, review), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        make_report(args.folder)
    except PackError as error:
        sys.exit(f"Failed: {error}.")
    except json.JSONDecodeError as error:
        sys.exit(f"Failed: review_decisions.json is not valid JSON (line {error.lineno}).")
    except Exception as error:
        sys.exit(f"Failed: {type(error).__name__} while building the report.")
    print("Wrote report.html (confidential). Print it and check it fits on 2 A4 pages.")


if __name__ == "__main__":
    main()
