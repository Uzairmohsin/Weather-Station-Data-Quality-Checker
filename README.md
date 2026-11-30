Uzair Shaikh
uzairmohsinsk@gmail.com
## Video: https://drive.google.com/file/d/1lDRTSsJ10IMECYYICXsawawunV5MPSOd/view?usp=sharing
Run: python checker.py ridgeline_data_pack

# Ridgeline weather data quality checker

## Objective
Produce explainable quality flags for a weather-station network, so a coordinator can
decide which data to use in a climate summary and what to inspect on site.

## Install (Windows PowerShell, from this folder; Python 3.11 or later suggested)
    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Put your private copy of the data in `ridgeline_data_pack\`.

## Run
One command: checker, then validation, then report. It compares SHA-256 hashes of every
data file before and after.

    .\.venv\Scripts\python.exe run_all.py ridgeline_data_pack

Options: `--test`, `--config my_thresholds.json`, `--time-basis utc`.
The checker alone (writes flags.csv in the current folder):

    .\.venv\Scripts\python.exe checker.py ridgeline_data_pack

## Project structure
| Path | Purpose |
|---|---|
| `checker.py` | creates flags.csv |
| `validate_flags.py` | narrow raw-file re-checks, threshold sensitivity, plots |
| `make_report.py` | creates report.html from flags.csv, validation and your review |
| `run_all.py`, `check_submission.py` | one-command run; pre-submission checks |
| `explore_data.py` | optional exploratory analysis (timestamps as recorded) |
| `checks/` | loading, sensor, solar, GPS, clock, pipeline and decision rules |
| `tests/` | synthetic-data tests |

See SUBMISSION.md for the full tree and submission steps.

## Report and human review
The report is marked DRAFT until `review_decisions.json` names a reviewer. Without your
choice, it proposes a visit using ordered rules over flags with an exclude or correct
action: (1) number of sensors (or station-wide systems) with a visit-addressable
problem in the last 48 hours of data, (2) those with unrepairable data, (3) sensor-days
lost. Location-record flags and flags contradicted by the raw re-check do not count.
Ties and no-evidence cases give no recommendation. These rules are a prioritisation
assumption, not a measure of station health: they ignore travel, repair feasibility and
how much the coordinator values each sensor. Your choice may differ; the report says so.
A channel is shown as "Leave out" when 50% or more of the period is excluded.

## Expected input
- A station table with `station_id, lat, lon, elevation_m` (`name`,
  `logger_interval_min` used if present).
- One CSV per station (station ID in the file name) with `timestamp_utc, temp_c,
  rh_pct, pressure_hpa, wind_kmh, wind_dir_deg, rain_mm, ghi_wm2`.
- One `.nmea` file per station. Logger-clock checks need a `YYYY-MM-DD HH:MM:SS`
  stamp on the same line as the RMC/GGA sentence.
- Optional `.md`/`.txt` maintenance notes.

## Output: flags.csv
Columns: `station_id, channel, start_utc, end_utc, issue, action, note`.
Times use `YYYY-MM-DD HH:MM`, inclusive of both ends.

**Time convention.** The official PDF was not available while this was built, so this is
a project decision to check against it. By default `start_utc`/`end_utc` are the
`timestamp_utc` values as written in the CSV, so every flag can be traced to rows
without first trusting a correction. Where a logger clock was wrong, those values are
not true UTC: the note says so and gives the true UTC span. After a clock is set back, a
logger time can occur twice; the flag means the rows before the reset in file order.
`--time-basis utc` instead puts corrected UTC in the two columns and the logger span in
the note. Rows with no supportable true time (uncertain windows, GPS record flags, an
uncorrected clock) keep logger times in both modes.

- `exclude`: do not use the data (for `metadata`, do not trust the location/GPS record).
- `correct`: apply exactly the method in the note.
- `keep`: retained. Some are *unverified* (for example a persistent difference from
  peers); read the note.

If rows overlap, `exclude` takes precedence over `correct` and `keep`. Apply a clock
correction before using value intervals, and apply each value correction once.

## Processing order
1. Read files, set aside byte-identical rows.
2. Test the logger clock against GPS; correct in memory only with a steady offset AND
   independent support (CSV time jump or solar timing). Data files are never edited.
3. Run sensor and cross-station checks on that timeline.
4. Apply decision rules. Unjustified candidates go to the `--review` file.

## Checks and actions
| Check | Action when flagged |
|---|---|
| Identical repeated rows | correct: keep one copy |
| Missing timestamps or values | exclude; no interpolation |
| Logger clock offset (GPS, CSV jumps, solar) | correct if supported, else exclude |
| Outside broad physical limits | exclude; RH just above 100 may be set to 100 |
| Stuck values | exclude (weak cases: review) |
| Spikes | exclude if isolated; keep if peers or related channels also changed |
| Level change against peers, ongoing or temporary | temp_c, pressure_hpa: correct if steady inside and outside; otherwise exclude. Others: exclude |
| Gradual drift | exclude |
| Whole-period difference from peers | keep, marked unverified |
| Stuck-high humidity, long calm while peers are windy | exclude |
| Rain gauge | exclude after at least two complete misses; dry-air rain |
| Solar: night light, daytime zero | exclude |
| Solar above clear-sky estimate | keep if shared by 3+ stations, else review |
| Solar timing unlike peers, unresolved by GPS | exclude `ghi_wm2` after 3+ days |
| GPS position mismatch, frequent bad sentences | exclude `metadata` |
| Network-wide rapid change | keep |

## Methodology notes
Methods are interpretable: rolling median and median absolute deviation, run lengths,
leave-one-out station medians, a one- or two-boundary level-shift fit on daily
differences, a median-of-slopes drift estimate, NOAA solar position with a Haurwitz
clear-sky estimate, and NMEA checksum and position tests. No machine learning is used.

Pressure is reduced to sea level using the network median temperature. Temperature uses
a 6.5 C/km lapse rate and dew point 2 C/km. These are approximations.

## Thresholds
All are in `CONFIG` (`checks/data_quality.py`); override with `--config file.json`.
They are engineering starting points, **not sensor datasheet values**, and have not
been calibrated against labelled faults.

| Setting | Reason |
|---|---|
| Wide `limits` | catch impossible values without judging extreme weather |
| `stuck_hours` | longer than normal repeats for each channel; longer for slow or calm cases |
| 13-sample window, `spike_k` 6, `spike_floor` | robust to outliers; floors ignore sensor noise |
| `residual` | smallest difference from peers considered worth investigating |
| `step_max_scatter` | only correct when both sides of a step are steady |
| GPS 60 s, 5 lines, 60 s scatter | ignore latency and isolated bad fixes |
| Solar correlation 0.9, 45 min, relative to peers | cancel shared cloud effects |
| GPS 250 m / 50 m altitude | well beyond ordinary good-fix error |
| `gps_bad_fraction` 0.2 | occasional corrupt or void sentences are not a station fault |
| `rh_clip_tolerance` 3 | assumed saturation tolerance; confirm with the sensor datasheet |
| Two complete rain misses | one miss can be patchy rain |

## Testing
    .\.venv\Scripts\python.exe -m pytest -q tests

Tests use synthetic data only and take several minutes. They show behaviour on planted
cases; they do **not** measure accuracy on real stations. `requirements.txt` keeps
pytest below version 10. `validate_flags.py` re-checks some claims from raw files, tests
0.75x and 1.25x thresholds and plots flags. "confirmed" verifies a narrow numerical
claim, not the cause. On clock-corrected stations, only clock rows are re-checked
automatically; the others are marked manual.

## Assumptions and limitations
- Timestamps without a time-zone offset are UTC.
- One station's data is in one CSV; stations share a similar sampling interval.
- GPS clock comparison assumes the line stamp is the logger clock.
- A clock error shared by all stations cannot be found from peer comparison; gradual
  clock drift is not corrected.
- If a clock error is not corrected, that station's other flags may be side effects.
- Peer methods need at least 3 other stations. With fewer, cross-station checks are
  skipped, and "no problem found" means much less. Shared faults can be missed.
- The side of a level change farther from peers is assumed faulty. A real site change
  looks the same.
- Only one level change or one temporary episode per measure is modelled. Boundaries of
  temporary episodes shorter than 3 days, or small changes, may be missed.
- Correction boundaries are estimates and should be checked on the plot.
- A station with little rain or few events may hide a gauge fault.
- Maintenance notes are linked only by ISO dates near flag boundaries.
- Thresholds have not been calibrated against labelled faults.
- Level-change detection can give false alarms. In a simulation of 300 fault-free
  42-day series per setting, with correlated daily noise, it flagged up to 3.3% (up to
  1.3% looked correctable). Real station differences may behave worse. With many
  station-and-sensor combinations, check every level-change flag on its plot.

## Not completed
- Detection of nearly frozen sensors that still jitter.
- GPS speed/course checks; automatic interpretation of maintenance-note text.
- Terrain or shading models for wind and solar differences.

## Requirements to confirm against the official PDF (not available during development)
Time basis for flags; definitions of the three actions; exact DECISIONS.md wording and
the hand-calculation inputs; report rules; AI log format; video rules; whether
flags.csv, report.html and logs may be put on GitHub, and how to submit.

## Confidentiality
The data pack and everything derived from it are company information. `.gitignore`
excludes data and private outputs but leaves `flags.csv`, `report.html` and `ai_logs/`
available to commit **only if the company permits it**. Check `git ls-files` before
every push. Ignore rules do not remove files already tracked.
