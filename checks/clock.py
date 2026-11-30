"""Logger clock errors: GPS evidence, boundaries from CSV jumps, and correction."""
import numpy as np
import pandas as pd

from .gps_checks import gps_offset_seconds, parse_nmea_line

AGREE_S = 120  # offsets closer than this belong to the same clock state


def trusted_offsets(path):
    """(logger_time, logger minus GPS seconds) for valid-fix lines, in file order."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        record = parse_nmea_line(line)
        if record["problem"] not in ("", "weak_fix"):
            continue
        offset = gps_offset_seconds(record)
        if offset is not None:
            out.append((record["logger_time"], offset))
    return out


def clock_episodes(offsets, cfg):
    """Runs of consecutive GPS lines that agree on a clock offset."""
    episodes, current, last_good, pending = [], None, None, 0
    for position, (when, offset) in enumerate(offsets):
        if abs(offset) <= cfg["gps_max_offset_s"]:
            if current:
                current["good_after"] = current["good_after"] or when
                pending += 1
                if pending > 2:
                    episodes.append(current)
                    current = None
            last_good = when
            continue
        if current and abs(offset - np.median(current["values"])) <= AGREE_S:
            current["values"].append(offset)
            current["last"], current["good_after"], pending = when, None, 0
        else:
            if current:
                episodes.append(current)
            current = {"first": when, "last": when, "values": [offset],
                       "good_before": last_good, "good_after": None}
            pending = 0
    if current:
        episodes.append(current)
    for item in episodes:
        values = np.array(item.pop("values"))
        item.update(lines=len(values), offset_s=float(np.median(values)),
                    scatter_s=float(np.median(np.abs(values - np.median(values)))))
    return episodes


def _repeated(times):
    return int(times.duplicated().sum())


def apply_clock(rows, episodes, step, cfg):
    """Correct file-ordered CSV rows. Returns (rows, one report per episode)."""
    rows = rows.copy()
    logger = rows["logger_utc"]
    jump = logger.diff()
    tolerance = max(step, pd.Timedelta(seconds=AGREE_S))
    reports = []
    for item in episodes:
        report = dict(item, applied=False, reason="", uncertain=[])
        reports.append(report)
        if item["lines"] < cfg["clock_min_gps_lines"]:
            report["reason"] = "too few agreeing GPS lines"
            continue
        if item["scatter_s"] > cfg["clock_max_scatter_s"]:
            report["reason"] = "offset is not steady"
            continue
        seconds, step_s = item["offset_s"], step.total_seconds()
        snapped = round(seconds / step_s) * step_s
        if abs(snapped - seconds) > AGREE_S or snapped == 0:
            snapped = round(seconds / 60) * 60
        shift = pd.Timedelta(seconds=snapped)
        report["applied_s"] = snapped

        def boundary(expected, earliest, latest):
            """The single CSV discontinuity of the expected size inside a window."""
            match = ((jump - expected).abs() <= tolerance) & \
                    ((jump - step).abs() > pd.Timedelta(0)) & \
                    (logger.shift() >= earliest - tolerance) & \
                    (logger <= latest + tolerance)
            found = np.flatnonzero(match.to_numpy())
            return int(found[0]) if len(found) == 1 else None

        # Start of the offset state.
        if item["good_before"] is None:
            first, start_basis = 0, "from first record (no earlier good GPS line)"
        else:
            first = boundary(step + shift, item["good_before"], item["first"])
            start_basis = "CSV time jump"
            if first is None:
                anchor = np.flatnonzero((logger >= item["good_before"]).to_numpy())
                anchor = int(anchor[0]) if len(anchor) else 0
                later = np.flatnonzero(((logger >= item["first"]) &
                                        (logger.index >= anchor)).to_numpy())
                if not len(later):
                    report["reason"] = "start cannot be located in the CSV"
                    continue
                first, start_basis = int(later[0]), "first offset GPS line"
                if first - 1 > anchor:
                    report["uncertain"].append((anchor + 1, first - 1))
        # End of the offset state.
        if item["good_after"] is None:
            last, end_basis = len(rows) - 1, "to last record (no later good GPS line)"
        else:
            after = boundary(step - shift, item["last"], item["good_after"])
            if after is not None:
                last, end_basis = after - 1, "CSV time jump"
            else:
                hits = np.flatnonzero(((logger <= item["last"]) &
                                       (logger.index >= first)).to_numpy())
                if not len(hits):
                    report["reason"] = "end cannot be located in the CSV"
                    continue
                last, end_basis = int(hits[-1]), "last offset GPS line"
                resume = np.flatnonzero(((logger >= item["good_after"]) &
                                         (logger.index > last)).to_numpy())
                if len(resume) and resume[0] - 1 > last:
                    report["uncertain"].append((last + 1, int(resume[0]) - 1))
        if last < first:
            report["reason"] = "no CSV rows in the offset window"
            continue
        trial = rows["timestamp_utc"].copy()
        trial.iloc[first:last + 1] = trial.iloc[first:last + 1] - shift
        before, after_count = _repeated(rows["timestamp_utc"]), _repeated(trial)
        report.update(rows=(first, last), start_basis=start_basis, end_basis=end_basis,
                      repeated_before=before, repeated_after=after_count,
                      logger_start=logger.iloc[first], logger_end=logger.iloc[last])
        if after_count > before:
            report["reason"] = "correction would create more repeated timestamps"
            continue
        rows["timestamp_utc"] = trial
        report["applied"] = True
    for report in reports:  # express uncertain row ranges as logger times
        report["uncertain"] = [(logger.iloc[a], logger.iloc[b])
                               for a, b in report["uncertain"]]
    return rows, reports
