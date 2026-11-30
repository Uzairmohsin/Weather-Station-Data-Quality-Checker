"""Local validation of checker.py results.

    python validate_flags.py ridgeline_data_pack [--out validation_output]

1. Re-checks selected flag claims straight from the raw files (separate code).
2. Re-runs with thresholds 25% lower and higher to find fragile flags.
3. Plots each exclude/correct flag for manual inspection.
VALIDATION.md and plots are CONFIDENTIAL. SHAREABLE_validation.txt holds
anonymized counts and rounded statistics, with no IDs, dates, readings or
coordinates. Review it before sharing.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from checker import build_flags, load_config
from checks.data_quality import CHANNELS, PackError, parse_utc
from checks.sensor_checks import peer_median


def scaled(cfg, factor):
    new = json.loads(json.dumps(cfg))
    for key in ("residual", "spike_floor", "stuck_hours", "step_max_scatter"):
        new[key] = {k: v * factor for k, v in new[key].items()}
    for key in ("spike_k", "clock_min_lag_min", "rain_event_mm",
                "calm_exclude_hours"):
        new[key] *= factor
    return new


def reproduced(row, other):
    """Same station, channel and action over an overlapping time."""
    return bool(((other.station_id == row.station_id) & (other.channel == row.channel)
                 & (other.action == row.action) & (other.start_utc <= row.end_utc)
                 & (other.end_utc >= row.start_utc)).any())


# ---------------------------------------------------------------- raw re-checks
def read_raw(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    frame["when"] = parse_utc(frame["timestamp_utc"])
    return frame


def raw_gps_offsets(path):
    """Minimal separate reader: valid RMC lines with a leading logger timestamp."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        head, _, tail = line.partition("$")
        fields = tail.split("*")[0].split(",")
        if len(fields) < 10 or not fields[0].endswith("RMC") or fields[2] != "A":
            continue
        logger = pd.to_datetime(head.strip(" ,;\t"), errors="coerce")
        gps = pd.to_datetime(fields[9] + fields[1][:6], format="%d%m%y%H%M%S",
                             errors="coerce")
        if pd.notna(logger) and pd.notna(gps):
            out.append((logger, (logger - gps).total_seconds()))
    return out


def raw_check(row, raw, gps_path, cfg, others=()):
    """'confirmed', 'NOT CONFIRMED', or 'manual' where no simple re-check exists."""
    part = raw[(raw.when >= row.start_utc) & (raw.when <= row.end_utc)]
    verdict = lambda ok: "confirmed" if ok else "NOT CONFIRMED"
    if row.issue == "exact_duplicate_rows":
        return verdict(part.drop(columns="when").duplicated().any())
    if row.issue == "missing_timestamps":
        return verdict(part.empty)
    values = pd.to_numeric(part[row.channel], errors="coerce") \
        if row.channel in CHANNELS else None
    if row.issue == "outside_plausible_limits":
        low, high = cfg["limits"][row.channel]
        return verdict(((values < low) | (values > high)).any())
    if row.issue == "rh_slightly_above_100":
        return verdict((values > 100).any()
                       and values.max() <= 100 + cfg["rh_clip_tolerance"])
    if row.issue == "stuck_value":
        runs = values.groupby((values != values.shift()).cumsum()).size()
        return verdict(len(runs) and runs.max() > 1)
    if row.issue == "suspected_rain_gauge_failure":
        return verdict(values.sum() == 0)
    if row.issue == "isolated_spike":
        hour = pd.Timedelta("1h")
        near = raw[(raw.when >= row.start_utc - hour) & (raw.when <= row.end_utc + hour)]
        base = pd.to_numeric(near[row.channel], errors="coerce").median()
        floor = cfg["spike_floor"][row.channel]
        return verdict((values - base).abs().max() > floor)
    if row.issue == "calibration_step" and row.channel != "wind_dir_deg" and others:
        # Raw station-minus-peer difference; fixed elevation offsets cancel.
        def series(frame):
            clean = frame.dropna(subset=["when"]).drop_duplicates("when")
            return pd.to_numeric(clean.set_index("when")[row.channel], errors="coerce")
        difference = series(raw) - pd.DataFrame(
            {i: series(f) for i, f in enumerate(others)}).median(axis=1)
        inside = difference[row.start_utc:row.end_utc].median()
        outside = difference.drop(difference[row.start_utc:row.end_utc].index).median()
        stated = float(row.note.split("Subtract ")[1].split()[0])
        return verdict(abs((inside - outside) - stated) <= max(0.4, 0.2 * abs(stated)))
    if row.issue == "logger_clock_offset" and gps_path:
        stated = float(row.note.split("timestamp_utc minus ")[1].split()[0])
        found = [o for t, o in raw_gps_offsets(gps_path)
                 if row.start_utc <= t <= row.end_utc and abs(o) > 60]
        return verdict(len(found) >= 5 and abs(np.median(found) - stated) <= 120)
    return "manual"


# ---------------------------------------------------------------- outputs
def plot_flag(path, row, result, cfg):
    sid = row.station_id
    frame = result.data[sid][0]
    names = [row.channel] if row.channel in CHANNELS else ["temp_c", "ghi_wm2"]
    pad = pd.Timedelta("36h")
    raw = read_raw(result.stations[sid]["csv"]).dropna(subset=["when"])
    figure, axes = plt.subplots(len(names), 1, figsize=(12, 3.2 * len(names)),
                                sharex=True, squeeze=False)
    for axis, name in zip(axes[:, 0], names):
        own = raw[(raw.when >= row.start_utc - pad) & (raw.when <= row.end_utc + pad)]
        axis.plot(own.when, pd.to_numeric(own[name], errors="coerce"), ".", ms=2,
                  label="station, as recorded in CSV")
        wide = pd.DataFrame({s: f[name] for s, (f, _) in result.data.items()})
        if name != "wind_dir_deg" and wide.shape[1] > 1:
            peers = peer_median(wide, sid, cfg["min_peers"])[
                row.start_utc - pad:row.end_utc + pad]
            axis.plot(peers.index, peers, color="0.6", lw=0.8,
                      label="peer median (unadjusted, corrected clocks)")
        axis.axvspan(row.start_utc, row.end_utc + pd.Timedelta("10min"),
                     color="#d95f02", alpha=0.15)
        axis.set_ylabel(name)
    axes[0, 0].set_title(f"CONFIDENTIAL {sid}: {row.issue} -> {row.action}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def shareable(table, review, result, cfg, labels):
    lines = ["Anonymized validation summary. Review before sharing.",
             "No station IDs, dates, readings or coordinates. Labels are random.", ""]
    lines.append("[flags] station|channel|action|issue|rows|stable_in_both|raw_check")
    group = table.assign(s=table.station_id.map(labels))
    for key, part in group.groupby(["s", "channel", "action", "issue"]):
        checks = dict(Counter(part.raw_check))
        lines.append("|".join(map(str, (*key, len(part), int(part.stable.sum()),
                                        checks))))
    lines += ["", "[gps and clock]"]
    for sid in sorted(result.data, key=labels.get):
        label = labels[sid]
        gps = result.gps.get(sid)
        if gps is not None:
            problems = Counter(p for p in gps["problem"] if p)
            offsets = pd.to_numeric(gps["offset_s"]).dropna()
            lines.append(f"{label} lines={len(gps)} problems={dict(problems)} "
                         f"offsets_computed={len(offsets)} "
                         f"offsets_over_limit={int((offsets.abs() > cfg['gps_max_offset_s']).sum())}")
        for rep in result.clocks.get(sid, []):
            info = {"gps_lines": rep["lines"],
                    "offset_hours": round(rep["offset_s"] / 3600, 2),
                    "scatter_s": round(rep["scatter_s"]), "applied": rep["applied"]}
            for key in ("reason", "start_basis", "end_basis", "repeated_before",
                        "repeated_after"):
                if rep.get(key) not in (None, ""):
                    info[key] = rep[key]
            info["uncertain_windows"] = len(rep["uncertain"])
            lines.append(f"{label} episode {info}")
        for row in table[(table.station_id == sid)
                         & table.issue.str.startswith("logger_clock")].itertuples():
            if "Solar lag" in row.note:
                lines.append(f"{label} Solar lag" +
                             row.note.split("Solar lag")[1].split(").")[0] + ")")
        relative = result.relative_lags.get(sid, {})
        odd = sum(abs(v) >= cfg["clock_min_lag_min"] for v in relative.values())
        lines.append(f"{label} clear days compared={len(relative)} "
                     f"days unlike peers after any correction={odd}")

    lines += ["", "[humidity above 100] station: samples by overshoot"]
    for sid, (frame, _) in result.data.items():
        over = frame["rh_pct"].dropna() - 100
        over = over[over > 0]
        if len(over):
            bins = pd.cut(over, [0, 1, 3, 10, np.inf],
                          labels=["0-1", "1-3", "3-10", ">10"])
            lines.append(f"{labels[sid]}: {bins.value_counts(sort=False).to_dict()}")

    lines += ["", "[differences from peers] elevation-adjusted; wind speed and solar "
              "are log ratios"]
    for item in result.found:
        if item["check"].startswith(("persistent_offset", "step_change",
                                     "gradual_drift")):
            kind, measure = item["check"].split(":")
            row = next(p for p in result.persistent
                       if p["station_id"] == item["station_id"]
                       and p["measure"] == measure)
            text = (f"{labels[item['station_id']]}|{measure}|{kind}|"
                    f"median={row['median_residual']:.2f}")
            info = item.get("step_info")
            if info:
                text += (f"|reference={info['reference']:.2f}"
                         f"|affected={info['level']:.2f}"
                         f"|scatter_ref/affected={info['scatter'][0]:.2f}/"
                         f"{info['scatter'][1]:.2f}|days={info['days'][0]}/"
                         f"{info['days'][1]}|ends_within_data={not info['open_end']}"
                         f"|steady={info['steady']}")
            lines.append(text)

    lines += ["", "[rain] station: peer-wet events / captured / partial / none"]
    for sid, (frame, facts) in result.data.items():
        if len(result.data) < 3:
            break
        peers = peer_median(result.wide["rain_mm"], sid, cfg["min_peers"])
        wet = peers[peers > 0].index
        events, captured, partial, none = 0, 0, 0, 0
        gap = pd.Timedelta("3h")
        if len(wet):
            starts = wet[np.r_[True, np.diff(wet.values) > gap.to_timedelta64()]]
            ends = wet[np.r_[np.diff(wet.values) > gap.to_timedelta64(), True]]
            for a, b in zip(starts, ends):
                expected = peers[a:b].sum()
                local = frame["rain_mm"][a - pd.Timedelta("1h"):b + pd.Timedelta("1h")]
                if expected < cfg["rain_event_mm"] or local.notna().mean() <= 0.8:
                    continue
                events += 1
                total = local.sum()
                captured += total >= 0.2 * expected
                partial += 0 < total < 0.2 * expected
                none += total == 0
        lines.append(f"{labels[sid]}: {events} / {captured} / {partial} / {none}")

    lines += ["", "[shared bright sky] station: largest count of stations overlapping"]
    bright = [f for f in result.found if f["check"] == "above_clear_sky"]
    for sid in result.data:
        counts = [len({o["station_id"] for o in bright
                       if o["start_utc"] <= f["end_utc"]
                       and o["end_utc"] >= f["start_utc"]})
                  for f in bright if f["station_id"] == sid]
        if counts:
            lines.append(f"{labels[sid]}: intervals={len(counts)} max={max(counts)}")

    lines += ["", "[not flagged] station|check|reason|count"]
    held = Counter((labels[r["station_id"]], r["check"], r["not_flagged_because"])
                   for r in review)
    lines += ["|".join(map(str, (*key, n))) for key, n in sorted(held.items())]
    return "\n".join(lines) + "\n"


def validate(folder, out, cfg, plots=True):
    if folder.resolve() in (out.resolve(), *out.resolve().parents):
        raise PackError("output folder must be outside the data folder")
    out.mkdir(parents=True, exist_ok=True)

    def run(settings):
        table, review, result = build_flags(folder, settings)
        for column in ("start_utc", "end_utc"):
            table[column] = pd.to_datetime(table[column])
        return table, review, result

    table, review, result = run(cfg)
    variants = [run(scaled(cfg, factor))[0] for factor in (0.75, 1.25)]
    table["stable"] = [all(reproduced(r, v) for v in variants)
                       for r in table.itertuples()]
    raws = {s: read_raw(result.stations[s]["csv"]) for s in result.data}
    # Where a clock was corrected, an interval can match rows on both sides of the
    # reset, so only the clock evidence itself is re-checked automatically.
    corrected = {s for s, reports in result.clocks.items()
                 if any(r["applied"] for r in reports)}
    table["raw_check"] = [
        raw_check(r, raws[r.station_id], result.stations[r.station_id]["nmea"], cfg,
                  [f for s, f in raws.items() if s != r.station_id])
        if r.station_id in raws and (r.issue.startswith("logger_clock") or
                                     r.station_id not in corrected)
        else "manual" for r in table.itertuples()]
    if cfg["time_basis"] != "logger":
        table["raw_check"] = "manual"
    new_elsewhere = [int(sum(not reproduced(r, table) for r in v.itertuples()
                             if r.action != "keep")) for v in variants]
    ids = list(result.stations)
    shuffled = random.sample(ids, len(ids))
    labels = {sid: f"V{n}" for n, sid in enumerate(shuffled, 1)}
    text = shareable(table, review, result, cfg, labels)
    text += (f"\n[sensitivity] extra action rows only at 0.75x thresholds="
             f"{new_elsewhere[0]}, only at 1.25x={new_elsewhere[1]}\n")
    (out / "SHAREABLE_validation.txt").write_text(text, encoding="utf-8")

    report = ["# CONFIDENTIAL validation of flags", "",
              "Labels: " + ", ".join(f"{v}={k}" for k, v in labels.items()),
              "'confirmed' means only that the narrow raw-file re-check passed; "
              "it does not prove the cause or the action.", ""]
    number = 0
    if plots:
        (out / "plots").mkdir(exist_ok=True)
        for old in (out / "plots").glob("flag_*.png"):
            old.unlink()
    for index, row in enumerate(table.itertuples(), 1):
        report += [f"## {index}. {row.station_id} {row.channel} {row.action}: {row.issue}",
                   f"{row.start_utc} to {row.end_utc} | raw check: {row.raw_check} | "
                   f"stable: {row.stable}", "", row.note, ""]
        if plots and row.action != "keep" and row.station_id in result.data \
                and number < 150:
            number += 1
            plot_flag(out / "plots" / f"flag_{index:03d}.png", row, result, cfg)
            report += [f"![flag {index}](plots/flag_{index:03d}.png)", ""]
        report += ["- [ ] Reviewed: agree / change / unsure. Reason:", ""]
    (out / "VALIDATION.md").write_text("\n".join(report), encoding="utf-8")
    table.to_csv(out / "flags_validated.csv", index=False)
    pd.DataFrame(review).to_csv(out / "review_candidates.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("validation_output"))
    parser.add_argument("--config")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not args.folder.is_dir():
        sys.exit("Data folder not found.")
    try:
        print("Running three threshold settings; this can take a few minutes...")
        table = validate(args.folder, args.out, load_config(args.config),
                         not args.no_plots)
    except PackError as error:
        sys.exit(f"Failed: {error}.")
    except Exception as error:
        if args.debug:
            raise
        sys.exit(f"Failed: {type(error).__name__}. Re-run with --debug; remove "
                 "confidential details before sharing.")
    print(f"Done. {len(table)} flags; raw checks "
          f"{table.raw_check.value_counts().to_dict()}; "
          f"{int((~table.stable).sum())} threshold-sensitive rows.")


if __name__ == "__main__":
    main()
