"""Local exploratory analysis of a weather-station data pack.

    python explore_data.py ridgeline_data_pack [--out eda_output]

Everything under the output folder is CONFIDENTIAL except SHAREABLE_summary.txt,
which holds counts and masked line formats only (review it before sharing).
Results are CANDIDATES for investigation. Final flags come from checker.py.
This tool analyses timestamps AS RECORDED (no clock correction).
"""
import argparse
import json
import random
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from checks.data_quality import CHANNELS, CONFIG, PackError, prepare
from checks.gps_checks import gps_offset_seconds, line_shape, parse_nmea_line
from checks.notes import maintenance_lines
from checks.pipeline import analyse
from checks.sensor_checks import peer_median
from checks.solar_checks import clear_sky, solar_elevation


def make_plots(out, data, wide, residuals, gps, found, stations, cfg):
    folder = out / "plots"
    folder.mkdir(exist_ok=True)
    for sid, (frame, _) in data.items():
        safe = re.sub(r"[^\w-]", "_", sid)
        figure, axes = plt.subplots(len(CHANNELS), 1, figsize=(14, 15), sharex=True)
        for axis, name in zip(axes, CHANNELS):
            if name not in ("wind_dir_deg", "rain_mm"):
                raw = pd.DataFrame({s: f[name] for s, (f, _) in data.items()})
                peers = peer_median(raw, sid, cfg["min_peers"])
                axis.plot(peers.index, peers, color="0.65", lw=0.7,
                          label="other-station median (unadjusted)")
            style = "." if name == "wind_dir_deg" else "-"
            axis.plot(frame.index, frame[name], style, lw=0.8, ms=1, color="#14507a",
                      label="station")
            for item in found:
                if item["station_id"] == sid and item["channel"] == name \
                        and item["strength"] != "weak" \
                        and pd.notna(item["start_utc"]) \
                        and item["end_utc"] - item["start_utc"] < pd.Timedelta(days=10):
                    axis.axvspan(item["start_utc"],
                                 item["end_utc"] + pd.Timedelta("10min"),
                                 color="#d95f02", alpha=0.2, lw=0)
            axis.set_ylabel(name)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title(f"{sid} (CONFIDENTIAL). Orange: candidate intervals under "
                          "10 days, excluding weak ones")
        figure.tight_layout()
        figure.savefig(folder / f"{safe}_series.png", dpi=110)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(14, 4))
        grid = frame["ghi_wm2"].groupby(
            [frame.index.normalize(), frame.index.hour + frame.index.minute / 60]
        ).first().unstack(0)
        mesh = axis.pcolormesh(grid.columns, grid.index, grid.values, shading="nearest")
        meta = stations[sid]["meta"]
        elevation = solar_elevation(frame.index, float(meta["lat"]), float(meta["lon"]))
        days = elevation.groupby(
            (frame.index + pd.Timedelta(hours=float(meta["lon"]) / 15)).normalize())
        full_day = pd.Timedelta(days=1) / data[sid][1]["step"]
        noon = days.idxmax()[days.count() >= 0.8 * full_day]
        axis.plot(noon.index, noon.dt.hour + noon.dt.minute / 60, "r.", ms=3,
                  label="calculated highest sun")
        axis.set(ylabel="UTC hour", title=f"{sid} solar irradiance by day and time")
        axis.legend(loc="upper right")
        figure.colorbar(mesh, ax=axis, label="W/m2")
        figure.tight_layout()
        figure.savefig(folder / f"{safe}_solar.png", dpi=110)
        plt.close(figure)

    measures = list(cfg["residual"])
    figure, axes = plt.subplots(len(measures), 1, figsize=(14, 18), sharex=True)
    for axis, name in zip(axes, measures):
        for number, (sid, table) in enumerate(residuals.items()):
            axis.plot(table.index, table[name], label=sid, lw=1,
                      ls="-" if number < 10 else "--")
        axis.axhline(0, color="black", lw=0.6)
        axis.set_ylabel(name)
    axes[0].legend(ncol=8, fontsize=8)
    axes[0].set_title("Daily difference from other stations (wind speed and solar: "
                      "log ratio)")
    figure.tight_layout()
    figure.savefig(folder / "network_daily_residuals.png", dpi=100)
    plt.close(figure)

    for sid, table in gps.items():
        usable = table[table["problem"].isin(["", "weak_fix"])]
        if usable.empty:
            continue
        figure, axis = plt.subplots(figsize=(6, 6))
        points = axis.scatter(usable["east_m"], usable["north_m"], c=usable["line"], s=8)
        axis.plot(0, 0, "r+", ms=14, label="metadata position")
        axis.set(xlabel="metres east", ylabel="metres north", title=f"{sid} GPS fixes")
        axis.legend()
        figure.colorbar(points, ax=axis, label="file line")
        figure.tight_layout()
        figure.savefig(folder / f"{re.sub(r'[^A-Za-z0-9_-]', '_', sid)}_gps.png", dpi=110)
        plt.close(figure)


def write_local_report(out, found, notes, weather, aliases):
    lines = ["# CONFIDENTIAL local exploration report",
             "All items are candidates to investigate, not confirmed faults.", "",
             "Anonymous labels in the shareable summary: "
             + ", ".join(f"{a} = {s}" for s, a in aliases.items()), "",
             "## Multi-station weather changes (consider retaining)"]
    lines += [f"- {s} to {e}: up to {n} stations in one hour" for s, e, n, _ in weather]
    rank = {"strong": 0, "moderate": 1, "weak": 2}
    for sid in aliases:
        lines += ["", f"## Station {sid}", "", "### Maintenance note lines naming it"]
        lines += [f"- {t}" for t in notes[sid]] or ["- none matched; read the notes fully"]
        items = sorted((f for f in found if f["station_id"] == sid),
                       key=lambda f: (rank[f["strength"]], str(f["start_utc"])))
        lines += ["", f"### Candidates ({len(items)})"]
        lines += [f"- [{f['strength']}] {f['channel']} {f['start_utc']} to "
                  f"{f['end_utc']} **{f['check']}**: {f['evidence']} {f['context']}"
                  for f in items]
    (out / "LOCAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_shareable(out, found, shapes, gps, aliases, data):
    """Counts and masked formats only. No IDs, times, values, positions or notes."""
    lines = ["Anonymized summary. Review before sharing. Station labels are random.",
             f"stations analysed={len(data)}", "", "candidate counts "
             "(station | channel | check | strength | intervals)"]
    counts = Counter((aliases[f["station_id"]], f["channel"], f["check"], f["strength"])
                     for f in found)
    lines += [" | ".join(map(str, (*key, n))) for key, n in sorted(counts.items())]
    types = Counter(t for table in gps.values() for t in table["type"].dropna()
                    if t in ("RMC", "GGA", "GLL", "GSA", "GSV", "VTG", "ZDA"))
    with_time = sum(int(t["logger_time"].notna().sum()) for t in gps.values())
    with_offset = sum(int(t["offset_s"].notna().sum()) for t in gps.values())
    lines += ["", f"gps sentence types={dict(types)}",
              f"gps lines with logger-style timestamp={with_time}",
              f"gps lines where clock offset was computable={with_offset}",
              "most common masked NMEA line formats:"]
    lines += [f"  {n} x {shape}" for shape, n in shapes.most_common(6)]
    (out / "SHAREABLE_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(folder, out, cfg=CONFIG, plots=True):
    if out.resolve() == folder.resolve() or folder.resolve() in out.resolve().parents:
        raise PackError("output folder must be outside the data folder")
    out.mkdir(parents=True, exist_ok=True)
    result = analyse(folder, cfg, correct_clock=False)
    stations, data, found = result.stations, result.data, result.found
    inventory, descriptive = [], []
    for sid, (frame, facts) in data.items():
        step, span = facts["step"], result.span
        inventory.append({
            "station_id": sid, "rows": facts["rows"],
            "unique_grid_records": int(frame[CHANNELS].notna().any(axis=1).sum()),
            "expected_records": int((span[1] - span[0]) / step) + 1,
            "exact_duplicates": facts["exact_duplicates"],
            "conflicting_timestamps": len(facts["conflict_times"]),
            "bad_timestamps": facts["bad_timestamps"],
            "first": frame.index[0], "last": frame.index[-1]})
        described = frame[CHANNELS].describe(percentiles=[.01, .25, .5, .75, .99]).T
        descriptive.append(described.rename_axis("channel").reset_index()
                           .assign(station_id=sid))
    shuffled = random.sample(list(stations), len(stations))
    labels = {sid: f"S{n}" for n, sid in enumerate(shuffled, 1)}
    aliases = {sid: labels[sid] for sid in stations}
    pd.DataFrame(inventory).to_csv(out / "inventory.csv", index=False)
    pd.concat(descriptive).to_csv(out / "descriptive_stats.csv", index=False)
    pd.DataFrame(result.persistent).to_csv(out / "offsets_and_drift.csv", index=False)
    columns = ["station_id", "channel", "start_utc", "end_utc", "check", "strength",
               "evidence", "context"]
    pd.DataFrame(found, columns=columns).to_csv(
        out / "candidates.csv", index=False, date_format="%Y-%m-%d %H:%M")
    if result.residuals:
        pd.concat(result.residuals, names=["station_id", "day"]).to_csv(
            out / "daily_residuals.csv")
    if result.gps:
        pd.concat(result.gps, names=["station_id", "row"]).to_csv(out / "gps_parsed.csv")
    write_local_report(out, found, maintenance_lines(folder, stations),
                       result.weather, aliases)
    write_shareable(out, found, result.shapes, result.gps, aliases, data)
    if plots and result.residuals:
        make_plots(out, data, result.wide, result.residuals, result.gps, found,
                   stations, cfg)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("eda_output"))
    parser.add_argument("--config", type=Path, help="JSON file overriding thresholds")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--debug", action="store_true",
                        help="full traceback (may contain confidential data)")
    args = parser.parse_args()
    if not args.folder.is_dir():
        sys.exit("Data folder not found. Extract any ZIP first.")
    try:
        cfg = json.loads(json.dumps(CONFIG))
        if args.config:
            for key, value in json.loads(args.config.read_text("utf-8")).items():
                if key not in cfg:
                    raise PackError("unknown config key")
                if isinstance(value, dict):
                    cfg[key].update(value)
                else:
                    cfg[key] = value
        print("Analysing locally...")
        found = run(args.folder, args.out, cfg, not args.no_plots)
    except PackError as error:
        sys.exit(f"Failed: {error}.")
    except Exception as error:
        if args.debug:
            raise
        place = traceback.extract_tb(error.__traceback__)
        own = [f for f in place if f.filename == __file__][-1]
        sys.exit(f"Failed: {type(error).__name__} in {own.name}() line {own.lineno}. "
                 "This message is safe to share; use --debug to see details locally.")
    print(f"Done. {len(found)} candidate intervals. Open "
          f"{args.out / 'LOCAL_REPORT.md'} (confidential).")


if __name__ == "__main__":
    main()
