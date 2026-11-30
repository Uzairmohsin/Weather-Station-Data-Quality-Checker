"""Solar position, irradiance checks and solar timing evidence."""
import numpy as np
import pandas as pd

from .data_quality import add, episodes


def solar_elevation(times, lat, lon):
    """Solar elevation in degrees (NOAA approximation), times in UTC."""
    hours = times.hour + times.minute / 60 + times.second / 3600
    year_angle = 2 * np.pi / 365.25 * (times.dayofyear - 1 + (hours - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(year_angle)
                    - 0.032077 * np.sin(year_angle)
                    - 0.014615 * np.cos(2 * year_angle)
                    - 0.040849 * np.sin(2 * year_angle))
    dec = (0.006918 - 0.399912 * np.cos(year_angle) + 0.070257 * np.sin(year_angle)
           - 0.006758 * np.cos(2 * year_angle) + 0.000907 * np.sin(2 * year_angle)
           - 0.002697 * np.cos(3 * year_angle) + 0.00148 * np.sin(3 * year_angle))
    hour_angle = np.radians((hours * 60 + eot + 4 * lon) / 4 - 180)
    latitude = np.radians(lat)
    sine = (np.sin(latitude) * np.sin(dec)
            + np.cos(latitude) * np.cos(dec) * np.cos(hour_angle))
    return pd.Series(np.degrees(np.arcsin(np.clip(sine, -1, 1))), index=times)


def clear_sky(elevation):
    """Haurwitz clear-sky global horizontal irradiance, W/m2."""
    cosine = np.sin(np.radians(elevation)).clip(lower=0)
    return (1098 * cosine * np.exp(-0.059 / cosine.replace(0, np.nan))).fillna(0)


def check_solar(sid, frame, step, elevation, found):
    ghi, clear = frame["ghi_wm2"], clear_sky(elevation)
    rules = [("light_at_night", (elevation < -6) & (ghi > 20), 1),
             ("above_clear_sky", (elevation > 10) & (ghi > clear * 1.2 + 50), 3)]
    for check, mask, minimum in rules:
        for start, end in episodes(frame.index[mask], step):
            if int((end - start) / step) + 1 >= minimum:
                add(found, sid, "ghi_wm2", start, end, check,
                    f"peak reading {ghi[start:end].max():.0f} W/m2; also consider "
                    "a clock or coordinate error")


def solar_day_lags(ghi, step, elevation, lon, cfg):
    """Per local solar day: shift (minutes) at which irradiance best fits the sun.

    Positive means timestamps look ahead of solar time. Only clear-enough days.
    """
    clear = clear_sky(elevation)
    max_lag = int(pd.Timedelta(hours=12) / step)
    shifts = np.arange(-max_lag, max_lag + 1)
    shifted = pd.DataFrame({k: ghi.shift(-k) for k in shifts})
    solar_day = (ghi.index + pd.Timedelta(hours=lon / 15)).normalize()
    lags = {}
    for day, index in pd.Series(ghi.index, index=ghi.index).groupby(solar_day):
        reference = clear[index.index]
        block = shifted.loc[index.index]
        enough = block.count() >= 0.8 * (pd.Timedelta(days=1) / step)
        if not enough.any() or reference.std() == 0:
            continue
        usable = block.loc[:, enough]
        scores = usable.loc[:, usable.std() > 0].corrwith(reference).dropna()
        if len(scores) and scores.max() >= cfg["clock_min_corr"]:
            lags[day] = (scores.idxmax() * step / pd.Timedelta(minutes=1),
                         scores.max(), index.index[0], index.index[-1])
    return lags


def relative_lags(all_lags, sid, min_peers):
    """A station's daily lag minus the median lag of other stations that day."""
    out = {}
    for day, value in all_lags[sid].items():
        peers = [lags[day][0] for other, lags in all_lags.items()
                 if other != sid and day in lags]
        if len(peers) >= min_peers:
            out[day] = value[0] - float(np.median(peers))
    return out


def check_solar_timing(all_lags, cfg, found):
    """Flag days unlike peers. A clock error shared by all stations is invisible here."""
    limit = cfg["clock_min_lag_min"]
    for sid, lags in all_lags.items():
        relative = relative_lags(all_lags, sid, cfg["min_peers"])
        odd = [d for d, r in relative.items()
               if abs(r) >= limit and abs(lags[d][0]) >= limit]
        for start, end in episodes(odd, pd.Timedelta(days=1)):
            days = [d for d in sorted(odd) if start <= d <= end]
            lag = float(np.median([relative[d] for d in days]))
            add(found, sid, "all", lags[days[0]][2], lags[days[-1]][3],
                "solar_timing_offset",
                f"solar timing {abs(lag):.0f} min "
                f"{'ahead of' if lag > 0 else 'behind'} other stations on "
                f"{len(days)} clear-enough day(s); day resolution only",
                "moderate" if len(days) > 1 else "weak")
            found[-1]["days"] = len(days)
