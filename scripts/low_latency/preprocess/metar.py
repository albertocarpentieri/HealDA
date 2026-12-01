# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""METAR-class surface reports of WIS2 shards -> NCEP 187/287 level rows and per-cycle PrepBUFR tables.

Usage:
    python -m scripts.low_latency.preprocess.metar SHARD_DIR... --rows-dir ROWS \
        [--stations PREPBUFR.parquet] [--tag TAG] [--workers N]

Sources decoded: the us-noaa-synoptic WIGOS BUFR files (airport stations with an ICAO or FAA identifier, and WMO-numbered
stations) and the kr-kma weather/aviation/metar text bulletins. Station class by local identifier: [A-Z][A-Z0-9]{3} is an
airport (type 187 mass / 287 wind, cat 0, pob = station pressure in hPa, zob = station elevation); a purely numeric
identifier (WMO block and station) is SYNOP-like (181/281).

A text METAR carries no position. ``--stations`` names a PrepBUFR table (for example one written by noaa_conv_tables)
whose type 187 rows give each airport's latitude, longitude and elevation; without it the text bulletins are skipped,
and a station absent from it is dropped.

A row is dropped when a WMO SYNOP report of ROWS/levels_*.parquet (written by convert_shard) lies within 3 km and
30 min of it. Writes ROWS/metar_<tag>.parquet with the columns of the convert_shard rows.
"""

import glob
import re

import numpy as np
import pandas as pd

from scripts.low_latency.preprocess import (
    bufr_values,
    levels,
    metar_text,
    shards,
    tables,
)

ICAO_LIKE = re.compile(r"^[A-Z][A-Z0-9]{3}$")
COLS = [
    "sid",
    "t",
    "lat",
    "lon",
    "elev",
    "typ",
    "cat",
    "pob",
    "zob",
    "tob",
    "qob",
    "uob",
    "vob",
    "derived_p",
    "lm",
    "fam",
    "centre",
]
NAN = float("nan")
SYNOPTIC_PREFIX = "data/us-noaa-synoptic/data/"
KMA_FAMILY = "weather/aviation/metar"
EARTH_RADIUS_KM = 6371.0


def altimeter_to_station_pressure(qnh_pa, elev_m):
    """Invert the ICAO-standard altimeter setting (QNH) to station pressure."""
    return qnh_pa * (1.0 - 0.0065 * elev_m / 288.15) ** 5.2559


def metar_rows(rep, sid, typ_mass, typ_wind, fam, centre):
    """rep: dict with t, lat, lon, elev, lm, p (Pa or None), mslp, T, Td, RH, wdir, wspd (m/s)."""
    elev = rep.get("elev")
    p, derived = rep.get("p"), 0
    if (
        (p is None or not 30000 <= p <= 110000)
        and rep.get("mslp") is not None
        and elev is not None
    ):
        p = levels.station_pressure_from_mslp(rep["mslp"], elev, rep.get("T"))
        derived = 1 if p is not None else 0
    if p is None or not 30000 <= p <= 110000:
        return []
    base = {
        "sid": sid,
        "t": rep["t"],
        "lat": rep["lat"],
        "lon": rep["lon"],
        "elev": NAN if elev is None else elev,
        "cat": 0.0,
        "pob": p / 100.0,
        "zob": NAN if elev is None else elev,
        "tob": NAN,
        "qob": NAN,
        "uob": NAN,
        "vob": NAN,
        "derived_p": derived,
        "lm": rep["lm"],
        "fam": fam,
        "centre": centre,
    }
    out = []
    tk = rep.get("T")
    q = levels.specific_humidity(tk, rep.get("Td"), rep.get("RH"), p)
    out.append(
        dict(
            base,
            typ=typ_mass,
            tob=tk - 273.15 if tk is not None and 180 <= tk <= 340 else NAN,
            qob=q * 1e6 if q is not None else NAN,
        )
    )
    u, v = levels.uv(rep.get("wdir"), rep.get("wspd"))
    if u is not None:
        out.append(dict(base, typ=typ_wind, cat=6.0, zob=NAN, uob=u, vob=v))
    return out


# ---- us-noaa-synoptic BUFR ----------------------------------------------------------------------------------------------
_DECODER = None


def decode_synoptic(file):
    """One row per BUFR subset of a us-noaa-synoptic file, and the number of messages that failed to decode."""
    global _DECODER
    if _DECODER is None:
        from pybufrkit.decoder import Decoder

        _DECODER = Decoder()
    out, failed = [], 0
    for message in bufr_values.split_messages(shards.read_payload(file)):
        try:
            td = _DECODER.process(message).template_data.value
            for ds, vs in zip(
                td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets
            ):
                s = bufr_values._Subset(ds, vs)
                t = s.time()
                lat, lon = s.position()
                if t is None or lat is None:
                    continue
                wdir, wspd = s.wind()
                out.append(
                    dict(
                        key=file.key,
                        lm=file.arrival,
                        t=t,
                        lat=lat,
                        lon=lon % 360.0,
                        loc=bufr_values._text(s.first(1128)),
                        elev=s.num(7030),
                        elev_baro=s.num(7031),
                        p=s.num(10004),
                        mslp=s.num(10051),
                        T=s.num(12101),
                        Td=s.num(12103),
                        RH=s.num(13003),
                        wdir=wdir,
                        wspd=wspd,
                    )
                )
        except Exception:
            failed += 1
    return out, failed


def _none_if_nan(x):
    return None if x != x else x


def synoptic_rows(raw):
    """Level rows from the decode_synoptic rows (a DataFrame)."""
    raw = raw.copy()
    raw["loc"] = raw["loc"].fillna(
        raw["key"].str.extract(r"WIGOS_\d-\d+-\d+-([^_]+)_")[0]
    )
    # Drop observations stamped later than their arrival and repeated (station, time) reports.
    raw = (
        raw[raw["t"] <= raw["lm"] + 60].sort_values("lm").drop_duplicates(["loc", "t"])
    )
    rows = []
    for x in raw.itertuples(index=False):
        loc = x.loc
        if not isinstance(loc, str):
            continue
        if ICAO_LIKE.match(loc):
            typ_mass, typ_wind, fam = 187, 287, "us-noaa-synoptic:icao"
        elif loc.isdigit():
            typ_mass, typ_wind, fam = 181, 281, "us-noaa-synoptic:wmo"
        else:
            continue
        elev = x.elev if x.elev == x.elev else _none_if_nan(x.elev_baro)
        rep = dict(
            t=x.t,
            lat=x.lat,
            lon=x.lon,
            elev=elev,
            lm=x.lm,
            p=_none_if_nan(x.p),
            mslp=_none_if_nan(x.mslp),
            T=_none_if_nan(x.T),
            Td=_none_if_nan(x.Td),
            RH=_none_if_nan(x.RH),
            wdir=_none_if_nan(x.wdir),
            wspd=_none_if_nan(x.wspd),
        )
        rows += metar_rows(rep, loc, typ_mass, typ_wind, fam, "us-noaa-synoptic")
    return rows


# ---- kr-kma text bulletins ----------------------------------------------------------------------------------------------
def station_catalogue(prepbufr):
    """Latitude, longitude and elevation per airport identifier from the type 187 rows of a PrepBUFR table (DataFrame)."""
    airports = prepbufr[prepbufr["TYP"] == 187]
    return airports.groupby("SID").agg(
        lat=("YOB", "first"), lon=("XOB", "first"), elev=("ELV", "first")
    )


def observation_time(report, arrival):
    """A METAR gives day of month, hour and minute. The month is the one that puts the report between one day before
    and one hour after its arrival; None if neither the arrival's month nor the previous one does."""
    for months_back in (0, -1):
        first = arrival.replace(day=1) + pd.DateOffset(months=months_back)
        try:
            t = pd.Timestamp(
                year=first.year,
                month=first.month,
                day=report["day"],
                hour=report["hour"],
                minute=report["minute"],
            )
        except ValueError:
            continue
        if -3600 <= (arrival - t).total_seconds() <= 86400:
            return t
    return None


def kma_rows(files, stations):
    rows, reports, missing = [], 0, set()
    for file in files:
        text = shards.read_payload(file).decode("latin1")
        arrival = shards.arrival_time(file)
        for report in metar_text.parse_bulletin(text):
            reports += 1
            t = observation_time(report, arrival)
            if t is None:
                continue
            if report["icao"] not in stations.index:
                missing.add(report["icao"])
                continue
            station = stations.loc[report["icao"]]
            elev = float(station.elev)
            p = (
                altimeter_to_station_pressure(report["qnh"], elev)
                if report["qnh"]
                else None
            )
            rep = dict(
                t=(t - shards.EPOCH).total_seconds(),
                lat=float(station.lat),
                lon=float(station.lon) % 360,
                elev=elev,
                lm=file.arrival,
                p=p,
                mslp=None,
                T=report["T"],
                Td=report["Td"],
                RH=None,
                wdir=report["wdir"],
                wspd=report["wspd"],
            )
            rows += metar_rows(rep, report["icao"], 187, 287, "kr-kma:metar", "kr-kma")
    print(
        f"kr-kma: {reports} reports, {len(rows)} rows, stations missing from the catalogue: {sorted(missing)}",
        flush=True,
    )
    return rows


# ---- duplicates of WMO SYNOP reports ------------------------------------------------------------------------------------
def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return (
        np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        * EARTH_RADIUS_KM
    )


def drop_synop_duplicates(lv, synop_levels):
    """Rows of ``lv`` without those whose station has a type 181 station of ``synop_levels`` within 3 km reporting within
    30 min."""
    ex = synop_levels[
        (synop_levels["typ"] == 181) & (synop_levels["t"] >= lv["t"].min() - 3600)
    ]
    ex = ex.drop_duplicates(["sid", "t"])
    synop = ex.drop_duplicates("sid")[["sid", "lat", "lon"]].reset_index(drop=True)
    new = (
        lv[lv["typ"].isin([181, 187])]
        .drop_duplicates("sid")[["sid", "lat", "lon"]]
        .reset_index(drop=True)
    )
    a, b = (
        _xyz(new["lat"].values, new["lon"].values),
        _xyz(synop["lat"].values, synop["lon"].values),
    )
    pairs = []
    for i in range(len(new)):
        distance = np.linalg.norm(b - a[i], axis=1)
        for j in np.where(distance <= 3.0)[0]:
            pairs.append((new["sid"][i], synop["sid"][j]))
    pairs = pd.DataFrame(pairs, columns=["new_sid", "synop_sid"])
    twins = ex[["sid", "t"]].rename(columns={"sid": "synop_sid", "t": "t_ex"})
    m = (
        lv.reset_index()
        .merge(pairs, left_on="sid", right_on="new_sid")
        .merge(twins, on="synop_sid")
    )
    m = m[(m["t"] - m["t_ex"]).abs() <= 1800]
    duplicate_keys = set(zip(m["sid"], m["t"]))
    is_duplicate = np.array(
        [(s, t) in duplicate_keys for s, t in zip(lv["sid"], lv["t"])], dtype=bool
    )
    print(
        f"{len(pairs)} station pairs within 3 km; {is_duplicate.sum()} of {len(lv)} rows duplicate a WMO SYNOP report",
        flush=True,
    )
    return lv[~is_duplicate].reset_index(drop=True)


# ---- tables -------------------------------------------------------------------------------------------------------------
def load_rows(rows_dir):
    return pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(f"{rows_dir}/metar_*.parquet"))],
        ignore_index=True,
    )


def _epoch(ts):
    if isinstance(ts, (int, float, np.integer, np.floating)):
        return float(ts)
    return (pd.Timestamp(ts).tz_localize(None) - shards.EPOCH).total_seconds()


def tables_at(cutoff, cycles, rows):
    """{cycle Timestamp: pyarrow.Table} (PrepBUFR schema) of the 187/287 rows that had reached the cache by ``cutoff``
    (Timestamp or epoch seconds). ``rows`` is the DataFrame of load_rows. Append to a WIS2 table with pa.concat_tables."""
    rows = rows[rows["typ"].isin([187, 287]) & (rows["lm"] <= _epoch(cutoff))]
    cycles = [pd.Timestamp(c) for c in cycles]
    return tables.prepbufr_tables(rows.reset_index(drop=True), cycles=cycles)


def main():
    parser = shards.decoder_arguments(__doc__.split("\n")[0])
    parser.add_argument(
        "--stations",
        help="parquet PrepBUFR table giving the airport positions for text bulletins",
    )
    args = shards.parse_decoder_arguments(parser)
    files = shards.read_index(args.shard_dirs)

    synoptic = [f for f in files if f.key.startswith(SYNOPTIC_PREFIX)]
    raw, failed = [], 0
    for file_rows, file_failed in shards.decode_parallel(
        decode_synoptic, synoptic, args.workers
    ):
        raw += file_rows
        failed += file_failed
    rows = synoptic_rows(pd.DataFrame(raw)) if raw else []
    print(
        f"us-noaa-synoptic: {len(synoptic)} files, {len(raw)} subsets, {failed} failed messages, {len(rows)} rows",
        flush=True,
    )

    if args.stations:
        stations = station_catalogue(
            pd.read_parquet(args.stations, columns=["SID", "TYP", "XOB", "YOB", "ELV"])
        )
        kma = [
            f
            for f in files
            if shards.centre(f.key) == "kr-kma" and shards.family(f.key) == KMA_FAMILY
        ]
        rows += kma_rows(kma, stations)

    lv = pd.DataFrame(rows, columns=COLS)
    lv["lon"] = lv["lon"] % 360
    synop_files = sorted(glob.glob(f"{args.rows_dir}/levels_*.parquet"))
    if synop_files and len(lv):
        lv = drop_synop_duplicates(
            lv, pd.concat([pd.read_parquet(f) for f in synop_files], ignore_index=True)
        )
    out = f"{args.rows_dir}/metar_{args.tag}.parquet"
    lv.to_parquet(out)
    print(f"{len(lv)} rows -> {out}", flush=True)
    if len(lv):
        print(lv.groupby(["fam", "typ"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
