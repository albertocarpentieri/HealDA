# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""METAR/SPECI reports from the NWS hourly cycle files -> NCEP 187/287 level rows and per-cycle PrepBUFR tables.

Usage:
    python -m scripts.low_latency.preprocess.metar_nws SNAPSHOT_DIR... --rows-dir ROWS --stations STATIONS.json.gz \
        [--tag TAG] [--workers N]

Input: snapshots of https://tgftp.nws.noaa.gov/data/observations/metar/cycles/HHZ.TXT stored by
scripts.low_latency.download.download_metar_nws (or archive_loop.sh) as
<dir>/<YYYYMMDD>/<HH>Z_<fetch YYYYMMDDTHHMMSS>.TXT.gz. A cycle file is a sequence of blocks

    2026/12/01 09:55
    KMCX 010955Z AUTO 00000KT 7SM CLR M02/M03 A3023 RMK AO2 T10181030

where the first line is the observation time as decoded by NWS and the report follows without the METAR/SPECI keyword.

Writes ROWS/nwsmetar_<tag>.parquet and ROWS/nwsmetar_<tag>_stats.json (counts, and the stations without metadata).
Rows (one per report and type; the columns of the convert_shard rows, plus lm_bound):
  typ 187  mass: pob = station pressure (hPa) from the altimeter setting and the station elevation, tob (C), qob (mg/kg)
           from the dew point at that pressure, zob = station elevation, cat 0
  typ 287  wind: uob, vob (m/s), pob as in the mass row, cat 6
  t = observation time (epoch s), lm = arrival time (epoch s) = fetch time of the first snapshot that contains the report.
  lm_bound = 1 where that snapshot is the first one stored for its hour file: the report may have arrived any time before
  it, so lm is only an upper bound. Otherwise the report arrived between the previous snapshot and lm.
  derived_p = 0 for pressure from the altimeter setting (as NCEP does for METAR), 1 for pressure from the SLP remark
  (used only when there is no altimeter group).

Station coordinates come from the aviationweather.gov station cache (see download_stations), which is downloaded to
the ``--stations`` path if that file does not exist; a report from a station that is not in the table is dropped.

tables_at(cutoff, cycles, rows) builds {cycle: pyarrow.Table} from the rows of load_rows(rows_dir). The files cover
nearly every METAR station of the NOAA dumps, including those of the WIS2 ``metar`` rows: use one of the two.
"""

import argparse
import glob
import gzip
import json
import math
import os
import re
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts.low_latency.preprocess import levels, shards, tables
from scripts.low_latency.preprocess.metar_text import KT

STATIONS_URL = "https://aviationweather.gov/data/cache/stations.cache.json.gz"
FAM, CENTRE = "nws:metar", "us-nws-tgftp"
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
    "lm_bound",
]
NAN = float("nan")
INHG = 33.8639  # hPa per inch of mercury
# Altimeter setting equation of the ICAO standard atmosphere: QNH = (p**N + K * elevation)**(1/N), hPa and m.
ALT_N = 0.190284
ALT_K = 1013.25**ALT_N * 0.0065 / 288.15

_SNAPSHOT = re.compile(r"(\d{2})Z_(\d{8}T\d{6})\.TXT\.gz$")
_STAMP = re.compile(r"^(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2})$")
_HEAD = re.compile(
    r"^(?:(?:METAR|SPECI)\s+)?(COR\s+)?([A-Z][A-Z0-9]{3})\s+(\d{2})(\d{2})(\d{2})Z?\s*(.*)$"
)
_WIND = re.compile(r"^(VRB|\d{3}|///)(\d{2,3}|//)(?:G(\d{2,3}))?(KT|MPS|KMH)$")
_TEMP = re.compile(r"^(M?\d{2})/(M?\d{2})?$")
_QNH = re.compile(r"^([AQ])(\d{4})$")
_TGROUP = re.compile(r"^T([01])(\d{3})(?:([01])(\d{3}))?$")
_SLP = re.compile(r"^SLP(\d{3})$")
_CORRECTION = re.compile(r"^(COR|CC[A-Z])$")
_TREND = {"RMK", "TEMPO", "BECMG", "NOSIG"}
_SPEED = {"KT": KT, "MPS": 1.0, "KMH": 1.0 / 3.6}


def download_stations(path):
    """Save the aviationweather.gov station cache (gzip JSON list with icaoId, lat, lon, elev in m)."""
    req = urllib.request.Request(
        STATIONS_URL, headers={"User-Agent": "metar-cycle-archiver/1.0"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read()
    with open(path, "wb") as f:
        f.write(body)


def load_stations(path):
    """{ICAO id: (lat, lon in 0..360, elevation m)}."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        entries = json.load(f)
    out = {}
    for e in entries:
        sid, lat, lon, elev = e.get("icaoId"), e.get("lat"), e.get("lon"), e.get("elev")
        if not sid or lat is None or lon is None or elev is None:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 360 and -500 <= elev <= 9000):
            continue
        out[sid] = (float(lat), float(lon) % 360.0, float(elev))
    return out


def station_pressure_from_altimeter(alt_hpa, elev_m):
    """Invert the altimeter setting equation: pressure (hPa) at the station elevation."""
    x = alt_hpa**ALT_N - ALT_K * elev_m
    return x ** (1.0 / ALT_N) if x > 0 else None


def _celsius(s):
    return -float(s[1:]) if s.startswith("M") else float(s)


def parse_report(text):
    """One report line -> dict, or None if it has no station/time group or is NIL.

    Keys: sid, day, hour, minute, auto, cor (0 original, 1 COR/CCA, 2 CCB, ...), wdir (deg, None for VRB), wspd, gust
    (m/s), vrb, T, Td (C), alt (altimeter setting hPa), slp (hPa).
    """
    m = _HEAD.match(text)
    if not m:
        return None
    tokens = m.group(6).split()
    if "NIL" in tokens[:3]:
        return None
    r = {
        "sid": m.group(2),
        "day": int(m.group(3)),
        "hour": int(m.group(4)),
        "minute": int(m.group(5)),
        "auto": False,
        "cor": 1 if m.group(1) else 0,
        "wdir": None,
        "wspd": None,
        "gust": None,
        "vrb": False,
        "T": None,
        "Td": None,
        "alt": None,
        "slp": None,
    }
    if r["day"] < 1 or r["day"] > 31 or r["hour"] > 23 or r["minute"] > 59:
        return None
    # Modifiers directly after the time group: AUTO, COR, and the Canadian CCA/CCB/... correction sequence.
    i = 0
    while i < len(tokens) and i < 3:
        if tokens[i] == "AUTO":
            r["auto"] = True
        elif _CORRECTION.match(tokens[i]):
            r["cor"] = max(
                r["cor"], 1 if tokens[i] == "COR" else ord(tokens[i][2]) - ord("A") + 1
            )
        else:
            break
        i += 1
    end = next((j for j in range(i, len(tokens)) if tokens[j] in _TREND), len(tokens))
    body = tokens[i:end]
    remarks = tokens[end + 1 :] if end < len(tokens) and tokens[end] == "RMK" else []
    t_seen = False
    for tok in body:
        if r["wspd"] is None and not t_seen:
            w = _WIND.match(tok)
            if w:
                if w.group(2) != "//" and w.group(1) != "///":
                    r["wspd"] = float(w.group(2)) * _SPEED[w.group(4)]
                    r["gust"] = (
                        float(w.group(3)) * _SPEED[w.group(4)] if w.group(3) else None
                    )
                    r["vrb"] = w.group(1) == "VRB"
                    r["wdir"] = None if r["vrb"] else float(w.group(1))
                continue
        td = _TEMP.match(tok)
        if td and not t_seen:
            t_seen = True
            r["T"] = _celsius(td.group(1))
            r["Td"] = _celsius(td.group(2)) if td.group(2) else None
            continue
        q = _QNH.match(tok)
        # With both an A and a Q group the A group is kept (0.01 inHg is finer than 1 hPa).
        if q and (r["alt"] is None or q.group(1) == "A"):
            v = float(q.group(2))
            r["alt"] = v / 100.0 * INHG if q.group(1) == "A" else v
    for k, tok in enumerate(remarks):
        tg = _TGROUP.match(tok)
        if tg:
            # Temperature and dew point in tenths; used when within 1 degree of the whole degrees of the body group.
            t10 = (-1.0 if tg.group(1) == "1" else 1.0) * float(tg.group(2)) / 10.0
            if r["T"] is None or abs(t10 - r["T"]) <= 1.0:
                r["T"] = t10
                if tg.group(3):
                    d10 = (
                        (-1.0 if tg.group(3) == "1" else 1.0)
                        * float(tg.group(4))
                        / 10.0
                    )
                    if r["Td"] is None or abs(d10 - r["Td"]) <= 1.0:
                        r["Td"] = d10
            continue
        s = _SLP.match(tok)
        if s:
            v = float(s.group(1)) / 10.0
            r["slp"] = v + (1000.0 if v < 50.0 else 900.0)
        elif tok == "COR" and k + 1 < len(remarks) and remarks[k + 1].isdigit():
            r["cor"] = max(r["cor"], 1)
    if r["alt"] is not None and not 850.0 <= r["alt"] <= 1090.0:
        r["alt"] = None
    return r


def list_snapshots(dirs):
    """[(path, hour label, fetch epoch s)] of every snapshot under the directories."""
    out = []
    for d in dirs:
        for root, _, names in os.walk(d, followlinks=True):
            for n in names:
                m = _SNAPSHOT.match(n)
                if m:
                    fetch = (
                        datetime.strptime(m.group(2), "%Y%m%dT%H%M%S")
                        .replace(tzinfo=timezone.utc)
                        .timestamp()
                    )
                    out.append((os.path.join(root, n), int(m.group(1)), fetch))
    return sorted(out, key=lambda s: s[2])


def read_snapshot(args):
    """Unique (NWS time stamp, report text) pairs of one snapshot and the hour the file belongs to (epoch s).

    The hour is the label HH on the most frequent date among the time stamps inside the file; if the file has no
    time stamp with that hour, the latest such hour not after the fetch time.
    """
    path, hh, fetch = args
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
        blocks = f.read().split("\n\n")
    pairs, dates = set(), Counter()
    for b in blocks:
        lines = b.strip().split("\n")
        if len(lines) < 2 or not _STAMP.match(lines[0]):
            continue
        pairs.add((lines[0], " ".join(" ".join(lines[1:]).split())))
    for stamp, _ in pairs:
        if int(stamp[11:13]) == hh:
            dates[stamp[:10]] += 1
    if dates:
        day = (
            datetime.strptime(dates.most_common(1)[0][0], "%Y/%m/%d")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        cycle = day + hh * 3600.0
    else:
        cycle = math.floor((fetch - hh * 3600.0) / 86400.0) * 86400.0 + hh * 3600.0
    return path, cycle, fetch, pairs


def first_seen(dirs, workers=1):
    """{(hour file epoch s, report text): [arrival epoch s, upper-bound flag, NWS time stamp]} over all snapshots."""
    snaps = list_snapshots(dirs)
    if workers > 1 and len(snaps) > 1:
        with Pool(workers) as pool:
            results = pool.map(read_snapshot, snaps, chunksize=1)
    else:
        results = [read_snapshot(s) for s in snaps]
    seen, first_of_cycle = {}, {}
    for _, cycle, fetch, pairs in sorted(results, key=lambda r: r[2]):
        is_first = first_of_cycle.setdefault(cycle, fetch) == fetch
        for stamp, text in pairs:
            seen.setdefault((cycle, text), [fetch, int(is_first), stamp])
    return seen, len(snaps), len(first_of_cycle)


def resolve_time(day, hour, minute, ref):
    """Epoch s of the day/hour/minute group in the month that puts it closest to `ref` (epoch s)."""
    base = datetime.fromtimestamp(ref, timezone.utc)
    best = None
    for dm in (-1, 0, 1):
        y, mo = base.year, base.month + dm
        if mo < 1:
            y, mo = y - 1, 12
        elif mo > 12:
            y, mo = y + 1, 1
        try:
            t = datetime(y, mo, day, hour, minute, tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        if best is None or abs(t - ref) < abs(best - ref):
            best = t
    return best


def _parse_chunk(items):
    return [parse_report(text) for text in items]


def report_rows(r, t, lm, lm_bound, station):
    """Level rows of one parsed report: the 187 mass row and, with a wind direction or calm wind, the 287 wind row."""
    lat, lon, elev = station
    p, derived = None, 0
    if r["alt"] is not None:
        p = station_pressure_from_altimeter(r["alt"], elev)
    elif r["slp"] is not None:
        tk = r["T"] + 273.15 if r["T"] is not None else None
        p_pa = levels.station_pressure_from_mslp(r["slp"] * 100.0, elev, tk)
        p, derived = (p_pa / 100.0, 1) if p_pa is not None else (None, 0)
    if p is None or not 300.0 <= p <= 1100.0:
        return []
    base = {
        "sid": r["sid"],
        "t": t,
        "lat": lat,
        "lon": lon,
        "elev": elev,
        "cat": 0.0,
        "pob": p,
        "zob": elev,
        "tob": NAN,
        "qob": NAN,
        "uob": NAN,
        "vob": NAN,
        "derived_p": derived,
        "lm": lm,
        "fam": FAM,
        "centre": CENTRE,
        "lm_bound": lm_bound,
    }
    tc = r["T"] if r["T"] is not None and -90.0 <= r["T"] <= 60.0 else None
    q = None
    if tc is not None and r["Td"] is not None:
        q = levels.specific_humidity(tc + 273.15, r["Td"] + 273.15, None, p * 100.0)
    out = [
        dict(
            base,
            typ=187,
            tob=NAN if tc is None else tc,
            qob=NAN if q is None else q * 1e6,
        )
    ]
    # A variable direction (VRB) with a non-zero speed gives no wind components.
    wdir = 0.0 if r["wspd"] == 0.0 else r["wdir"]
    u, v = levels.uv(wdir, r["wspd"])
    if u is not None:
        out.append(dict(base, typ=287, cat=6.0, zob=NAN, uob=u + 0.0, vob=v + 0.0))
    return out


def build(dirs, stations, workers=1):
    """Level rows (DataFrame, columns COLS) of all reports in the snapshot directories, and a dict of counts."""
    seen, n_snap, n_cycles = first_seen(dirs, workers)
    stats = Counter(
        snapshots=n_snap, hour_files=n_cycles, unique_report_texts=len(seen)
    )
    keys = list(seen)
    texts = [k[1] for k in keys]
    if workers > 1 and len(texts) > 20000:
        step = max(1, len(texts) // (workers * 4))
        with Pool(workers) as pool:
            parsed = [
                r
                for part in pool.map(
                    _parse_chunk,
                    [texts[i : i + step] for i in range(0, len(texts), step)],
                )
                for r in part
            ]
    else:
        parsed = _parse_chunk(texts)
    # One candidate per (station, time): highest correction number first, then earliest arrival.
    best, missing_sid = {}, Counter()
    for (cycle, text), r in zip(keys, parsed):
        if r is None:
            stats["not_parsed_or_nil"] += 1
            continue
        lm, lm_bound, stamp = seen[(cycle, text)]
        t = resolve_time(r["day"], r["hour"], r["minute"], cycle)
        # An hour file holds reports from about 15 min before its hour to 45 min after; older reports are late arrivals.
        if t is None or not cycle - 6 * 3600.0 <= t <= min(cycle + 3600.0, lm + 1800.0):
            stats["time_outside_hour_file"] += 1
            continue
        s = _STAMP.match(stamp)
        if (int(s.group(3)), int(s.group(4)), int(s.group(5))) != (
            r["day"],
            r["hour"],
            r["minute"],
        ):
            stats["time_differs_from_nws_stamp"] += 1
        stats["reports"] += 1
        stats["reports_cor"] += r["cor"] > 0
        # Ties go to a report with an altimeter group, then to the longer text, then to
        # the text order, so the choice does not depend on the order of a snapshot's
        # report set.
        cand = (-r["cor"], lm, r["alt"] is None, -len(text), text, lm_bound, r)
        old = best.get((r["sid"], t))
        if old is None:
            best[(r["sid"], t)] = cand
        else:
            stats["duplicate_station_time"] += 1
            if cand[:5] < old[:5]:
                stats["replaced_by_correction"] += cand[0] < old[0]
                best[(r["sid"], t)] = cand
    rows = []
    for (sid, t), (_, lm, _, _, _, lm_bound, r) in best.items():
        stats["reports_unique"] += 1
        st = stations.get(sid)
        if st is None:
            stats["reports_without_station"] += 1
            missing_sid[sid] += 1
            continue
        if r["vrb"] and r["wspd"]:
            stats["wind_vrb_no_components"] += 1
        new = report_rows(r, t, lm, lm_bound, st)
        if not new:
            stats["reports_without_pressure"] += 1
        rows.extend(new)
    stats["stations_without_metadata"] = len(missing_sid)
    df = pd.DataFrame(rows, columns=COLS)
    for c in ("typ", "derived_p", "lm_bound"):
        df[c] = df[c].astype("int64")
    df = df.sort_values(["t", "sid", "typ"], kind="stable").reset_index(drop=True)
    stats["rows_187"] = int((df["typ"] == 187).sum())
    stats["rows_287"] = int((df["typ"] == 287).sum())
    stats["stations_out"] = int(df["sid"].nunique())
    stats["rows_pressure_from_slp"] = int(df["derived_p"].sum())
    return df, dict(stats), missing_sid


def _epoch(ts):
    if isinstance(ts, (int, float, np.integer, np.floating)):
        return float(ts)
    return (pd.Timestamp(ts).tz_localize(None) - shards.EPOCH).total_seconds()


def load_rows(rows_dir):
    files = sorted(glob.glob(f"{rows_dir}/nwsmetar_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def tables_at(cutoff, cycles, rows):
    """{cycle Timestamp: pyarrow.Table} (PrepBUFR schema) of the 187/287 rows that had arrived by ``cutoff``
    (Timestamp or epoch seconds). ``rows`` is the DataFrame of load_rows."""
    rows = rows[rows["typ"].isin([187, 287]) & (rows["lm"] <= _epoch(cutoff))]
    # The same report can be in the row files of overlapping snapshot directories.
    rows = rows.sort_values("lm", kind="stable").drop_duplicates(["sid", "t", "typ"])
    cycles = [pd.Timestamp(c) for c in cycles]
    return tables.prepbufr_tables(rows.reset_index(drop=True), cycles=cycles)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("snapshot_dirs", nargs="+", help="directories of snapshots")
    parser.add_argument("--rows-dir", required=True, help="directory of the row files")
    parser.add_argument(
        "--stations",
        required=True,
        help="aviationweather.gov station cache (.json.gz); downloaded if absent",
    )
    parser.add_argument(
        "--tag",
        help="suffix of the row file, default the first snapshot directory's name",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    tag = args.tag or os.path.basename(os.path.normpath(args.snapshot_dirs[0]))
    os.makedirs(args.rows_dir, exist_ok=True)
    if not os.path.exists(args.stations):
        download_stations(args.stations)
    stations = load_stations(args.stations)
    df, stats, missing = build(args.snapshot_dirs, stations, args.workers)
    out = f"{args.rows_dir}/nwsmetar_{tag}.parquet"
    df.to_parquet(out + ".part", index=False)
    os.replace(out + ".part", out)
    stats["stations_in_table"] = len(stations)
    with open(f"{args.rows_dir}/nwsmetar_{tag}_stats.json", "w") as f:
        json.dump(
            {
                "counts": stats,
                "stations_without_metadata": dict(missing.most_common()),
            },
            f,
            indent=1,
        )
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"{len(df)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
