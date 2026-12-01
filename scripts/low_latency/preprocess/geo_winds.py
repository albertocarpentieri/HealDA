# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GOES-R ABI and Himawari AHI derived motion winds (NetCDF, NOAA public buckets) -> HealDA SATWND tables.

Usage:
    python -m scripts.low_latency.preprocess.geo_winds RAW_DIR --rows-dir ROWS [--index INDEX.tsv] [--sats LIST] \
        [--workers N] [--overwrite]

Inputs are the files fetched by scripts.low_latency.download.download_geo_winds into RAW_DIR:
 * GOES   OR_ABI-L2-DMWF-M6C<band>_G<nn>_s..., OR_ABI-L2-DMWVF-M6C08_G<nn>_s...  (only good winds are stored; DQF == 0)
 * Himawari NDMW-AHI-C<band><CT|CS>_v1r2_h<nn>_s...  (every target is stored; Flag == 0 marks a good wind)

decode_file(path, key, arrival) returns a DataFrame with the satwnd archive columns (winds.SATWND_SCHEMA) plus
arrival, source_key, band, target, qi, qinf, expected_error.
decode_tree(raw_dir, rows_dir) writes ROWS/geowind_<sat>_<YYYYMMDD>.parquet (one file per satellite and scan day).
tables_at(cutoff, cycles, rows) builds {cycle: pyarrow.Table} in the SATWND schema from the rows of
load_rows(rows_dir, cycles). Reading the NetCDF files needs h5py or netCDF4.

Mapping of a file to (satellite_id, wind_computation_method, ncep_dump_subtype); the GSI report type follows from
these three through the same rules as healda.observations.preprocessing.satwnd_gsi_types:

 GOES (SAID 270-273 = GOES-16..19). Taken from the NCEP dump of 2026-11, where the rows of each file are found
 one to one under the listed subset:
   DMWF  C14 (11.2 um, cloud top)        SWCM 1  NC005030 -> 245
   DMWF  C07 (3.9 um, cloud top, night)  SWCM 1  NC005039 -> 240
   DMWF  C02 (0.64 um, cloud top, day)   SWCM 2  NC005032 -> 251
   DMWF  C08 (6.2 um, cloud top)         SWCM 3  NC005034 -> 246
   DMWF  C09, C10 and DMWVF C08 (clear)  SWCM 5  NC005031 -> 247
 Himawari (SAID 173/174 = Himawari-8/9). The NCEP dump carries JMA's own winds (NC005044-46), not this NESDIS
 product. The NESDIS winds are given the JMA codes of the same spectral family so that they take the Himawari
 report types:
   C14CT                                 SWCM 1  NC005044 -> 252
   C03CT                                 SWCM 2  NC005045 -> 242
   C08CT                                 SWCM 3  NC005046 -> 250
   C08CS, C09CS, C10CS (clear sky)       SWCM 5  NC005046 -> 250
   C07CT (3.9 um)                        SWCM 1  no subset: JMA has no shortwave IR wind type; left untyped.
"""

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from healda.observations.preprocessing.sat_helpers import hpx_nest_pixels
from scripts.low_latency.preprocess.winds import (
    ARCHIVE_HPX_LEVEL,
    DIRECT,
    SATWND_SCHEMA,
    add_cycle_columns,
    to_satwnd_table,
)

GOES_SAID = {"G16": 270, "G17": 271, "G18": 272, "G19": 273}
HIMAWARI_SAID = {"h08": 173, "h09": 174}
# (product, band) -> (SWCM, subset)
GOES_MAP = {
    ("DMWF", 14): (1, "NC005030"),
    ("DMWF", 7): (1, "NC005039"),
    ("DMWF", 2): (2, "NC005032"),
    ("DMWF", 8): (3, "NC005034"),
    ("DMWF", 9): (5, "NC005031"),
    ("DMWF", 10): (5, "NC005031"),
    ("DMWVF", 8): (5, "NC005031"),
}
# (band, CT|CS) -> (SWCM, subset)
HIMAWARI_MAP = {
    (14, "CT"): (1, "NC005044"),
    (3, "CT"): (2, "NC005045"),
    (8, "CT"): (3, "NC005046"),
    (8, "CS"): (5, "NC005046"),
    (9, "CS"): (5, "NC005046"),
    (10, "CS"): (5, "NC005046"),
    (7, "CT"): (1, None),
}
# subset -> {SWCM: (report type, GSI processing case)}; a subset of the rules in
# healda.observations.preprocessing.satwnd_gsi_types
GSI_RULES = {
    "NC005030": {1: (245, 15)},
    "NC005039": {1: (240, 16)},
    "NC005032": {2: (251, 17)},
    "NC005034": {3: (246, 18)},
    "NC005031": {4: (247, 19), 5: (247, 19)},
    "NC005044": {1: (252, 4)},
    "NC005045": {2: (242, 4)},
    "NC005046": {3: (250, 4), 4: (250, 4), 5: (250, 4)},
}
GOES_NAME = re.compile(r"OR_ABI-L2-(DMWV?F)-M\dC(\d\d)_(G\d\d)_s(\d{13})")
HIMAWARI_NAME = re.compile(r"NDMW-AHI-C(\d\d)(CT|CS)_v\w+?_(h\d\d)_s(\d{14})")
J2000 = np.datetime64("2000-01-01T12:00:00", "ns")
EXTRA_COLUMNS = (
    "arrival",
    "source_key",
    "band",
    "target",
    "qi",
    "qinf",
    "expected_error",
)


def parse_key(key):
    """File name -> dict(sat, said, band, target, swcm, subset) or None when the name is not a wind file."""
    name = os.path.basename(key)
    m = GOES_NAME.search(name)
    if m:
        product, band, plat = m.group(1), int(m.group(2)), m.group(3)
        if (product, band) not in GOES_MAP or plat not in GOES_SAID:
            return None
        swcm, subset = GOES_MAP[(product, band)]
        return {
            "family": "goes",
            "sat": "goes" + plat[1:],
            "said": GOES_SAID[plat],
            "band": band,
            "target": "clear" if swcm == 5 else "cloud",
            "swcm": swcm,
            "subset": subset,
            "scan": m.group(4)[:11],
        }
    m = HIMAWARI_NAME.search(name)
    if m:
        band, kind, plat = int(m.group(1)), m.group(2), m.group(3)
        if (band, kind) not in HIMAWARI_MAP or plat not in HIMAWARI_SAID:
            return None
        swcm, subset = HIMAWARI_MAP[(band, kind)]
        return {
            "family": "himawari",
            "sat": "himawari" + str(int(plat[1:])),
            "said": HIMAWARI_SAID[plat],
            "band": band,
            "target": "clear" if kind == "CS" else "cloud",
            "swcm": swcm,
            "subset": subset,
            "scan": m.group(4)[:12],
        }
    return None


def scan_day(info):
    """YYYYMMDD of the scan start in the file name (GOES: YYYYDDDHHMM, Himawari: YYYYMMDDHHMM)."""
    s = info["scan"]
    if info["family"] == "goes":
        return (
            pd.Timestamp(int(s[:4]), 1, 1) + pd.Timedelta(days=int(s[4:7]) - 1)
        ).strftime("%Y%m%d")
    return s[:8]


def read_variables(path, names):
    """Raw (unscaled, unmasked) arrays of the named variables; h5py when present, else netCDF4."""
    try:
        import h5py
    except ImportError:
        h5py = None
    if h5py is not None:
        with h5py.File(path, "r") as f:
            return {n: np.asarray(f[n][()]) for n in names}
    import netCDF4

    with netCDF4.Dataset(path) as f:
        f.set_auto_maskandscale(False)
        return {n: np.asarray(f.variables[n][...]) for n in names}


def _uv(direction, speed):
    r = np.deg2rad(direction.astype("float64"))
    s = speed.astype("float64")
    return -s * np.sin(r), -s * np.cos(r)


def _goes_arrays(path):
    d = read_variables(
        path,
        (
            "lat",
            "lon",
            "pressure",
            "wind_speed",
            "wind_direction",
            "time",
            "DQF",
            "local_zenith_angle",
        ),
    )
    good = np.atleast_1d(d["DQF"]) == 0
    t = J2000 + np.floor(np.where(good, d["time"], 0.0)).astype("int64").astype(
        "timedelta64[s]"
    )
    nan = np.full(good.size, np.nan)
    return good, {
        "time": t,
        "lat": d["lat"],
        "lon": d["lon"],
        "p_hpa": d["pressure"],
        "spd": d["wind_speed"],
        "dir": d["wind_direction"],
        "zen": d["local_zenith_angle"],
        "qi": nan,
        "qinf": nan,
        "ee": nan,
    }


def _himawari_arrays(path):
    d = read_variables(
        path,
        (
            "Latitude",
            "Longitude",
            "MedianPress",
            "Wind_Speed",
            "Wind_Dir",
            "Time",
            "Flag",
            "SatZen",
            "QI",
            "QINF",
            "ExpectedErr",
        ),
    )
    good = np.atleast_1d(d["Flag"]) == 0
    t = np.datetime64("1970-01-01T00:00:00", "ns") + d["Time"].astype("int64").astype(
        "timedelta64[s]"
    )

    def score(x):
        x = x.astype("float64")
        return np.where((x >= 0) & (x <= 100), x, np.nan)

    ee = d["ExpectedErr"].astype("float64")
    return good, {
        "time": t,
        "lat": d["Latitude"],
        "lon": d["Longitude"],
        "p_hpa": d["MedianPress"],
        "spd": d["Wind_Speed"],
        "dir": d["Wind_Dir"],
        "zen": d["SatZen"],
        "qi": score(d["QI"]),
        "qinf": score(d["QINF"]),
        "ee": np.where(ee >= 0, ee, np.nan),
    }


def add_hpx_column(df):
    pix, valid = hpx_nest_pixels(
        df["latitude"].to_numpy(), df["longitude"].to_numpy(), ARCHIVE_HPX_LEVEL
    )
    df["hpx4096_nest"] = pd.Series(pix, index=df.index).astype("float64").where(valid)


def decode_file(path, key, arrival, with_hpx=True):
    """One NetCDF file -> DataFrame of its good winds, or None when the file name is not recognised.

    Kept: product quality flag == 0 (GOES DQF, Himawari Flag) and finite position, pressure > 0, speed and direction
    inside their valid ranges. No QI threshold is applied; QI is stored where the file has it (Himawari only).
    """
    info = parse_key(key)
    if info is None:
        return None
    good, a = (_goes_arrays if info["family"] == "goes" else _himawari_arrays)(path)
    lat, lon = a["lat"].astype("float64"), a["lon"].astype("float64")
    p, spd, dirn = (
        a["p_hpa"].astype("float64"),
        a["spd"].astype("float64"),
        a["dir"].astype("float64"),
    )
    keep = (
        good
        & np.isfinite(lat)
        & (np.abs(lat) <= 90)
        & np.isfinite(lon)
        & (np.abs(lon) <= 360)
        & (p > 0)
        & (p <= 1100)
        & (spd >= 0)
        & (spd <= 155)
        & (dirn >= 0)
        & (dirn <= 360)
    )
    u, v = _uv(dirn[keep], spd[keep])
    n = int(keep.sum())
    typ, case = GSI_RULES.get(info["subset"], {}).get(info["swcm"], (None, None))
    zen = a["zen"].astype("float64")[keep]
    df = pd.DataFrame(
        {
            "time_utc": a["time"][keep].astype("datetime64[ns]"),
            "latitude": lat[keep],
            "longitude": np.mod(lon[keep], 360.0),
            "wind_u_derived": u,
            "wind_v_derived": v,
            "assigned_pressure": p[keep] * 100.0,
            "satellite_id": np.full(n, info["said"], "uint32"),
            "wind_computation_method": np.full(n, info["swcm"], "uint32"),
            "ncep_dump_subtype": pd.Series([info["subset"]] * n, dtype=object),
            "satellite_zenith_angle": np.where((zen >= 0) & (zen <= 90), zen, np.nan),
            "gsi_observation_type": np.full(n, np.nan if typ is None else typ),
            "gsi_internal_subtype": np.full(n, np.nan if case is None else case),
            "gsi_type_mapping_tier": pd.Series(
                [None if typ is None else DIRECT] * n, dtype=object
            ),
            "sdmedit_wind_quality_mark": np.full(n, np.nan),
        }
    )
    add_cycle_columns(df)
    df["hpx4096_nest"] = np.nan
    if with_hpx:
        add_hpx_column(df)
    df["arrival"] = np.full(
        n, np.datetime64(pd.Timestamp(arrival).tz_localize(None), "ns")
    )
    df["source_key"] = key
    df["band"] = np.full(n, info["band"], "uint8")
    df["target"] = info["target"]
    df["qi"], df["qinf"], df["expected_error"] = (
        a["qi"][keep],
        a["qinf"][keep],
        a["ee"][keep],
    )
    return df[[f.name for f in SATWND_SCHEMA] + list(EXTRA_COLUMNS)]


def read_index(path):
    """index.tsv of download_geo_winds -> {(sat, key): naive UTC Timestamp of the S3 LastModified}."""
    idx = pd.read_csv(path, sep="\t")
    lm = pd.to_datetime(idx["last_modified"], utc=True).dt.tz_localize(None)
    return dict(zip(zip(idx["sat"], idx["key"]), lm))


def _decode_one(args):
    path, key, arrival = args
    try:
        return key, decode_file(path, key, arrival, with_hpx=False), None
    except Exception as e:
        return key, None, f"{type(e).__name__}: {e}"


def decode_tree(
    raw_dir, rows_dir, index_path=None, sats=None, workers=4, overwrite=False
):
    """Decode every indexed file present under raw_dir/<sat>/ into rows_dir/geowind_<sat>_<YYYYMMDD>.parquet.

    A (satellite, day) whose parquet exists is skipped unless overwrite. Files without an index entry are skipped,
    because their arrival time is unknown. Returns a list of per-file summaries (sat, key, n_rows, error).
    """
    arrivals = read_index(index_path or os.path.join(raw_dir, "index.tsv"))
    groups = {}
    for (sat, key), arrival in arrivals.items():
        if sats is not None and sat not in sats:
            continue
        info = parse_key(key)
        path = os.path.join(raw_dir, sat, key)
        if info is None or not os.path.exists(path):
            continue
        groups.setdefault((sat, scan_day(info)), []).append((path, key, arrival))
    os.makedirs(rows_dir, exist_ok=True)
    summary = []
    with ProcessPoolExecutor(workers) as ex:
        for (sat, day), files in sorted(groups.items()):
            out = os.path.join(rows_dir, f"geowind_{sat}_{day}.parquet")
            if os.path.exists(out) and not overwrite:
                continue
            frames = []
            for key, df, err in ex.map(_decode_one, sorted(files)):
                summary.append((sat, key, 0 if df is None else len(df), err))
                if df is not None and len(df):
                    frames.append(df)
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True)
            add_hpx_column(df)
            df.to_parquet(out + ".tmp", index=False)
            os.replace(out + ".tmp", out)
            print(f"{sat} {day}: {len(files)} files, {len(df)} rows", flush=True)
    return summary


def load_rows(rows_dir, cycles=None, sats=None, columns=None):
    """Rows parquet -> DataFrame, optionally restricted to cycles and satellites (goes19, goes18, himawari9)."""
    import pyarrow.dataset as ds

    files = sorted(
        f
        for f in glob.glob(os.path.join(rows_dir, "geowind_*.parquet"))
        if sats is None or os.path.basename(f).split("_")[1] in sats
    )
    if not files:
        return pd.DataFrame()
    flt = None
    if cycles is not None:
        flt = ds.field("cycle").isin([pd.Timestamp(c).to_datetime64() for c in cycles])
    return ds.dataset(files).to_table(filter=flt, columns=columns).to_pandas()


def tables_at(cutoff, cycles, rows, include_untyped=False):
    """{cycle: pyarrow.Table} in the SATWND schema; ``rows`` is the DataFrame of load_rows.

    cutoff: arrival cutoff (naive UTC Timestamp) or None for no cutoff; a row is kept when arrival <= cutoff and its
    time lies in the cycle window (cycle - 3 h, cycle + 3 h], the rule of winds.add_cycle_columns. Rows without a GSI
    report type (Himawari 3.9 um) are dropped unless include_untyped.
    """
    cycles = [pd.Timestamp(c) for c in cycles]
    df = rows
    out = {}
    if df.empty:
        return out
    if cutoff is not None:
        df = df[df["arrival"] <= pd.Timestamp(cutoff)]
    if not include_untyped:
        df = df[df["gsi_observation_type"].notna()]
    for c in cycles:
        out[c] = to_satwnd_table(
            df[df["cycle"] == c].sort_values("time_utc", kind="stable")
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Decode downloaded GOES / Himawari wind files into rows parquet."
    )
    ap.add_argument("raw_dir", help="directory written by download_geo_winds")
    ap.add_argument("--rows-dir", required=True, help="directory of the row files")
    ap.add_argument("--index", default=None, help="index TSV (default <raw>/index.tsv)")
    ap.add_argument(
        "--sats", default=None, help="comma list, e.g. goes19,goes18,himawari9"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    summary = decode_tree(
        a.raw_dir,
        a.rows_dir,
        a.index,
        a.sats.split(",") if a.sats else None,
        a.workers,
        a.overwrite,
    )
    failed = [s for s in summary if s[3]]
    for s in failed:
        print(f"FAILED {s[1]}: {s[3]}", flush=True)
    print(
        f"decoded {len(summary) - len(failed)} files, {sum(s[2] for s in summary)} rows, {len(failed)} failed",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
