# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assemble PrepBUFR-archive tables per analysis cycle from report levels, and store per-cycle tables.

The output of `prepbufr_tables` is what `DAModel.run_analysis(prepbufr_tables=...)` takes: one `pyarrow.Table` per cycle
with SID and the float32 columns XOB, YOB, DHR, XDR, YDR, HRDR, ELV, TYP, CAT, POB, PQM, ZOB, QOB, QQM, TOB, TQM, UOB, VOB, WQM.
Observation-time windows follow the archive: a report is in the file of the 6-hourly cycle within 3 h of it, and a report
at exactly cycle -3 h is also in the previous cycle's file as +3 h.
"""

import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

QUALITY_NOT_CHECKED = (
    2.0  # PrepBUFR quality mark 2: neutral or not checked. HealDA keeps marks <= 2.
)
SURFACE_MASS_TYPES = (180, 181, 183, 187)
COLUMNS = [
    "XOB",
    "YOB",
    "DHR",
    "XDR",
    "YDR",
    "HRDR",
    "ELV",
    "TYP",
    "CAT",
    "POB",
    "PQM",
    "ZOB",
    "QOB",
    "QQM",
    "TOB",
    "TQM",
    "UOB",
    "VOB",
    "WQM",
]


def dedupe(levels: pd.DataFrame) -> pd.DataFrame:
    """One copy per (station, minute, type, pressure); keep the earliest cache arrival."""
    key = [
        levels["sid"],
        (levels["t"] // 60).astype("int64"),
        levels["typ"],
        levels["pob"].round(1),
    ]
    order = np.argsort(levels["lm"].to_numpy(), kind="stable")
    levels = levels.iloc[order]
    keep = ~pd.MultiIndex.from_arrays(
        [k.iloc[order].to_numpy() for k in key]
    ).duplicated()
    return levels[keep]


def sanity_screen(levels: pd.DataFrame) -> pd.DataFrame:
    """Blank implausible values (the loader also range-screens each channel): humidity only at or below 100 hPa and under
    50 g/kg (dewpoints at stratospheric pressures give nonsense), temperature within -100..60 C and below a pressure-dependent
    ceiling (-20 C above 100 hPa, 0 C above 300 hPa, 15 C above 500 hPa), wind within 150 m/s."""
    levels = levels.copy()
    bad_q = ~(levels["pob"] >= 100.0) | ~(levels["qob"].between(0.0, 50000.0))
    levels.loc[bad_q, "qob"] = np.nan
    # Upper bound on temperature by pressure: some centres' TEMP part-B messages carry surface-like values at 15-20 hPa
    # (seen in us-noaa-nws), which no atmosphere has. Humidity at a level whose temperature fails is dropped too.
    p = levels["pob"]
    t_max = np.select(
        [p <= 100.0, p <= 300.0, p <= 500.0], [-20.0, 0.0, 15.0], default=60.0
    )
    bad_t = ~levels["tob"].between(-100.0, 60.0) | (levels["tob"] > t_max)
    levels.loc[bad_t, ["tob", "qob"]] = np.nan
    # Vertical spike screen for soundings: drop T and q at a level that differs by more than 10 K from both neighbours.
    snd = levels.index[(levels["typ"] == 120) & levels["tob"].notna()]
    if len(snd):
        d = levels.loc[snd, ["sid", "t", "pob", "tob"]].copy()
        d["g"] = d["sid"].astype(str) + "|" + (d["t"] // 60).astype("int64").astype(str)
        d = d.sort_values(["g", "pob"])
        prev, nxt = d.groupby("g")["tob"].shift(1), d.groupby("g")["tob"].shift(-1)
        spike = ((d["tob"] - prev).abs() > 10.0) & ((d["tob"] - nxt).abs() > 10.0)
        levels.loc[d.index[spike.to_numpy()], ["tob", "qob"]] = np.nan
    bad_w = ~(levels["uob"].abs() <= 150.0) | ~(levels["vob"].abs() <= 150.0)
    levels.loc[bad_w, ["uob", "vob"]] = np.nan
    return levels


def prepbufr_tables(levels: pd.DataFrame, cycles=None) -> dict[pd.Timestamp, pa.Table]:
    """levels: columns sid, t (epoch s), lon, lat, elev, typ, cat, pob (hPa), zob, tob (C), qob (mg/kg), uob, vob."""
    levels = sanity_screen(levels)
    t = levels["t"].to_numpy(dtype="float64")
    six = 6 * 3600.0
    base = np.floor((t + 3 * 3600.0) / six) * six
    pieces = [(base, levels)]
    edge = (t - base) == -3 * 3600.0
    if edge.any():
        pieces.append((base[edge] - six, levels[edge]))
    out = {}
    for cyc, lv in pieces:
        for c in np.unique(cyc):
            if cycles is not None and pd.Timestamp(c, unit="s") not in cycles:
                continue
            sel = cyc == c
            d = lv[sel]
            dhr = (d["t"].to_numpy() - c) / 3600.0

            def has(col):
                return np.isfinite(d[col].to_numpy())

            # PrepBUFR surface mass reports carry ZOB = station elevation. The HealDA loader drops mass rows without a
            # height, so a surface pressure, temperature or humidity report with no ZOB takes the station elevation.
            zob = d["zob"].to_numpy(dtype=np.float64, copy=True)
            fill = ~np.isfinite(zob) & np.isin(d["typ"].to_numpy(), SURFACE_MASS_TYPES)
            zob[fill] = d["elev"].to_numpy(dtype=np.float64)[fill]
            cols = {
                "XOB": d["lon"],
                "YOB": d["lat"],
                "DHR": dhr,
                "XDR": d["lon"],
                "YDR": d["lat"],
                "HRDR": dhr,
                "ELV": d["elev"],
                "TYP": d["typ"],
                "CAT": d["cat"],
                "POB": d["pob"],
                "PQM": np.where(has("pob"), QUALITY_NOT_CHECKED, np.nan),
                "ZOB": zob,
                "QOB": d["qob"],
                "QQM": np.where(has("qob"), QUALITY_NOT_CHECKED, np.nan),
                "TOB": d["tob"],
                "TQM": np.where(has("tob"), QUALITY_NOT_CHECKED, np.nan),
                "UOB": d["uob"],
                "VOB": d["vob"],
                "WQM": np.where(has("uob") & has("vob"), QUALITY_NOT_CHECKED, np.nan),
            }
            table = pa.table(
                {
                    "SID": pa.array(d["sid"].astype(str).to_numpy(), pa.string()),
                    **{
                        k: pa.array(np.asarray(cols[k], dtype=np.float32))
                        for k in COLUMNS
                    },
                }
            )
            key = pd.Timestamp(c, unit="s")
            out[key] = pa.concat_tables([out[key], table]) if key in out else table
    return out


def write_cycle_tables(tables, directory):
    """Store ``{cycle: table}`` as ``directory/<YYYYMMDDHH>.parquet``."""
    os.makedirs(directory, exist_ok=True)
    for cycle, table in tables.items():
        path = f"{directory}/{pd.Timestamp(cycle):%Y%m%d%H}.parquet"
        pq.write_table(table, path + ".tmp")
        os.replace(path + ".tmp", path)


def read_cycle_tables(directory, cycles=None):
    """``{cycle: table}`` from the ``<YYYYMMDDHH>.parquet`` files of ``directory``."""
    wanted = None if cycles is None else {pd.Timestamp(c) for c in cycles}
    out = {}
    for path in sorted(glob.glob(f"{directory}/??????????.parquet")):
        cycle = pd.to_datetime(os.path.basename(path)[:10], format="%Y%m%d%H")
        if wanted is None or cycle in wanted:
            out[cycle] = pq.read_table(path)
    return out
