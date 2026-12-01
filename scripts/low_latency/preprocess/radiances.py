# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""WIS2 satellite-radiance BUFR (ATMS, CrIS, AMSU-A, MHS, IASI) -> the long frame of the HealDA satellite adapter.

Decodes the EUMETSAT-distributed global products of the WIS2 global cache with pybufrkit into the earth2studio-shaped
long frame that `healda.observations.adapters.e2s_nnja.analysis_tables_long` takes (footprint-major, channels ascending),
so the tables have the schema of those built from NOAA's dumps. Differences from NOAA's dumps:
  ATMS   true antenna temperature (BUFR 0-12-066, the archive's TMANT)
  AMSU-A/MHS  real FOV number (0-05-043); value = 0-12-063 as sent by EUMETSAT
  CrIS   14044 radiance (W m-2 sr-1 (cm-1)-1) -> brightness temperature
  IASI   500-channel subset (0-14-046 scaled radiance, scale 10^-sf per band) -> brightness temperature
radiances_cycles.py builds the per-cycle tables.
"""

import re

import numpy as np
import pandas as pd

from scripts.low_latency.preprocess import shards
from scripts.low_latency.preprocess.bufr_values import split_messages

CENTRE = "int-eumetsat"
IR_CHANNELS = "ir32"
SAT_NAME = {
    3: "metop-b",
    5: "metop-c",
    4: "metop-a",
    224: "npp",
    225: "n20",
    226: "n21",
}
TIME_IDS = (4001, 4002, 4003, 4004, 4005, 4006)
# (satellite dir, instrument dir, filename regex) per sensor: the global products published by the int-eumetsat centre
SOURCES = {
    "atms": [
        ("noaa-20", "atms", r"v1r0_SDR\.bin$"),
        ("noaa-21", "atms", r"v1r0_SDR\.bin$"),
    ],
    "cris": [
        ("noaa-20", "cris", r"SDR_red\.bin$"),
        ("noaa-21", "cris", r"SDR_red\.bin$"),
    ],
    "amsua": [
        ("metop-b", "amsu-a", r"eps_o_l1\.bin$"),
        ("metop-c", "amsu-a", r"eps_o_l1\.bin$"),
    ],
    "mhs": [
        ("metop-b", "mhs", r"eps_o_l1\.bin$"),
        ("metop-c", "mhs", r"eps_o_l1\.bin$"),
    ],
    "iasi": [
        ("metop-b", "iasi", r"eps_o_red_l1\.bin$"),
        ("metop-c", "iasi", r"eps_o_red_l1\.bin$"),
    ],
}
SCALARS = {
    "atms": (1007, 5001, 6001, 7024, 7025, 5043, 5041, 33079, 33080),
    "amsua": (1007, 5001, 6001, 7024, 7025, 5043, 5041, 33031),
    "mhs": (1007, 5001, 6001, 7024, 7025, 5043, 5041, 33031),
    "cris": (1007, 5001, 6001, 7024, 7025, 5043, 5045, 5041, 33075),
    "iasi": (1007, 5001, 6001, 7024, 7025, 5043, 5041, 33060),
}
LISTS = {
    "atms": (12066, 12163, 33081),
    "amsua": (12063, 33032),
    "mhs": (12063, 33032),
    "cris": (5042, 14044, 33077, 31002),
    "iasi": (5042, 14046, 25142, 31002),
}


def granule_index(files, sensor):
    """The granules of ``sensor`` among ``files`` (shards.ShardFile): satellite, start time ``t0`` from the file name,
    cache arrival ``lm`` and the position of the file in ``files``. Keys look like
    data/int-eumetsat/data/core/weather/space-based-observations/<satellite>/<instrument>/.../<name>; regional
    retransmission products (file names with C_EUMS_) are not used."""
    rows = []
    for position, file in enumerate(files):
        p = file.key.split("/")
        if len(p) < 9 or p[1] != CENTRE or p[5] != "space-based-observations":
            continue
        name = p[-1]
        start = re.search(r"C_EUM[PR]_(\d{14})", name)
        if "C_EUMS_" in name or not start or not name.endswith(".bin"):
            continue
        if not any(
            p[6] == sat and p[7] == inst and re.search(pattern, name)
            for sat, inst, pattern in SOURCES[sensor]
        ):
            continue
        rows.append(
            (
                p[6],
                pd.to_datetime(start.group(1), format="%Y%m%d%H%M%S"),
                shards.arrival_time(file),
                position,
            )
        )
    return pd.DataFrame(rows, columns=["sat", "t0", "lm", "position"])


def decode_file(args):
    """(shards.ShardFile, sensor, window start, window end) -> list of dicts, one per footprint (subset) observed in
    (start, end]."""
    from pybufrkit.decoder import Decoder

    file, sensor, t_lo, t_hi = args
    sc, ls = set(SCALARS[sensor]) | set(TIME_IDS), set(LISTS[sensor])
    rows = []
    dec = Decoder()
    for m in split_messages(shards.read_payload(file)):
        td = dec.process(m).template_data.value
        for D, V in zip(
            td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets
        ):
            r = {}
            for x, v in zip(D, V):
                i = x.id
                if i in sc:
                    if i not in r and getattr(x, "name", ""):
                        r[i] = v
                elif i in ls:
                    r.setdefault(i, []).append(v)
            if 4001 not in r or r.get(5001) is None or r.get(6001) is None:
                continue
            t = np.datetime64(
                "%04d-%02d-%02dT%02d:%02d:00" % tuple(int(r[k]) for k in TIME_IDS[:5]),
                "ns",
            ) + np.timedelta64(int(round(float(r[4006] or 0) * 1e9)), "ns")
            if not (np.datetime64(t_lo) < t <= np.datetime64(t_hi)):
                continue
            rows.append(_footprint(sensor, r, t))
    return [x for x in rows if x is not None]


_WANT = {}


def _want(sensor):
    if sensor not in _WANT:
        from healda.observations.preprocessing.ir_spectral import ir_channel_preset

        _WANT[sensor] = np.array(
            sorted(
                ir_channel_preset(IR_CHANNELS)["cris" if sensor == "cris" else "iasi"]
            )
        )
    return _WANT[sensor]


def _f(v):
    return np.nan if v is None else float(v)


def _footprint(sensor, r, t):
    base = dict(
        time=t,
        sat=int(r[1007]),
        lat=float(r[5001]),
        lon=float(r[6001]),
        za=_f(r.get(7024)),
        sza=_f(r.get(7025)),
        fov=int(r[5043]) if r.get(5043) is not None else 0,
        line=int(r[5041]) if r.get(5041) is not None else 0,
    )
    if sensor == "atms":
        base.update(
            val=np.array([_f(v) for v in r[12066]]),
            bt=np.array([_f(v) for v in r[12163]]),
            q=np.array([0 if v is None else int(v) for v in r[33081]]),
            scanq=int(r.get(33080) or 0),
            granq=int(r.get(33079) or 0),
        )
    elif sensor in ("amsua", "mhs"):
        base.update(
            val=np.array([_f(v) for v in r[12063]]),
            q=np.array([0 if v is None else int(v) for v in r[33032]]),
        )
    elif sensor == "cris":
        n1 = int(r[31002][0])
        ch = np.array(r[5042][:n1], dtype=float)
        rad = np.array([_f(v) for v in r[14044][:n1]])
        want = _want("cris")
        pos = {int(c): j for j, c in enumerate(ch)}
        r32 = np.array([rad[pos[c]] if c in pos else np.nan for c in want])
        base.update(
            rad32=r32,
            **{"for": int(r[5045]) if r.get(5045) is not None else 0},
            fovq=int(np.bitwise_or.reduce([int(v or 0) for v in r[33077]])),
        )
    elif sensor == "iasi":
        n1 = int(r[31002][0])
        ch = np.array(r[5042][:n1], dtype=int)
        raw = np.array([_f(v) for v in r[14046][:n1]])
        sf = np.array([r[25142][0], r[25142][1], r[25142][2]], dtype=float)
        band = np.where(ch < 1998, 0, np.where(ch < 5117, 1, 2))
        rad = raw * 10.0 ** (-sf[band]) * 1e5  # mW m-2 sr-1 (cm-1)-1
        want = _want("iasi")
        pos = {int(c): j for j, c in enumerate(ch)}
        base.update(
            rad32=np.array([rad[pos[c]] if c in pos else np.nan for c in want]),
            gqis=int(r.get(33060) or 0),
        )
    return base


def to_frame(rows, sensor, cycle, ir=IR_CHANNELS):
    """List of footprint dicts -> e2s-shaped long frame, footprint-major."""
    from healda.observations.preprocessing import ir_spectral
    from healda.observations.preprocessing.ir_spectral import ir_channel_preset

    rows = sorted(rows, key=lambda x: (x["sat"], x["time"], x["fov"], x.get("for", 0)))
    n = len(rows)
    if sensor in ("atms", "amsua", "mhs"):
        nch = len(rows[0]["val"])
        chan = np.arange(1, nch + 1)
        obs = np.stack([x["val"] for x in rows])
        qual = np.stack([x["q"] for x in rows]) if sensor == "atms" else None
        chans = np.tile(chan, (n, 1))
    else:
        want = np.array(
            sorted(ir_channel_preset(ir)["cris" if sensor == "cris" else "iasi"])
        )
        sens = "cris" if sensor == "cris" else "iasi"
        wn = ir_spectral.wavenumber_cm_inverse(sens, want)
        obs = np.stack([x["rad32"] for x in rows])
        if sensor == "cris":
            obs = obs * 1e3  # W -> mW
        obs = ir_spectral.brightness_temperature(obs, wn[None, :])
        chans = np.tile(want, (n, 1))
        qual = None
        if sensor == "cris":
            qual = np.repeat(np.array([x["fovq"] for x in rows])[:, None], want.size, 1)
    nch = chans.shape[1]

    def rep(a):
        return np.repeat(np.asarray(a), nch)

    sat = np.array([SAT_NAME[x["sat"]] for x in rows])
    f = {
        "variable": rep(
            np.full(n, "atms_antenna_temperature" if sensor == "atms" else sensor)
        ),
        "sensor_index": chans.ravel(),
        "observation": obs.ravel(),
        "cycle_time": rep(
            np.full(n, np.datetime64(pd.Timestamp(cycle).to_datetime64(), "ns"))
        ),
        "time": rep(np.array([x["time"] for x in rows])),
        "lat": rep([x["lat"] for x in rows]),
        "lon": rep([x["lon"] for x in rows]),
        "satellite": rep(sat),
        "scan_line": rep([x["line"] for x in rows]),
        "satellite_za": rep([x["za"] for x in rows]),
        "solza": rep([x["sza"] for x in rows]),
        "arrival": rep(
            np.array(
                [x.get("arr", np.datetime64("NaT")) for x in rows],
                dtype="datetime64[ns]",
            )
        ),
    }
    if sensor == "cris":
        f["scan_position"] = rep([x["for"] for x in rows])
        f["detector"] = rep([x["fov"] for x in rows])
        f["quality"] = (
            qual.ravel() & 0xC000
        )  # NFQF bits 14,15 set fov_quality_bad in the archive; WIS2 0-33-077 is the same field
    else:
        fv = np.array([x["fov"] for x in rows])
        if sensor == "iasi" and fv.min() == 0:
            fv = (
                fv + 1
            )  # EUMETSAT 0-05-043 is 0..119; NCEP FOVN is 1..120 (30 EFOV x 4 IFOV)
        f["scan_position"] = rep(fv)
        f["detector"] = rep(np.zeros(n, dtype=int))
    if sensor == "atms":
        f["quality"] = qual.ravel()
        f["scan_quality"] = rep([x["scanq"] for x in rows])
        f["granule_quality"] = rep([x["granq"] for x in rows])
    if sensor == "iasi":
        f["footprint_quality"] = rep([x["gqis"] for x in rows])
    return pd.DataFrame(f)
