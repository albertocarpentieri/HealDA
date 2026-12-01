# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPS radio occultation (WMO BUFR template 3 10 026) of WIS2 shards -> HealDA gpsro table rows.

Usage:
    python -m scripts.low_latency.preprocess.gpsro SHARD_DIR... --rows-dir ROWS [--tag TAG] [--workers N]

Families: GTS IUT bulletins of the jp-jma gateway (NOAA/NESDIS COSMIC-2 and others, CMA), metop-sga1/ro, metop-b|c/gras,
fy-3e/gnos-2, lemur-2/stratos (Spire). Every message is one occultation (one BUFR subset).

The rows have the columns of the GPS-RO archive table (``healda.observations.schema.table_schema("gpsro")``), with the
derived columns from healda.observations.preprocessing.gpsro_pressure.derive_level_coordinates, plus arrival,
source_key, family, refrac_source and occ_id. Writes ROWS/gpsro_<tag>.parquet.

Sources without a refractivity profile (EUMETSAT level 1B: GRAS, SGA1-RO, Spire; some GTS) get a refractivity profile
from an Abel inversion of the ionosphere-corrected bending angle (`refrac_source` = "abel"), otherwise the
BUFR HEIT/ARFR profile is used ("bufr").
"""

import glob
import os

import numpy as np
import pandas as pd

from healda.observations.preprocessing.gpsro_pressure import derive_level_coordinates
from scripts.low_latency.preprocess import shards
from scripts.low_latency.preprocess.bufr_values import split_messages

COLUMNS = [
    "satellite_id",
    "transmitter_id",
    "occ_latitude",
    "occ_longitude",
    "tangent_latitude",
    "tangent_longitude",
    "qfro",
    "earth_radius_curvature",
    "geoid_undulation",
    "obs_time",
    "impact_parameter",
    "bending_angle",
    "impact_height_m",
    "heit_at_impact_m",
    "dry_pressure_hpa",
    "standard_atmosphere_pressure_hpa",
    "blended_pressure_5km_hpa",
]
EXTRA = ["arrival", "source_key", "family", "refrac_source", "occ_id"]


def _f(v):
    if v is None or isinstance(v, (bytes, bytearray)):
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def abel_refractivity(impact, ba, lat, elrc, geoid, scale_height=7000.0):
    """Refractivity profile (height above ellipsoid-ish, N units) by Abel inversion of bending angle.

    impact: impact parameter a (m), ba: bending angle (rad), both for ionosphere-corrected levels.
    Piecewise-linear alpha(a) between levels (analytic integrals), exponential tail above the top level
    with the given scale height. Returns (height_m, N) with height = a/n - elrc - geoid (the inverse of
    the refractive-radius convention used by gpsro_pressure.refractive_radius_m).
    """
    ok = np.isfinite(impact) & np.isfinite(ba) & (ba > 0)
    a, al = impact[ok], ba[ok]
    if a.size < 10:
        return np.array([]), np.array([])
    o = np.argsort(a)
    a, al = a[o], al[o]
    u = np.concatenate(([True], np.diff(a) > 0))
    a, al = a[u], al[u]
    n = a.size
    s = np.diff(al) / np.diff(a)  # slope of each segment
    c0 = al[:-1] - s * a[:-1]  # alpha = c0 + s a'
    # integral over [a_j, a_{j+1}] for each target level i (i<=j)
    ai = a[:, None]
    lo = np.maximum(a[None, :-1], ai)  # (n, n-1)
    hi = a[None, 1:]
    valid = hi > ai
    lo_r = np.maximum(lo / ai, 1.0)
    hi_r = np.maximum(hi / ai, 1.0)
    t1 = c0[None, :] * (np.arccosh(hi_r) - np.arccosh(lo_r))
    t2 = s[None, :] * (
        np.sqrt(np.maximum(hi**2 - ai**2, 0)) - np.sqrt(np.maximum(lo**2 - ai**2, 0))
    )
    integ = np.where(valid, t1 + t2, 0.0).sum(axis=1)
    # exponential tail above the top level
    at, alt = a[-1], al[-1]
    x = np.linspace(0.0, 12.0, 241)[1:] * scale_height  # offset above top
    ap = at + x
    w = alt * np.exp(-x / scale_height)
    # trapezoid in x with singularity only for i==top (handled by analytic start: integrand at x->0 is 1/sqrt(2 a x))
    f = w[None, :] / np.sqrt(np.maximum(ap[None, :] ** 2 - ai**2, 1e-12))
    tail = np.trapezoid(
        np.concatenate((np.zeros((n, 1)), f), axis=1),
        np.concatenate(([0.0], x)),
        axis=1,
    )
    lnn = (integ + tail) / np.pi
    nref = np.exp(lnn)
    r = a / nref
    height = r - elrc - geoid
    return height, (nref - 1.0) * 1e6


def decode_message(descs, vals, fallback_abel=True):
    """One decoded subset -> DataFrame of level rows with the archive columns and refrac_source, or None."""
    ids = []
    vv = []
    for d, v in zip(descs, vals):
        if getattr(d, "name", "") == "":
            continue
        ids.append(d.id)
        vv.append(v)
    n = len(ids)
    try:
        i31 = ids.index(31002)
    except ValueError:
        return None
    head = {k: np.nan for k in (1007, 1050, 33039, 10035, 10036)}
    t = {}
    hlat = hlon = np.nan
    for k in range(i31):
        i, v = ids[k], vv[k]
        if i in head and np.isnan(head[i]):
            head[i] = _f(v)
        elif i in (4001, 4002, 4003, 4004, 4005, 4006):
            t.setdefault(i, _f(v))
        elif i == 5001 and np.isnan(hlat):
            hlat = _f(v)
        elif i == 6001 and np.isnan(hlon):
            hlon = _f(v)
    try:
        ts = pd.Timestamp(
            year=int(t[4001]),
            month=int(t[4002]),
            day=int(t[4003]),
            hour=int(t[4004]),
            minute=int(t[4005]),
            second=0,
        ) + pd.Timedelta(seconds=float(t.get(4006, 0) or 0))
    except Exception:
        return None
    elrc, geoid = head[10035], head[10036]
    # level block
    nlev = int(_f(vv[i31]))
    k = i31 + 1
    lev = []  # (lat, lon, impact, ba)
    for _ in range(nlev):
        if k >= n or ids[k] != 5001:
            break
        la = _f(vv[k])
        k += 1
        lo = _f(vv[k]) if ids[k] == 6001 else np.nan
        k += 1
        while k < n and ids[k] != 31001:
            k += 1
        nf = int(_f(vv[k]))
        k += 1
        freqs = []
        for _f_ in range(nf):
            mf = _f(vv[k])
            k += 1  # 2121
            ip = _f(vv[k])
            k += 1  # 7040
            ba = _f(vv[k])
            k += 1  # 15037 value
            k += 3  # 8023, 15037 (error), 8023
            freqs.append((mf, ip, ba))
        k += 1 if k < n and ids[k] == 33007 else 0
        corr = [f for f in freqs if f[0] == 0.0]
        pick = corr[-1] if corr else (freqs[-1] if freqs else None)
        if pick is not None:
            lev.append((la, lo, pick[1], pick[2]))
    # refractivity profile (optional second extended replication)
    heit, arfr = [], []
    while k < n and ids[k] != 31002:
        k += 1
    if k < n and ids[k] == 31002:
        k += 1
        while k < n and ids[k] not in (31002, 8003):
            if ids[k] == 7007:
                h = _f(vv[k])
                j = k + 1
                a = np.nan
                while j < n and ids[j] not in (7007, 31002, 8003):
                    if ids[j] == 15036:
                        a = _f(vv[j])
                        break
                    j += 1
                heit.append(h)
                arfr.append(a)
            k += 1
    if not lev or not np.isfinite(elrc):
        return None
    L = np.array([[_f(x) for x in r] for r in lev], dtype=np.float64)
    lat = np.where(np.isfinite(L[:, 0]), L[:, 0], hlat)
    lon = np.where(np.isfinite(L[:, 1]), L[:, 1], hlon)
    ip, ba = L[:, 2], L[:, 3]
    keep = np.isfinite(ip) & np.isfinite(ba)
    lat, lon, ip, ba = lat[keep], lon[keep], ip[keep], ba[keep]
    if ip.size == 0:
        return None
    heit, arfr = np.array(heit, float), np.array(arfr, float)
    src = "bufr"
    if not (np.isfinite(heit) & np.isfinite(arfr)).sum() >= 10:
        src = "abel" if fallback_abel else "none"
        if fallback_abel:
            heit, arfr = abel_refractivity(
                ip, ba, hlat, elrc, geoid if np.isfinite(geoid) else 0.0
            )
        else:
            heit, arfr = np.array([]), np.array([])
    elev = (ip - elrc).astype(np.float32)
    impact = elev.astype(np.float64) + elrc
    der = derive_level_coordinates(
        impact,
        heit,
        arfr,
        latitude_degrees=hlat if np.isfinite(hlat) else None,
        earth_radius_of_curvature_m=elrc,
        geoid_undulation_m=geoid if np.isfinite(geoid) else None,
    )
    df = pd.DataFrame(
        {
            "satellite_id": pd.array([head[1007]] * len(ip), dtype="Int64")
            if np.isfinite(head[1007])
            else pd.array([None] * len(ip), dtype="Int64"),
            "transmitter_id": pd.array([head[1050]] * len(ip), dtype="Int64")
            if np.isfinite(head[1050])
            else pd.array([None] * len(ip), dtype="Int64"),
            "occ_latitude": hlat,
            "occ_longitude": np.mod(hlon, 360.0) if np.isfinite(hlon) else hlon,
            "tangent_latitude": lat.astype(np.float32).astype(np.float64),
            "tangent_longitude": np.mod(lon, 360.0)
            .astype(np.float32)
            .astype(np.float64),
            "qfro": pd.array([head[33039]] * len(ip), dtype="Int64")
            if np.isfinite(head[33039])
            else pd.array([None] * len(ip), dtype="Int64"),
            "earth_radius_curvature": elrc,
            "geoid_undulation": geoid,
            "obs_time": ts.to_datetime64(),
            "impact_parameter": impact,
            "bending_angle": ba.astype(np.float32),
            **{
                c: der[c]
                for c in (
                    "impact_height_m",
                    "heit_at_impact_m",
                    "dry_pressure_hpa",
                    "standard_atmosphere_pressure_hpa",
                    "blended_pressure_5km_hpa",
                )
            },
        }
    )
    df["refrac_source"] = src
    return df


_DEC = None


def decode_file(data: bytes, arrival, source_key, family=""):
    """WIS2 file bytes -> DataFrame (archive columns + arrival, source_key, family, refrac_source, occ_id)."""
    global _DEC
    from pybufrkit.decoder import Decoder

    if _DEC is None:
        _DEC = Decoder()
    out = []
    for mi, msg in enumerate(split_messages(data)):
        try:
            m = _DEC.process(msg)
            td = m.template_data.value
        except Exception:
            continue
        for si, (ds, vs) in enumerate(
            zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets)
        ):
            try:
                df = decode_message(ds, vs)
            except Exception:
                df = None
            if df is None or df.empty:
                continue
            df["occ_id"] = f"{os.path.basename(source_key)}#{mi}.{si}"
            out.append(df)
    if not out:
        return pd.DataFrame(columns=COLUMNS + EXTRA)
    df = pd.concat(out, ignore_index=True)
    df["arrival"] = np.datetime64(
        pd.Timestamp(arrival).tz_localize(None)
        if pd.Timestamp(arrival).tzinfo
        else pd.Timestamp(arrival),
        "ns",
    )
    df["source_key"] = source_key
    df["family"] = family
    return df[COLUMNS + EXTRA]


# ---- tables -------------------------------------------------------------------------------------------------------------
def load_rows(rows_dir, families=None, dedup=True):
    """All decoded rows (every gpsro_*.parquet in rows_dir), optionally only the given ``family`` values. Duplicate
    occultations (same product on two routes) keep the earliest arrival."""
    df = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(f"{rows_dir}/gpsro_*.parquet"))],
        ignore_index=True,
    )
    if families:
        df = df[df["family"].isin(families)]
    if dedup:
        df = dedup_rows(df)
    return df


def dedup_rows(df):
    """Drop repeated copies of one occultation/level (same transmitter, sat, time and impact parameter), keeping
    the earliest arrival."""
    df = df.sort_values("arrival", kind="stable")
    k = ["satellite_id", "transmitter_id", "obs_time", "impact_parameter"]
    return df.drop_duplicates(k, keep="first").reset_index(drop=True)


def tables_at(cutoff, cycles, rows, window_hours=3):
    """{cycle: pyarrow.Table} in the GPS-RO archive schema from ``rows``, the DataFrame of load_rows.

    cutoff: pandas Timestamp (naive UTC) or None (= no arrival filter); keep arrival <= cutoff and
    |obs_time - cycle| <= window_hours (the archive tables hold (cycle-3h, cycle+3h]; the lower edge is excluded).
    """
    import pyarrow as pa

    if cutoff is not None:
        rows = rows[rows["arrival"] <= pd.Timestamp(cutoff)]
    schema = pa.schema(
        [
            ("satellite_id", pa.int64()),
            ("transmitter_id", pa.int64()),
            ("occ_latitude", pa.float64()),
            ("occ_longitude", pa.float64()),
            ("tangent_latitude", pa.float64()),
            ("tangent_longitude", pa.float64()),
            ("qfro", pa.int64()),
            ("earth_radius_curvature", pa.float64()),
            ("geoid_undulation", pa.float64()),
            ("obs_time", pa.timestamp("ns")),
            ("impact_parameter", pa.float64()),
            ("bending_angle", pa.float32()),
            ("impact_height_m", pa.float64()),
            ("heit_at_impact_m", pa.float64()),
            ("dry_pressure_hpa", pa.float64()),
            ("standard_atmosphere_pressure_hpa", pa.float64()),
            ("blended_pressure_5km_hpa", pa.float64()),
        ]
    )
    out = {}
    for c in cycles:
        c = pd.Timestamp(c)
        s = rows[
            (rows.obs_time > c - pd.Timedelta(hours=window_hours))
            & (rows.obs_time <= c + pd.Timedelta(hours=window_hours))
        ]
        d = s[COLUMNS]
        arrays = []
        for f in schema:
            col = d[f.name]
            if pa.types.is_integer(f.type):
                arrays.append(
                    pa.array(col.astype("Int64"), type=f.type, from_pandas=True)
                )
            elif pa.types.is_timestamp(f.type):
                arrays.append(
                    pa.array(col.values.astype("datetime64[ns]"), type=f.type)
                )
            else:
                arrays.append(
                    pa.array(
                        col.to_numpy(
                            dtype=np.float64 if f.type == pa.float64() else np.float32
                        ),
                        type=f.type,
                        from_pandas=True,
                    )
                )
        out[c] = pa.Table.from_arrays(arrays, schema=schema)
    return out


# ---- shards -------------------------------------------------------------------------------------------------------------
def source_family(key):
    """Value of the ``family`` column for a GPS-RO cache key, None for any other key."""
    if "/I/U/T/" in key and "jp-jma" in key:
        return "iut_" + key.split("/")[-2].lower()
    if "metop-sga1/ro/" in key:
        return "sga1"
    if "/gras/" in key:
        return "gras_" + ("b" if "metop-b" in key else "c")
    if "gnos-2/" in key:
        return "gnos"
    if "lemur-2/stratos/" in key:
        return "lemur"
    return None


def work(file):
    try:
        data = shards.read_payload(file)
        return decode_file(
            data, shards.arrival_time(file), file.key, source_family(file.key)
        ), None
    except Exception as error:
        return None, f"{file.key} {error!r}"


def main():
    args = shards.parse_decoder_arguments(
        shards.decoder_arguments(__doc__.split("\n")[0])
    )
    files = [f for f in shards.read_index(args.shard_dirs) if source_family(f.key)]
    frames, errors = [], []
    for frame, error in shards.decode_parallel(work, files, args.workers, chunksize=8):
        if error:
            errors.append(error)
        elif len(frame):
            frames.append(frame)
    out = f"{args.rows_dir}/gpsro_{args.tag}.parquet"
    rows = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=COLUMNS + EXTRA)
    )
    rows.to_parquet(out, index=False)
    print(
        f"{len(rows)} rows, {rows['occ_id'].nunique()} occultations from {len(files)} files -> {out}",
        flush=True,
    )
    print(rows.groupby("family").size().to_string(), flush=True)
    print("errors", len(errors), errors[:5], flush=True)


if __name__ == "__main__":
    main()
