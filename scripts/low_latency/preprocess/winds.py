# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Satellite-derived winds (AMV) and wind-profile reports of WIS2 shards -> HealDA SATWND / PrepBUFR tables.

Usage:
    python -m scripts.low_latency.preprocess.winds SHARD_DIR... --rows-dir ROWS [--tag TAG] [--workers N]

Two products.
 * AMV  : GTS IUV (EUMETSAT MPEF Meteosat winds via the GTS gateways) and int-eumetsat Metop AVHRR winds
          (eps_o_amv_l2 single satellite; l2d dual and l2t triple satellite products are decoded but carry SAID 852/853 which
          NCEP's SATWND typing does not know, so they are kept in the rows with null type and excluded from tables by default).
          Output: the satwnd archive schema (see SATWND_SCHEMA). Rows: ROWS/satwnd_<tag>.parquet.
 * profiles: wind profilers (GTS IUP, weather/surface-based-observations/wind-profile-radar) -> TYP 228;
          pilot balloons (GTS IUJ, IUW, wind-profile) -> TYP 221; high-resolution radiosondes (IUX, IUD) -> 120/220.
          Output: PrepBUFR schema via tables.prepbufr_tables. Rows: ROWS/profile_<tag>.parquet.

decode_amv_message / decode_profile_message take one BUFR message and a pybufrkit Decoder.
decode_file(key, data, arrival) dispatches on the cache key and returns ('satwnd'|'profile', list of row dicts, ...).
tables_at(cutoff, cycles, frame, product) builds {cycle: pyarrow.Table} from the rows of load_rows(rows_dir, product).
"""

import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa

from healda.observations.preprocessing.sat_helpers import hpx_nest_pixels
from scripts.low_latency.preprocess import bufr_values as bv
from scripts.low_latency.preprocess import levels as lv
from scripts.low_latency.preprocess import shards
from scripts.low_latency.preprocess import tables as tb

NAN = float("nan")

SATWND_SCHEMA = pa.schema(
    [
        ("time_utc", pa.timestamp("ns")),
        ("da_window", pa.timestamp("ns")),
        ("cycle", pa.timestamp("ns")),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("hpx4096_nest", pa.uint32()),
        ("wind_u_derived", pa.float64()),
        ("wind_v_derived", pa.float64()),
        ("assigned_pressure", pa.float64()),
        ("satellite_id", pa.uint32()),
        ("wind_computation_method", pa.uint32()),
        ("ncep_dump_subtype", pa.string()),
        ("sdmedit_wind_quality_mark", pa.uint32()),
        ("satellite_zenith_angle", pa.float64()),
        ("gsi_observation_type", pa.uint16()),
        ("gsi_internal_subtype", pa.uint8()),
        ("gsi_type_mapping_tier", pa.string()),
    ]
)
ARCHIVE_HPX_LEVEL = 12

# ---- GSI typing (a subset of the rules in healda.observations.preprocessing.satwnd_gsi_types) ------------------------------
METEOSAT = (50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 70, 71)
AVHRR = (3, 4, 5, 206, 207, 208, 209, 223, 225, 226)
DIRECT = "1-direct-gsi-sattab"
# subset -> (swcms, saids, report type, processing case)
RULES = {
    "NC005067": ((1,), METEOSAT, 253, 2),
    "NC005068": ((2,), METEOSAT, 243, 2),
    "NC005069": ((3, 4, 5), METEOSAT, 254, 2),
    "NC005081": ((1,), AVHRR, 244, 10),
}
# As of late 2026 NOAA's SATWND dump types MPEF Meteosat winds with the NC005067-69 (processing case 2) templates; SWCM
# selects the template.
MPEF_SUBSET = {
    1: "NC005067",
    2: "NC005068",
    3: "NC005069",
    4: "NC005069",
    5: "NC005069",
}


def gsi_type(subset, said, swcm):
    r = RULES.get(subset)
    if r is None or said is None or swcm is None:
        return None, None, None
    methods, saids, typ, case = r
    if int(swcm) in methods and int(said) in saids:
        return typ, case, DIRECT
    return None, None, None


# ---- AMV decoding -------------------------------------------------------------------------------------------------------
def _num(v):
    return bv._num(v)


def _epoch(items):
    y, mo, d, h = (items.get(4001), items.get(4002), items.get(4003), items.get(4004))
    if None in (y, mo, d, h) or not 2000 <= y <= 2100:
        return None
    mi, s = items.get(4005) or 0.0, items.get(4006) or 0.0
    try:
        dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
    except ValueError:
        return None
    return np.datetime64(dt, "s").astype("int64").item() * 1.0


def parse_amv_subset(descriptors, values):
    """One AMV subset -> dict. Main-level fields are the first occurrence of each descriptor before the first replication
    factor (31001); QI comes from the AMVQIC sequence (GNAPS 1044 followed by percent confidence 33007)."""
    first = {}
    qi = {}
    gnaps = None
    in_head = True
    for d, v in zip(descriptors, values):
        if getattr(d, "name", "") == "":
            continue
        i = d.id
        if i == 31001:
            in_head = False
            continue
        if in_head and i not in first:
            first[i] = _num(v)
        if i == 1044:
            gnaps = _num(v)
        elif i == 33007 and gnaps is not None:
            c = _num(v)
            if c is not None and gnaps not in qi:
                qi[int(gnaps)] = c
            gnaps = None
    t = _epoch(first)
    lat, lon = first.get(5001), first.get(6001)
    if t is None or lat is None or lon is None or abs(lat) > 90 or abs(lon) > 360:
        return None
    p = first.get(7004)
    dirn, spd = first.get(11001), first.get(11002)
    u, v = lv.uv(dirn, spd) if dirn is not None and spd is not None else (None, None)
    if u is None and first.get(11003) is not None and first.get(11004) is not None:
        u, v = first[11003], first[11004]
    if u is None or p is None or p <= 0:
        return None
    return {
        "t": t,
        "lat": lat,
        "lon": lon % 360.0,
        "p": p,
        "u": u,
        "v": v,
        "said": first.get(1007),
        "swcm": first.get(2023),
        "hgt_method": first.get(2162),
        "zen": first.get(7024),
        "proc": first.get(2161),
        "qifn": qi.get(5),
        "qiy": qi.get(1),
        "ee": qi.get(2),
    }


def decode_amv_message(message, decoder):
    m = decoder.process(message)
    td = m.template_data.value
    out = []
    for ds, vs in zip(
        td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets
    ):
        r = parse_amv_subset(ds, vs)
        if r is not None:
            out.append(r)
    return out


def amv_row(r, key, arrival):
    said, swcm = r["said"], r["swcm"]
    src = "metop" if "eps_o_amv" in key else "meteosat"
    if src == "meteosat":
        subset = MPEF_SUBSET.get(int(swcm)) if swcm is not None else None
    else:
        subset = "NC005081" if swcm is not None and int(swcm) == 1 else None
    typ, case, tier = gsi_type(subset, said, swcm)
    return {
        "t": r["t"],
        "latitude": r["lat"],
        "longitude": r["lon"],
        "u": r["u"],
        "v": r["v"],
        "p": r["p"],
        "said": said,
        "swcm": swcm,
        "subset": subset,
        "zen": r["zen"],
        "typ": typ,
        "case": case,
        "tier": tier,
        "qifn": r["qifn"],
        "ee": r["ee"],
        "hgt_method": r["hgt_method"],
        "src": src,
        "variant": re.search(r"eps_o_amv_(l2[a-z]*)", key).group(1)
        if src == "metop" and re.search(r"eps_o_amv_(l2[a-z]*)", key)
        else "",
        "arrival": arrival,
        "source_key": key,
    }


def add_cycle_columns(df):
    """cycle = nearest 6 h within +-3 h (time == cycle-3h belongs to that cycle's window); da_window = cycle if time <= cycle else cycle+3h."""
    t = df["time_utc"].to_numpy("datetime64[ns]")
    hour = np.int64(3_600_000_000_000)
    cyc = ((t.view("int64") + 3 * hour) // (6 * hour) * (6 * hour)).view(
        "datetime64[ns]"
    )
    df["cycle"] = cyc
    df["da_window"] = np.where(t <= cyc, cyc, cyc + np.timedelta64(3, "h"))
    return df


def amv_frame(rows):
    """Rows from amv_row -> DataFrame with satwnd archive columns plus arrival, source_key, src, variant, qifn."""
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(df["t"], unit="s"),
            "latitude": df["latitude"].astype("float64"),
            "longitude": df["longitude"].astype("float64"),
            "wind_u_derived": df["u"].astype("float64"),
            "wind_v_derived": df["v"].astype("float64"),
            "assigned_pressure": df["p"].astype("float64"),
            "satellite_id": df["said"],
            "wind_computation_method": df["swcm"],
            "ncep_dump_subtype": df["subset"],
            "satellite_zenith_angle": df["zen"].astype("float64"),
            "gsi_observation_type": df["typ"],
            "gsi_internal_subtype": df["case"],
            "gsi_type_mapping_tier": df["tier"],
        }
    )
    out["time_utc"] = out["time_utc"].astype("datetime64[ns]")
    add_cycle_columns(out)
    out["hpx4096_nest"], valid = hpx_nest_pixels(
        out["latitude"].to_numpy(), out["longitude"].to_numpy(), ARCHIVE_HPX_LEVEL
    )
    out["hpx4096_nest"] = out["hpx4096_nest"].astype("float64").where(valid)
    out["sdmedit_wind_quality_mark"] = np.nan
    for c in ("arrival", "source_key", "src", "variant", "qifn", "ee", "hgt_method"):
        out[c] = df[c].to_numpy()
    out["arrival"] = pd.to_datetime(out["arrival"]).astype("datetime64[ns]")
    return out


def _nullable(series, typ):
    arr = pd.to_numeric(series, errors="coerce")
    return pa.array(
        arr.to_numpy(dtype="float64"), mask=~np.isfinite(arr.to_numpy(dtype="float64"))
    ).cast(typ)


def to_satwnd_table(df):
    """DataFrame with satwnd columns -> pyarrow.Table in SATWND_SCHEMA."""
    cols = {}
    for f in SATWND_SCHEMA:
        s = df[f.name]
        if pa.types.is_timestamp(f.type):
            cols[f.name] = pa.array(s.to_numpy("datetime64[ns]"), pa.timestamp("ns"))
        elif pa.types.is_string(f.type):
            cols[f.name] = pa.array(
                s.astype(object).where(s.notna(), None).to_numpy(), pa.string()
            )
        elif pa.types.is_floating(f.type):
            cols[f.name] = pa.array(s.to_numpy("float64"), pa.float64())
        else:
            cols[f.name] = _nullable(s, f.type)
    return pa.table(cols, schema=SATWND_SCHEMA)


# ---- profile decoding ---------------------------------------------------------------------------------------------------
PROFILE_RADAR = {"gts:IUP", "weather/surface-based-observations/wind-profile-radar"}
PROFILE_PILOT = {
    "gts:IUJ",
    "gts:IUW",
    "weather/surface-based-observations/wind-profile",
}
PROFILE_SONDE = {"gts:IUX", "gts:IUD"}
PROFILE_FAMILIES = PROFILE_RADAR | PROFILE_PILOT | PROFILE_SONDE
AMV_FAMILIES = {
    "gts:IUV",
    "weather/space-based-observations/metop-b/avhrr-3",
    "weather/space-based-observations/metop-c/avhrr-3",
}


def parse_profile_subset(descriptors, values, kind):
    """Radar profiler (levels start at 7007 HEIGHT) or pilot balloon (levels start at 8042; vertical coordinate 7004 pressure
    or 7009/10009 geopotential height)."""
    ids, vals = [], []
    for d, v in zip(descriptors, values):
        if getattr(d, "name", "") != "":
            ids.append(d.id)
            vals.append(v)
    s = bv._Subset(descriptors, values)
    t = s.time()
    lat, lon = s.position()
    if t is None or lat is None:
        return None
    r = {"kind": kind, "t": t, "lat": lat, "lon": lon % 360.0}
    block, stn = s.num(1001), s.num(1002)
    if block is not None and stn is not None:
        r["wmo"] = f"{int(block):02d}{int(stn):03d}"
    cs = bv._text(s.first(1011))
    if cs:
        r["callsign"] = cs
    r["elev"] = next(
        (e for e in (s.num(7030), s.num(7001), s.num(7031)) if e is not None), None
    )
    first_rep = next((k for k, i in enumerate(ids) if i in (31001, 31002)), len(ids))
    levels, cur = [], None
    for k in range(first_rep, len(ids)):
        i, v = (
            ids[k],
            bv._num(vals[k]) if not isinstance(vals[k], (bytes, bytearray)) else None,
        )
        if kind == "radar":
            if i == 7007:
                cur = {"z": v}
                levels.append(cur)
            elif cur is not None and i == 11001 and "wdir" not in cur:
                cur["wdir"] = v
            elif cur is not None and i == 11002 and "wspd" not in cur:
                cur["wspd"] = v
            elif cur is not None and i == 33002 and "qi" not in cur and "wspd" in cur:
                cur["qi"] = v
        else:
            if i == 8042:
                cur = {"flag": v}
                levels.append(cur)
            elif cur is not None:
                if i == 7004 and "p" not in cur:
                    cur["p"] = v
                elif i in (7009, 10009) and "z" not in cur:
                    cur["z"] = v
                elif i == 4086 and "dt" not in cur:
                    cur["dt"] = v
                elif i == 11001 and "wdir" not in cur:
                    cur["wdir"] = v
                elif i == 11002 and "wspd" not in cur:
                    cur["wspd"] = v
    r["levels"] = levels
    return r


def _row(r, sid, typ, **kw):
    return lv._row(r, sid, typ, **kw)


def profile_rows(r, sid):
    out = []
    elev = r.get("elev")
    for level in r["levels"]:
        u, v = lv.uv(level.get("wdir"), level.get("wspd"))
        if u is None:
            continue
        if r["kind"] == "radar":
            z = level.get("z")
            if z is None:
                continue
            p = lv.std_atmosphere_pressure(z)  # 7007 treated as height above MSL
            if p is None:
                continue
            out.append(_row(r, sid, 228, cat=4.0, pob=p / 100.0, zob=z, uob=u, vob=v))
        else:
            if level.get("p") is not None and 1000 <= level["p"] <= 110000:
                out.append(
                    _row(r, sid, 221, cat=3.0, pob=level["p"] / 100.0, uob=u, vob=v)
                )
            elif level.get("z") is not None and level.get("p") is None:
                z = level["z"]
                p = lv.std_atmosphere_pressure(
                    (elev or 0.0) + z
                )  # NCEP-style: ZOB above station, POB from standard atmosphere
                if p is None:
                    continue
                out.append(
                    _row(r, sid, 221, cat=4.0, pob=p / 100.0, zob=z, uob=u, vob=v)
                )
    return out


def decode_profile_message(message, decoder, fam, key):
    m = decoder.process(message)
    td = m.template_data.value
    rows = []
    kind = "radar" if fam in PROFILE_RADAR else "pilot"
    for ds, vs in zip(
        td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets
    ):
        if fam in PROFILE_SONDE:
            r = bv.parse_subset(ds, vs)
            if r is None or r["kind"] != "sonde":
                continue
            sid = lv.station_id(r, key)
            if sid:
                rows += lv.sonde_rows(r, sid)
            continue
        r = parse_profile_subset(ds, vs, kind)
        if r is None:
            continue
        sid = lv.station_id(r, key)
        if sid:
            rows += profile_rows(r, sid)
    return rows


_DEC = None


def decode_file(key, data, arrival):
    """Returns (product, rows, n_failed_messages, n_reports). product is 'satwnd' or 'profile'."""
    global _DEC
    if _DEC is None:
        from pybufrkit.decoder import Decoder

        _DEC = Decoder()
    fam = shards.family(key)
    rows, failed, nrep = [], 0, 0
    if fam in AMV_FAMILIES:
        if "metop" in fam and "eps_o_amv" not in key:
            return "satwnd", [], 0, 0
        for mb in bv.split_messages(data):
            try:
                rep = decode_amv_message(mb, _DEC)
            except Exception:
                failed += 1
                continue
            nrep += len(rep)
            rows += [amv_row(r, key, arrival) for r in rep]
        return "satwnd", rows, failed, nrep
    if fam in PROFILE_FAMILIES:
        for mb in bv.split_messages(data):
            try:
                rr = decode_profile_message(mb, _DEC, fam, key)
            except Exception:
                failed += 1
                continue
            for row in rr:
                row["lm"] = (pd.Timestamp(arrival) - shards.EPOCH).total_seconds()
                row["arrival"] = arrival
                row["source_key"] = key
                row["fam"] = fam
            rows += rr
            nrep += 1
        return "profile", rows, failed, nrep
    return "none", [], 0, 0


# ---- tables -------------------------------------------------------------------------------------------------------------
def load_rows(rows_dir, product):
    """Every row of ``product`` ('satwnd' or 'profile') under rows_dir."""
    fs = sorted(glob.glob(os.path.join(rows_dir, product + "_*.parquet")))
    return (
        pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        if fs
        else pd.DataFrame()
    )


def satwnd_tables_at(cutoff, cycles, frame, include_untyped=False):
    """{cycle: pyarrow.Table} in SATWND_SCHEMA with arrival <= cutoff (None = no cutoff) and obs time within +-3 h of the cycle.
    The rows already carry cycle/da_window/hpx; l2d/l2t (SAID 852/853, untyped) are dropped unless include_untyped."""
    df = frame
    if df.empty:
        return {}
    if cutoff is not None:
        df = df[df["arrival"] <= pd.Timestamp(cutoff)]
    if not include_untyped:
        df = df[df["gsi_observation_type"].notna()]
    df = df.drop_duplicates(
        [
            "time_utc",
            "latitude",
            "longitude",
            "assigned_pressure",
            "wind_u_derived",
            "wind_v_derived",
            "satellite_id",
            "wind_computation_method",
        ]
    )
    out = {}
    for c in cycles:
        c = pd.Timestamp(c)
        sel = df[df["cycle"] == c]
        out[c] = to_satwnd_table(sel.sort_values("time_utc"))
    return out


def profile_tables_at(cutoff, cycles, frame, fams=None):
    df = frame
    if df.empty:
        return {}
    if cutoff is not None:
        df = df[df["arrival"] <= pd.Timestamp(cutoff)]
    if fams is not None:
        df = df[df["fam"].isin(fams)]
    df = df.copy()
    df["lm"] = (pd.to_datetime(df["arrival"]) - shards.EPOCH).dt.total_seconds()
    df = tb.dedupe(df)
    return tb.prepbufr_tables(df, cycles=set(pd.Timestamp(c) for c in cycles))


def tables_at(cutoff, cycles, frame, product="satwnd", **kw):
    """cutoff: arrival cutoff (Timestamp, naive UTC) or None; cycles: iterable of cycle Timestamps; frame: the rows of
    load_rows(rows_dir, product); product: 'satwnd' | 'profile'."""
    cycles = [pd.Timestamp(c) for c in cycles]
    if product == "satwnd":
        return satwnd_tables_at(cutoff, cycles, frame, **kw)
    return profile_tables_at(cutoff, cycles, frame, **kw)


# ---- shards -------------------------------------------------------------------------------------------------------------
FILES_PER_TASK = 40


def work(files):
    rows = {"satwnd": [], "profile": []}
    stats = []
    for file in files:
        try:
            product, file_rows, failed, reports = decode_file(
                file.key, shards.read_payload(file), shards.arrival_time(file)
            )
        except Exception as error:
            stats.append(("error:" + repr(error)[:80], 0, 0))
            continue
        stats.append(("ok", failed, reports))
        if file_rows:
            rows[product] += file_rows
    frames = {}
    if rows["satwnd"]:
        frames["satwnd"] = amv_frame(rows["satwnd"])
    if rows["profile"]:
        frames["profile"] = pd.DataFrame(rows["profile"])
    return frames, stats


def main():
    args = shards.parse_decoder_arguments(
        shards.decoder_arguments(__doc__.split("\n")[0])
    )
    files = []
    for f in shards.read_index(args.shard_dirs):
        fam = shards.family(f.key)
        # The avhrr-3 topic also holds products other than winds.
        if fam in PROFILE_FAMILIES or (
            fam in AMV_FAMILIES and ("avhrr" not in fam or "eps_o_amv" in f.key)
        ):
            files.append(f)
    # Shuffled so the large Meteosat files spread over the tasks.
    np.random.default_rng(0).shuffle(files)
    tasks = [
        files[i : i + FILES_PER_TASK] for i in range(0, len(files), FILES_PER_TASK)
    ]
    frames, stats = {"satwnd": [], "profile": []}, []
    for task_frames, task_stats in shards.decode_parallel(
        work, tasks, args.workers, chunksize=1
    ):
        for product, frame in task_frames.items():
            frames[product].append(frame)
        stats += task_stats
    for product, parts in frames.items():
        if parts:
            out = f"{args.rows_dir}/{product}_{args.tag}.parquet"
            pd.concat(parts, ignore_index=True).to_parquet(out)
            print(f"{product}: {sum(len(p) for p in parts)} rows -> {out}", flush=True)
    stats = pd.DataFrame(stats, columns=["status", "failed", "reports"])
    print(
        f"{len(files)} files {stats['status'].value_counts().to_dict()}, {stats['failed'].sum()} failed messages, "
        f"{stats['reports'].sum()} reports",
        flush=True,
    )


if __name__ == "__main__":
    main()
