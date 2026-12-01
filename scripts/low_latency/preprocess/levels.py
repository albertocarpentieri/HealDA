# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn decoded WIS2 reports into PrepBUFR-style report levels (one row per level and report type).

Report types follow NCEP: land SYNOP mass/wind 181/281, marine (ship and buoy) 180/280, radiosonde mass/wind 120/220,
AMDAR temperature/wind 131/231. Rows are in the PrepBUFR archive's units: hPa, degrees C and mg/kg, converted here from
the Pa, K and kg/kg of BUFR.
"""

import math
import re

NAN = float("nan")
G, RD = 9.80665, 287.05

# Cache-bucket topic families (see shards.family) and the report class each becomes.
LAND = {
    "weather/surface-based-observations/synop",
    "gts:ISA",
    "gts:ISN",
    "gts:ISM",
    "gts:ISI",
}
MARINE = {
    "weather/surface-based-observations/ship",
    "ocean/surface-based-observations/moored-buoys-and-moorings",
    "ocean/surface-based-observations/drifting-buoys",
    "gts:ISS",
    "gts:IOB",
}
SONDE = {
    "weather/surface-based-observations/temp",
    "weather/surface-based-observations/temp-ship",
    "gts:IUS",
    "gts:IUK",
}
AIRCRAFT = {"gts:IUA"}
# Mesonet and other non-WMO-network publishers; excluded unless asked for.
MESONET_CENTRES = {"us-noaa-synoptic"}
SURFACE_FLAG = 131072  # BUFR 0-08-042 bit 1 (surface)


def es_pa(t_k):
    return 611.2 * math.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def q_from_td(td_k, p_pa):
    e = es_pa(td_k)
    return 0.622 * e / (p_pa - 0.378 * e)


def q_from_rh(rh_pct, t_k, p_pa):
    e = rh_pct / 100.0 * es_pa(t_k)
    return 0.622 * e / (p_pa - 0.378 * e)


def specific_humidity(t, td, rh, p):
    if t is None or p is None or p <= 0:
        return None
    if td is not None and td <= t + 0.5:
        return q_from_td(min(td, t), p)
    if rh is not None and 0 < rh <= 100:
        return q_from_rh(rh, t, p)
    return None


def station_pressure_from_mslp(mslp, elev, t):
    """Invert the standard reduction to mean sea level with a 6.5 K/km lapse, for stations below 800 m."""
    if mslp is None or elev is None or elev > 800:
        return None
    t0 = (t if t is not None else 288.15) + 0.0065 * elev
    return mslp * (1.0 - 0.0065 * elev / t0) ** 5.257


def std_atmosphere_pressure(alt_m):
    """Pressure (Pa) of the ICAO standard atmosphere at a pressure altitude."""
    if alt_m is None or not -500 <= alt_m <= 20000:
        return None
    if alt_m <= 11000:
        return 101325.0 * (1.0 - 2.25577e-5 * alt_m) ** 5.25588
    return 22632.1 * math.exp(-1.57688e-4 * (alt_m - 11000.0))


def uv(wdir, wspd):
    if wdir is None or wspd is None or not 0 <= wdir <= 360 or wspd < 0 or wspd > 150:
        return None, None
    r = math.radians(wdir)
    return -wspd * math.sin(r), -wspd * math.cos(r)


def _row(r, sid, typ, **kw):
    elev = r.get("elev")
    row = {
        "sid": sid,
        "t": r["t"],
        "lat": r["lat"],
        "lon": r["lon"],
        "elev": NAN if elev is None else elev,
        "typ": typ,
        "cat": NAN,
        "pob": NAN,
        "zob": NAN,
        "tob": NAN,
        "qob": NAN,
        "uob": NAN,
        "vob": NAN,
        "derived_p": 0,
    }
    row.update(kw)
    return row


def station_id(r, key):
    for k in ("wmo", "callsign", "buoy", "tail"):
        if r.get(k):
            return r[k]
    m = re.search(r"(?:WIGOS|BUOY|SHIP|TEMP)_([0-9A-Za-z-]+?)_", key.rsplit("/", 1)[-1])
    return m.group(1) if m else None


def surface_rows(r, sid, marine, derive_p=True):
    if marine and r.get("elev") is None:
        r = dict(r, elev=0.0)
    p, derived = r.get("p"), 0
    if p is None and derive_p:
        p = station_pressure_from_mslp(r.get("mslp"), r.get("elev"), r.get("T"))
        derived = 1 if p is not None else 0
    if p is None or not 30000 <= p <= 110000:
        return []
    mass, wind = (180, 280) if marine else (181, 281)
    out = []
    t_c = r["T"] - 273.15 if r.get("T") is not None and 180 <= r["T"] <= 340 else NAN
    q = specific_humidity(r.get("T"), r.get("Td"), r.get("RH"), p)
    out.append(
        _row(
            r,
            sid,
            mass,
            cat=0.0,
            pob=p / 100.0,
            tob=t_c,
            qob=q * 1e6 if q is not None else NAN,
            derived_p=derived,
        )
    )
    u, v = uv(r.get("wdir"), r.get("wspd"))
    if u is not None:
        out.append(
            _row(r, sid, wind, cat=0.0, pob=p / 100.0, uob=u, vob=v, derived_p=derived)
        )
    return out


THIN_LNP = 0.03  # keep a sonde level once pressure has dropped 3% since the last kept one (about 150 levels from 1000 to 10 hPa)
KEEP_FLAGS = (
    131072 | 65536 | 32768 | 16384
)  # surface, standard, tropopause, maximum wind (0-08-042)


def thin_levels(levels):
    """High-resolution soundings carry up to ~24,000 levels; GDAS carries mandatory and significant levels only."""
    kept, last = [], None
    for lv in sorted(levels, key=lambda level: -level["p"]):
        flag = int(lv["flag"]) if lv.get("flag") is not None else 0
        if last is None or flag & KEEP_FLAGS or math.log(last / lv["p"]) >= THIN_LNP:
            kept.append(lv)
            last = lv["p"]
    return kept


def sonde_rows(r, sid):
    out = []
    for lv in thin_levels(
        [level for level in r["levels"] if 1000 <= level["p"] <= 110000]
    ):
        p = lv["p"]
        flag = lv.get("flag")
        cat = 0.0 if flag is not None and int(flag) & SURFACE_FLAG else 1.0
        t, td = lv.get("T"), lv.get("Td")
        if t is not None and 150 <= t <= 340:
            q = specific_humidity(t, td, None, p) if td is not None else None
            # ZOB (geopotential height) is required: the HealDA loader drops a mass level without a height.
            gph = lv.get("gph")
            out.append(
                _row(
                    r,
                    sid,
                    120,
                    cat=cat,
                    pob=p / 100.0,
                    zob=NAN if gph is None else gph,
                    tob=t - 273.15,
                    qob=q * 1e6 if q is not None else NAN,
                )
            )
        u, v = uv(lv.get("wdir"), lv.get("wspd"))
        if u is not None:
            out.append(_row(r, sid, 220, cat=cat, pob=p / 100.0, uob=u, vob=v))
    return out


def aircraft_rows(r, sid):
    p = std_atmosphere_pressure(r.get("alt"))
    if p is None:
        return []
    out = []
    if r.get("T") is not None and 180 <= r["T"] <= 340:
        out.append(_row(r, sid, 131, pob=p / 100.0, zob=r["alt"], tob=r["T"] - 273.15))
    u, v = uv(r.get("wdir"), r.get("wspd"))
    if u is not None:
        out.append(_row(r, sid, 231, pob=p / 100.0, zob=r["alt"], uob=u, vob=v))
    return out


def report_rows(r, fam, key, derive_p=True):
    sid = station_id(r, key)
    if sid is None:
        return []
    if r["kind"] == "surface" and fam in LAND | MARINE:
        return surface_rows(r, sid, fam in MARINE, derive_p)
    if r["kind"] == "sonde" and fam in SONDE:
        return sonde_rows(r, sid)
    if r["kind"] == "aircraft" and fam in AIRCRAFT:
        return aircraft_rows(r, sid)
    return []
