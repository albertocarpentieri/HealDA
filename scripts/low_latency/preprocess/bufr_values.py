# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Value-level decode of WIS2 BUFR reports: surface (SYNOP, ship, buoy), TEMP soundings and aircraft (AMDAR).

One BUFR subset is one report. Associated-field entries (empty name, same id as the field they qualify) are skipped,
because they repeat the id of year, month, latitude and so on with a value of 0.
"""

import struct
from datetime import datetime

import numpy as np


def split_messages(data):
    pos = 0
    while True:
        i = data.find(b"BUFR", pos)
        if i < 0 or i + 8 > len(data):
            return
        n = struct.unpack(">I", b"\x00" + data[i + 4 : i + 7])[0]
        if n < 8 or i + n > len(data):
            return
        yield data[i : i + n]
        pos = i + n


def _text(v):
    if isinstance(v, (bytes, bytearray)):
        b = bytes(v)
        if not b or all(c in (0xFF, 0) for c in b):
            return None
        s = "".join(chr(c) for c in b if 32 <= c < 127).strip()
        return s or None
    return v


def _num(v):
    if v is None or isinstance(v, (bytes, bytearray)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


class _Subset:
    def __init__(self, descriptors, values):
        pairs = [
            (d.id, v)
            for d, v in zip(descriptors, values)
            if getattr(d, "name", "") != ""
        ]
        self.ids = [p[0] for p in pairs]
        self.vals = [p[1] for p in pairs]

    def first(self, *codes):
        for i, v in zip(self.ids, self.vals):
            if i in codes and v is not None:
                return v
        return None

    def num(self, *codes):
        return _num(self.first(*codes))

    def wind(self, start=0, stop=None):
        """First wind direction and speed pair, direction followed by speed within three entries."""
        stop = len(self.ids) if stop is None else stop
        for k in range(start, stop):
            if self.ids[k] == 11001 and _num(self.vals[k]) is not None:
                for j in range(k + 1, min(k + 4, stop)):
                    if self.ids[j] == 11002 and _num(self.vals[j]) is not None:
                        return _num(self.vals[k]), _num(self.vals[j])
        return None, None

    def time(self):
        y, mo, d, h = (self.num(4001), self.num(4002), self.num(4003), self.num(4004))
        if None in (y, mo, d, h) or not 2000 <= y <= 2100:
            return None
        mi, s = self.num(4005) or 0.0, self.num(4006) or 0.0
        try:
            dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
        except ValueError:
            return None
        return np.datetime64(dt, "s").astype("int64").item() * 1.0

    def position(self):
        lat, lon = self.num(5001, 5002), self.num(6001, 6002)
        if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 360:
            return None, None
        return lat, lon


# Descriptors that belong to one sounding level (0-08-042 block of template 3 09 052 and relatives).
LEVEL_IDS = {4086, 7004, 10009, 5015, 6015, 12101, 12103, 11001, 11002, 11061, 11062}


def _kind(s: _Subset) -> str:
    if s.ids.count(7004) >= 2 and 8042 in s.ids:
        return "sonde"
    if 7010 in s.ids or 8009 in s.ids:
        return "aircraft"
    return "surface"


def parse_subset(descriptors, values):
    s = _Subset(descriptors, values)
    t = s.time()
    lat, lon = s.position()
    if t is None or lat is None:
        return None
    kind = _kind(s)
    r = {"kind": kind, "t": t, "lat": lat, "lon": lon % 360.0}
    block, stn = s.num(1001), s.num(1002)
    if block is not None and stn is not None:
        r["wmo"] = f"{int(block):02d}{int(stn):03d}"
    for key, codes in (
        ("callsign", (1011,)),
        ("buoy", (1087,)),
        ("tail", (1008, 1006)),
    ):
        v = _text(s.first(*codes))
        if v is not None:
            r[key] = v if isinstance(v, str) else str(int(v))
    if kind == "surface":
        r.update(
            elev=s.num(7030) if s.num(7030) is not None else s.num(7031),
            p=s.num(10004),
            mslp=s.num(10051),
            T=s.num(12101),
            Td=s.num(12103),
            RH=s.num(13003),
        )
        r["wdir"], r["wspd"] = s.wind()
    elif kind == "aircraft":
        r.update(
            alt=s.num(7010) if s.num(7010) is not None else s.num(10053),
            alt_is_flight_level=s.num(7010) is not None,
            T=s.num(12101),
        )
        r["wdir"], r["wspd"] = s.wind()
    else:
        r["elev"] = s.num(7030)
        levels, cur = [], None
        started = False
        for i, v in zip(s.ids, s.vals):
            if i == 8042:
                started = True
                cur = {"flag": _num(v)}
                levels.append(cur)
                continue
            if not started:
                continue
            if i == 7004:
                if cur is None or "p" in cur:
                    cur = {}
                    levels.append(cur)
                cur["p"] = _num(v)
            elif cur is not None:
                if i == 10009 and "gph" not in cur:
                    cur["gph"] = _num(v)
                elif i == 12101 and "T" not in cur:
                    cur["T"] = _num(v)
                elif i == 12103 and "Td" not in cur:
                    cur["Td"] = _num(v)
                elif i == 11001 and "wdir" not in cur:
                    cur["wdir"] = _num(v)
                elif i == 11002 and "wspd" not in cur:
                    cur["wspd"] = _num(v)
        r["levels"] = [level for level in levels if level.get("p")]
    return r


def decode_message(message: bytes, decoder):
    m = decoder.process(message)
    td = m.template_data.value
    out = []
    for ds, vs in zip(
        td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets
    ):
        r = parse_subset(ds, vs)
        if r is not None:
            out.append(r)
    return out
