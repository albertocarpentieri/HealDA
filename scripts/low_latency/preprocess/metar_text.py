# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-text METAR/SPECI bulletin parser (WMO SA/SP bulletins as published by kr-kma on weather/aviation/metar).

Returns dicts with icao, day, hour, minute, wdir, wspd (m/s), T, Td (K), qnh (Pa). Fields that are absent are None.
"""

import re

KT = 0.514444
_HDR = re.compile(r"\b(METAR|SPECI)\s+(?:COR\s+)?([A-Z]{4})\s+(\d{2})(\d{2})(\d{2})Z\b")
_WIND = re.compile(r"\b(VRB|\d{3})(\d{2,3})(?:G\d{2,3})?(KT|MPS)\b")
_TD = re.compile(r"(?<![\w/])(M?\d{2})/(M?\d{2})?(?![\w/])")
_Q = re.compile(r"\bQ(\d{4})\b")
_A = re.compile(r"\bA(\d{4})\b")


def _t(s):
    return (
        None
        if s is None
        else (-1.0 if s.startswith("M") else 1.0) * float(s.lstrip("M"))
    )


def parse_bulletin(text):
    """Split a bulletin into individual reports (separated by '=') and parse each."""
    out = []
    for part in re.split(r"=", text):
        part = " ".join(part.split())
        m = _HDR.search(part)
        if not m or " NIL" in part[m.end() : m.end() + 6]:
            continue
        body = part[m.end() :]
        r = {
            "icao": m.group(2),
            "day": int(m.group(3)),
            "hour": int(m.group(4)),
            "minute": int(m.group(5)),
            "wdir": None,
            "wspd": None,
            "T": None,
            "Td": None,
            "qnh": None,
            "speci": m.group(1) == "SPECI",
        }
        w = _WIND.search(body)
        if w:
            r["wspd"] = float(w.group(2)) * (KT if w.group(3) == "KT" else 1.0)
            r["wdir"] = None if w.group(1) == "VRB" else float(w.group(1))
            if w.group(1) == "VRB":
                r["vrb"] = True
        # temperature group comes after the weather and cloud groups; take the last match before the pressure group
        q = _Q.search(body) or _A.search(body)
        head = body[: q.start()] if q else body
        tds = _TD.findall(head)
        if tds:
            a, b = tds[-1]
            r["T"], r["Td"] = _t(a) + 273.15, (None if not b else _t(b) + 273.15)
        if q:
            r["qnh"] = (
                float(q.group(1)) * 100.0
                if q.re is _Q
                else float(q.group(1)) / 100.0 * 3386.389
            )
        out.append(r)
    return out
