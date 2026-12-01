# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List and download GOES-R and Himawari derived motion wind files from NOAA's public S3 buckets.

GOES-19 / GOES-18: buckets noaa-goes19 / noaa-goes18, products ABI-L2-DMWF (full disk cloud-top winds, one file per
band per hourly scan) and ABI-L2-DMWVF (clear-sky water vapour winds), keys <product>/<YYYY>/<DOY>/<HH>/...nc.
Himawari-9: bucket noaa-himawari9, keys AHI-L2-FLDK-Winds/<YYYY>/<MM>/<DD>/<HHMM>/NDMW-AHI-C<band><CT|CS>_...nc, one
directory per 10 minute scan.

Files land in <out>/<sat>/<key>. <out>/index.tsv keeps (sat, key, size, last_modified) for every listed object; the S3
LastModified is the arrival time of the file. Existing files of the listed size are not downloaded again.

Usage:
    python -m scripts.low_latency.download.download_geo_winds --start 2026-11-28T18 --end 2026-11-30T09 --out raw --himawari-minutes 0
"""

import argparse
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

BUCKETS = {
    "goes19": "noaa-goes19",
    "goes18": "noaa-goes18",
    "himawari9": "noaa-himawari9",
}
GOES_PRODUCTS = ("ABI-L2-DMWF", "ABI-L2-DMWVF")
HIMAWARI_PREFIX = "AHI-L2-FLDK-Winds"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
INDEX_COLUMNS = ("sat", "key", "size", "last_modified")


def fetch(url, retries=5, timeout=120):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                raise
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)


def list_prefix(bucket, prefix):
    """All objects under a prefix as (key, size, last_modified)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(
            fetch(f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(q)}")
        )
        for c in root.iter(NS + "Contents"):
            out.append(
                (
                    c.find(NS + "Key").text,
                    int(c.find(NS + "Size").text),
                    c.find(NS + "LastModified").text,
                )
            )
        token = root.findtext(NS + "NextContinuationToken")
        if not token:
            return out


def prefixes(sat, start, end, himawari_minutes):
    """Scan directories of one satellite whose scan start lies in [start, end)."""
    out = []
    if sat.startswith("goes"):
        t = start.replace(minute=0, second=0, microsecond=0)
        while t < end:
            out += [f"{p}/{t:%Y}/{t:%j}/{t:%H}/" for p in GOES_PRODUCTS]
            t += timedelta(hours=1)
    else:
        t = start.replace(minute=start.minute // 10 * 10, second=0, microsecond=0)
        while t < end:
            if t >= start and (
                himawari_minutes is None or t.minute in himawari_minutes
            ):
                out.append(f"{HIMAWARI_PREFIX}/{t:%Y}/{t:%m}/{t:%d}/{t:%H%M}/")
            t += timedelta(minutes=10)
    return out


def download(bucket, key, size, dest):
    """Returns 'have', 'got' or an error string."""
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return "have"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    try:
        data = fetch(
            f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}", timeout=600
        )
        if len(data) != size:
            return f"size mismatch {len(data)} != {size}"
        with open(part, "wb") as f:
            f.write(data)
        os.replace(part, dest)
        return "got"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def read_index(path):
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            next(f, None)
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 4:
                    rows[(p[0], p[1])] = (int(p[2]), p[3])
    return rows


def write_index(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\t".join(INDEX_COLUMNS) + "\n")
        for (sat, key), (size, lm) in sorted(rows.items()):
            f.write(f"{sat}\t{key}\t{size}\t{lm}\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--start", required=True, help="first scan start, UTC, e.g. 2026-11-28T18"
    )
    ap.add_argument("--end", required=True, help="end of the range (exclusive), UTC")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--sats", default="goes19,goes18,himawari9")
    ap.add_argument(
        "--himawari-minutes",
        default=None,
        help="comma list of scan start minutes to keep for Himawari (e.g. 0 = hourly); default all six",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--list-only", action="store_true", help="write the index, download nothing"
    )
    a = ap.parse_args(argv)
    start, end = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    minutes = (
        None
        if a.himawari_minutes is None
        else {int(m) for m in a.himawari_minutes.split(",")}
    )
    os.makedirs(a.out, exist_ok=True)
    index_path = os.path.join(a.out, "index.tsv")
    index = read_index(index_path)

    jobs = [
        (sat, p)
        for sat in a.sats.split(",")
        for p in prefixes(sat, start, end, minutes)
    ]
    found = []
    with ThreadPoolExecutor(a.workers) as ex:
        for (sat, _), objs in zip(
            jobs, ex.map(lambda j: list_prefix(BUCKETS[j[0]], j[1]), jobs)
        ):
            found += [(sat, k, s, lm) for k, s, lm in objs if k.endswith(".nc")]
    for sat, k, s, lm in found:
        index[(sat, k)] = (s, lm)
    write_index(index_path, index)
    for sat in a.sats.split(","):
        sel = [f for f in found if f[0] == sat]
        print(
            f"{sat}: {len(sel)} files, {sum(f[2] for f in sel) / 1e9:.2f} GB",
            flush=True,
        )
    if a.list_only:
        return 0

    def work(f):
        sat, k, s, _ = f
        return f, download(BUCKETS[sat], k, s, os.path.join(a.out, sat, k))

    counts, errors = {"have": 0, "got": 0}, []
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (f, r) in enumerate(ex.map(work, found), 1):
            if r in counts:
                counts[r] += 1
            else:
                errors.append((f[1], r))
                print(f"FAILED {f[1]}: {r}", flush=True)
            if n % 100 == 0:
                print(f"{n}/{len(found)}", flush=True)
    print(
        f"downloaded {counts['got']}, already present {counts['have']}, failed {len(errors)}",
        flush=True,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
