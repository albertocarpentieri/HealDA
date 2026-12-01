# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Archive snapshots of the NWS hourly METAR cycle files.

https://tgftp.nws.noaa.gov/data/observations/metar/cycles/HHZ.TXT accumulates the METAR/SPECI reports of one UTC hour
and is overwritten 24 h later. Each poll fetches the files of the current hour and of the `--hours-back` hours before
it, and stores a file whenever its content changed:

    <out_dir>/<YYYYMMDD>/<HH>Z_<fetch time YYYYMMDDTHHMMSS>.TXT.gz

<YYYYMMDD> is the UTC date of the hour label at fetch time. The fetch time of the first snapshot that contains a report
is the arrival time of that report, to within the poll interval.

Usage:
    python -m scripts.low_latency.download.download_metar_nws OUT_DIR [--poll 600] [--hours-back 2] [--once]

``--once --hours-back 23`` takes one copy of all 24 files.
"""

import argparse
import gzip
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import formatdate

URL = "https://tgftp.nws.noaa.gov/data/observations/metar/cycles/{hh}Z.TXT"
USER_AGENT = "metar-cycle-archiver/1.0"


def fetch(hh, since, timeout):
    """Body of the cycle file, or None if the server reports it unchanged since `since` (epoch seconds)."""
    req = urllib.request.Request(URL.format(hh=hh), headers={"User-Agent": USER_AGENT})
    if since is not None:
        req.add_header("If-Modified-Since", formatdate(since, usegmt=True))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return None
        raise


def poll_once(out_dir, hours_back, timeout=120):
    stored = 0
    for back in range(hours_back + 1):
        label = datetime.now(timezone.utc) - timedelta(hours=back)
        hh = f"{label:%H}"
        day_dir = os.path.join(out_dir, f"{label:%Y%m%d}")
        os.makedirs(day_dir, exist_ok=True)
        # .last_<HH> holds the last stored content; its mtime is the time of the request that returned it.
        last = os.path.join(day_dir, f".last_{hh}")
        try:
            asked = time.time()
            body = fetch(
                hh, os.path.getmtime(last) if os.path.exists(last) else None, timeout
            )
        except (urllib.error.URLError, OSError) as e:
            print(
                f"{datetime.now(timezone.utc):%FT%TZ} {hh}Z fetch failed: {e}",
                flush=True,
            )
            continue
        if not body:
            continue
        if os.path.exists(last):
            with open(last, "rb") as f:
                if f.read() == body:
                    continue
        fetched = datetime.now(timezone.utc)
        name = os.path.join(day_dir, f"{hh}Z_{fetched:%Y%m%dT%H%M%S}.TXT.gz")
        with open(name + ".part", "wb") as f:
            f.write(gzip.compress(body))
        os.replace(name + ".part", name)
        with open(last + ".part", "wb") as f:
            f.write(body)
        os.replace(last + ".part", last)
        os.utime(last, (asked, asked))
        stored += 1
        print(f"{fetched:%FT%TZ} {hh}Z stored {len(body)} bytes -> {name}", flush=True)
    return stored


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Archive snapshots of the NWS hourly METAR cycle files."
    )
    ap.add_argument("out_dir")
    ap.add_argument(
        "--poll", type=float, default=600.0, help="seconds between polls (default 600)"
    )
    ap.add_argument(
        "--hours-back",
        type=int,
        default=2,
        help="hours before the current one to fetch as well (default 2)",
    )
    ap.add_argument("--once", action="store_true", help="one pass, then exit")
    args = ap.parse_args(argv)
    if not 0 <= args.hours_back <= 23:
        ap.error("--hours-back must be within 0..23")
    while True:
        started = time.time()
        poll_once(args.out_dir, args.hours_back)
        if args.once:
            return 0
        time.sleep(max(0.0, args.poll - (time.time() - started)))


if __name__ == "__main__":
    sys.exit(main())
