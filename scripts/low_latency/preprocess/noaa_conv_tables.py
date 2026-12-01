# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HealDA conventional, GPS-RO and satellite wind tables of one cycle from NOAA's dumps.

Usage:
    python -m scripts.low_latency.preprocess.noaa_conv_tables {conv,satwnd} YYYYMMDDHH \
        --kind {gfs,gdas,archive} --cache-dir CACHE --out OUT [--dump-dir DUMPS] \
        [--workers N]

``--kind gfs`` reads the GFS-cutoff dump and ``--kind gdas`` the GDAS dump, both from
``DUMPS/<YYYYMMDD>/<kind>.t<HH>z.<product>`` as download_noaa_dumps.sh writes them.
``--kind archive`` has earth2studio download the GDAS dump from NOAA's archive, which
holds a cycle about two days after it and includes the restricted aircraft reports
that the NOMADS files leave out.

Each kind needs its own ``--cache-dir`` (see noaa_dumps). The files are decoded by
earth2studio's NNJAObsConv and NNJAObsSatwnd and restated by healda's e2s_nnja adapter.
Writes ``OUT/prepbufr/<YYYYMMDDHH>.parquet`` and ``OUT/gpsro/<YYYYMMDDHH>.parquet`` for
``conv``, ``OUT/satwnd/<YYYYMMDDHH>.parquet`` for ``satwnd``.
"""

import argparse
from datetime import timedelta

import pandas as pd

from scripts.low_latency.preprocess import noaa_dumps, tables

WINDOW = (timedelta(hours=-3), timedelta(hours=3))
ROUTES = {"conv": ("prepbufr", "gpsro"), "satwnd": ("satwnd",)}


def build(stream, cycle, kind, cache_dir, dump_dir, out, workers):
    cache_dir = noaa_dumps.use_cache(cache_dir, kind)
    from earth2studio.data import NNJAObsConv, NNJAObsSatwnd

    from healda.observations.adapters import e2s_nnja

    options = dict(
        time_tolerance=WINDOW,
        cache=True,
        decode_workers=workers,
        async_timeout=3600,
        layout="long",
    )
    if stream == "conv":
        source = NNJAObsConv(
            original_event=True, exclude_message_types=("SATWND",), **options
        )
        variables = ["u", "v", "q", "t", "pres", "gps", "gps_refractivity"]
    else:
        source = NNJAObsSatwnd(**options)
        variables = ["u", "v"]
    if kind != "archive":
        for route in ROUTES[stream]:
            dump = noaa_dumps.dump_path(
                dump_dir, kind, cycle, noaa_dumps.CONVENTIONAL_PRODUCTS[route]
            )
            # earth2studio's cache layout: the file of a URI is at local_path(URI).
            cached = source.local_path(source._build_uri(route, cycle.to_pydatetime()))
            noaa_dumps.link_dump(dump, cached, cache_dir)
    frame = source(cycle.to_pydatetime(), variables)
    if stream == "conv":
        result = e2s_nnja.analysis_tables_long(conv=frame, ir_channels=None)
    else:
        result = e2s_nnja.analysis_tables_long(satwnd=frame, ir_channels=None)
    rows = {}
    for argument, cycle_tables in result.items():
        family = argument.removesuffix("_tables")
        table = cycle_tables.get(cycle)
        if table is not None:
            tables.write_cycle_tables({cycle: table}, f"{out}/{family}")
            rows[family] = table.num_rows
    print(f"{stream} {kind} {cycle:%Y%m%d%H} rows={rows}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stream", choices=sorted(ROUTES))
    parser.add_argument("cycle", help="YYYYMMDDHH")
    parser.add_argument("--kind", choices=noaa_dumps.KINDS, required=True)
    parser.add_argument(
        "--cache-dir", required=True, help="earth2studio cache of this dump kind only"
    )
    parser.add_argument("--dump-dir", help="output of download_noaa_dumps.sh")
    parser.add_argument("--out", required=True, help="directory of the tables")
    parser.add_argument("--workers", type=int, default=16, help="decode workers")
    args = parser.parse_args()
    if args.kind != "archive" and not args.dump_dir:
        parser.error(f"--kind {args.kind} needs --dump-dir")
    cycle = pd.to_datetime(args.cycle, format="%Y%m%d%H")
    build(
        args.stream,
        cycle,
        args.kind,
        args.cache_dir,
        args.dump_dir,
        args.out,
        args.workers,
    )


if __name__ == "__main__":
    main()
