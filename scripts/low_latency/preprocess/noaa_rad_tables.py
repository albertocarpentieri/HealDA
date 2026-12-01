# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HealDA satellite tables from NOAA's radiance dumps.

Usage:
    python -m scripts.low_latency.preprocess.noaa_rad_tables one YYYYMMDDHH SENSOR \
        --kind {gfs,gdas} --dump-dir DUMPS --cache-dir CACHE --out OUT [--workers N]
    python -m scripts.low_latency.preprocess.noaa_rad_tables all \
        --kind {gfs,gdas} --dump-dir DUMPS --cache-dir CACHE --out OUT [--processes N]

``one`` builds the table of one cycle and sensor (atms, amsua, mhs, iasi, cris); ``all``
builds, in parallel processes, every cycle and sensor whose dump is under DUMPS and
whose table is not built yet.

``DUMPS/<YYYYMMDD>/<kind>.t<HH>z.<product>.tm00.bufr_d`` (download_noaa_dumps.sh) is
linked at the cache path of earth2studio's NNJAObsSat, which decodes it (IR sounders at
the ir32 channels, window cycle +-3 h); healda's e2s_nnja adapter turns the frame into
the table ``DAModel.run_analysis(satellite_tables={sensor: {cycle: table}})`` takes.
The GDAS and GFS-cutoff dumps need separate ``--cache-dir`` (see noaa_dumps).
Writes ``OUT/<sensor>/<YYYYMMDDHH>.parquet`` and a ``.json`` of counts next to it.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import timedelta

import pandas as pd

from scripts.low_latency.preprocess import noaa_dumps

IR_CHANNELS = "ir32"
# The IR dumps take about 10 times the memory of the microwave ones: a job of these
# sensors holds this many of the `all` mode's process slots.
SLOTS = {"iasi": 3, "cris": 4}


def table_path(out, cycle_text, sensor):
    return f"{out}/{sensor}/{cycle_text}.parquet"


def build(kind, cycle_text, sensor, dump_dir, cache_dir, out, workers):
    cache_dir = noaa_dumps.use_cache(cache_dir, kind)
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from earth2studio.data import NNJAObsSat

    from healda.observations.adapters import e2s_nnja
    from healda.observations.preprocessing.ir_spectral import ir_channel_preset

    started = time.time()
    cycle = pd.to_datetime(cycle_text, format="%Y%m%d%H")
    dump = noaa_dumps.dump_path(
        dump_dir, kind, cycle, noaa_dumps.RADIANCE_PRODUCTS[sensor]
    )
    channels = ir_channel_preset(IR_CHANNELS)
    source = NNJAObsSat(
        sensor_indices={sensor: channels[sensor]} if sensor in channels else None,
        time_tolerance=(timedelta(hours=-3), timedelta(hours=3)),
        cache=True,
        decode_workers=workers,
        async_timeout=3600,
        layout="long",
    )
    # earth2studio's cache layout: the file of a URI is at local_path(URI).
    cached = source.local_path(
        source._build_satellite_uri(cycle.to_pydatetime(), sensor)
    )
    noaa_dumps.link_dump(dump, cached, cache_dir)

    variable = e2s_nnja.SAT_VARIABLE.get(sensor, sensor)
    frame = source(cycle.to_pydatetime(), [variable])
    long_rows = len(frame)
    tables = e2s_nnja.analysis_tables_long(
        sat=frame, sensors=[sensor], ir_channels=IR_CHANNELS
    )["satellite_tables"][sensor]
    del frame
    stats = {
        "kind": kind,
        "cycle": cycle_text,
        "sensor": sensor,
        "variable": variable,
        "dump_bytes": os.path.getsize(dump),
        "long_rows": long_rows,
        "rows_by_cycle_key": {
            f"{key:%Y%m%d%H}": table.num_rows for key, table in tables.items()
        },
        "rows": 0,
        "rows_by_platform": {},
    }
    path = table_path(out, cycle_text, sensor)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = tables.get(cycle)
    if table is not None:
        counts = pc.value_counts(table["platform_id"]).to_pylist()
        stats["rows"] = table.num_rows
        stats["rows_by_platform"] = {str(c["values"]): c["counts"] for c in counts}
        stats["schema"] = [[f.name, str(f.type)] for f in table.schema]
        pq.write_table(table, path + ".tmp")
        os.replace(path + ".tmp", path)
    stats["seconds"] = round(time.time() - started)
    with open(path.replace(".parquet", ".json"), "w") as f:
        json.dump(stats, f)
    print(
        f"DONE {kind} {cycle_text} {sensor} rows={stats['rows']} "
        f"platforms={stats['rows_by_platform']} keys={stats['rows_by_cycle_key']} "
        f"{stats['seconds']}s",
        flush=True,
    )


def pending(kind, dump_dir, out):
    sensor_of = {v: k for k, v in noaa_dumps.RADIANCE_PRODUCTS.items()}
    jobs = []
    for path in sorted(glob.glob(f"{dump_dir}/????????/{kind}.t??z.*.tm00.bufr_d")):
        day = os.path.basename(os.path.dirname(path))
        _, hour, product = os.path.basename(path).split(".", 2)
        if product not in sensor_of:
            continue
        cycle, sensor = day + hour[1:3], sensor_of[product]
        if not os.path.exists(
            table_path(out, cycle, sensor).replace(".parquet", ".json")
        ):
            jobs.append((cycle, sensor))
    return jobs


def run_all(args):
    logs = f"{args.out}/logs"
    os.makedirs(logs, exist_ok=True)
    todo = pending(args.kind, args.dump_dir, args.out)
    todo.sort(key=lambda job: (SLOTS.get(job[1], 1), job[0]))
    running, failed = {}, []
    while todo or running:
        for job, (process, _) in list(running.items()):
            if process.poll() is not None:
                del running[job]
                if process.returncode != 0:
                    failed.append(job)
                    print(f"FAILED {job} rc={process.returncode}", flush=True)
        for job in list(todo):
            slots = SLOTS.get(job[1], 1)
            if running and sum(s for _, s in running.values()) + slots > args.processes:
                continue
            todo.remove(job)
            command = [
                sys.executable,
                "-m",
                "scripts.low_latency.preprocess.noaa_rad_tables",
                "one",
                *job,
                *("--kind", args.kind, "--dump-dir", args.dump_dir),
                *("--cache-dir", args.cache_dir, "--out", args.out),
                *("--workers", str(args.workers)),
            ]
            with open(f"{logs}/{job[0]}_{job[1]}.txt", "w") as log:
                process = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT
                )
            running[job] = (process, slots)
            print(f"START {job}", flush=True)
        time.sleep(20 if running else 0)
    print(f"finished, failed={sorted(failed)}", flush=True)
    sys.exit(1 if failed else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["one", "all"])
    parser.add_argument("cycle", nargs="?", help="YYYYMMDDHH (mode one)")
    parser.add_argument(
        "sensor", nargs="?", choices=sorted(noaa_dumps.RADIANCE_PRODUCTS)
    )
    parser.add_argument("--kind", choices=("gfs", "gdas"), required=True)
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument(
        "--cache-dir", required=True, help="earth2studio cache of this dump kind only"
    )
    parser.add_argument("--out", required=True, help="directory of the tables")
    parser.add_argument("--workers", type=int, default=8, help="decode workers per job")
    parser.add_argument(
        "--processes", type=int, default=12, help="process slots of mode all"
    )
    args = parser.parse_args()
    if args.mode == "all":
        run_all(args)
    elif not (args.cycle and args.sensor):
        parser.error("mode one needs a cycle and a sensor")
    else:
        build(
            args.kind,
            args.cycle,
            args.sensor,
            args.dump_dir,
            args.cache_dir,
            args.out,
            args.workers,
        )


if __name__ == "__main__":
    main()
