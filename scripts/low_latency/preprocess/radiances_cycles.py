# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build HealDA satellite tables per cycle from the radiance files of WIS2 shards.

Usage:
    python -m scripts.low_latency.preprocess.radiances_cycles SENSOR FIRST_CYCLE LAST_CYCLE \
        --shards SHARD_DIR... --out OUT_DIR [--reference-dir DIR] [--workers N]

SENSOR is atms, amsua, mhs, cris or all; the cycles are ISO times, every 6 h from first to last. A granule published
more than once is read from its earliest copy, and its cache arrival time is the arrival of every footprint in it.
Writes OUT_DIR/<sensor>/<YYYYMMDDHH>.parquet, the table `DAModel.run_analysis(satellite_tables=...)` takes, and
<YYYYMMDDHH>_arrival.npy, the arrival time of each table row (datetime64[ns]).

``--reference-dir`` names a directory of noaa_rad_tables output (<sensor>/<YYYYMMDDHH>.parquet). Each table is then
cast column by column to the schema of that sensor's reference table, so tables of both sources can be mixed in one
run.
"""

import argparse
import glob
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.low_latency.preprocess import radiances, shards

SENSORS = ["atms", "amsua", "mhs", "cris"]


def decode(task):
    file, sensor, lo, hi, arrival = task
    rows = radiances.decode_file((file, sensor, lo, hi))
    for row in rows:
        row["arr"] = arrival
    return rows


def tasks_for(sensor, cycle, files, index):
    lo, hi = cycle - pd.Timedelta(hours=3), cycle + pd.Timedelta(hours=3)
    g = index[(index.t0 >= lo - pd.Timedelta(minutes=5)) & (index.t0 <= hi)]
    g = g.sort_values("lm").drop_duplicates(
        ["sat", "t0"], keep="first"
    )  # earliest copy
    return [
        (files[r.position], sensor, str(lo), str(hi), np.datetime64(r.lm, "ns"))
        for r in g.itertuples()
    ]


def harmonize(table, reference_schema):
    from healda.observations.schema import SOURCE_QUALITY_FLAGS

    # A source quality flag the WIS2 file does not carry (CrIS scan_quality) is null,
    # which the loader reads as unflagged.
    flags = {
        name.split(".")[0] for names in SOURCE_QUALITY_FLAGS.values() for name in names
    }
    columns = []
    for field in reference_schema:
        if field.name not in table.column_names:
            if field.name not in flags:
                raise ValueError(f"missing column {field.name}")
            columns.append(pa.nulls(table.num_rows, field.type))
            continue
        column = table[field.name]
        columns.append(column.cast(field.type) if column.type != field.type else column)
    return pa.Table.from_arrays(columns, schema=reference_schema)


def build(sensor, cycle, files, index, out_dir, reference_dir, workers):
    from healda.observations.adapters import e2s_nnja

    started = time.time()
    tasks = tasks_for(sensor, cycle, files, index)
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for rows in pool.map(decode, tasks, chunksize=2) for row in rows]
    decoded = time.time()
    if not rows:
        raise RuntimeError(f"no footprints in {len(tasks)} files")
    frame = radiances.to_frame(rows, sensor, cycle)
    channels = len(frame) // len(rows)
    arrival = frame["arrival"].values[::channels].copy()
    footprint_time = frame["time"].values[::channels].copy()
    tables = e2s_nnja.analysis_tables_long(
        sat=frame.drop(columns=["arrival"]),
        sensors=[sensor],
        ir_channels=radiances.IR_CHANNELS,
    )["satellite_tables"][sensor]
    if len(tables) != 1:
        raise RuntimeError(f"expected one cycle, got {list(tables)}")
    table = next(iter(tables.values()))
    if not table.num_rows == len(rows) == len(arrival):
        raise RuntimeError(f"{table.num_rows} table rows for {len(rows)} footprints")
    table_time = (
        table["time_utc"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
    )
    if not (table_time == footprint_time).all():
        raise RuntimeError(
            "table rows are not in footprint order: the arrival times cannot be attached"
        )
    compression = "zstd"
    if reference_dir:
        references = sorted(glob.glob(f"{reference_dir}/{sensor}/??????????.parquet"))
        if not references:
            raise FileNotFoundError(
                f"no reference table under {reference_dir}/{sensor}"
            )
        reference = pq.ParquetFile(references[0])
        table = harmonize(table, reference.schema_arrow)
        compression = reference.metadata.row_group(0).column(0).compression.lower()
    os.makedirs(f"{out_dir}/{sensor}", exist_ok=True)
    stem = f"{out_dir}/{sensor}/{cycle:%Y%m%d%H}"
    pq.write_table(
        table, stem + ".parquet", compression=compression, row_group_size=1048576
    )
    np.save(stem + "_arrival.npy", arrival)
    latency = (arrival - footprint_time) / np.timedelta64(1, "m")
    print(
        f"{sensor} {cycle:%Y%m%d%H}: files {len(tasks)} footprints {table.num_rows} decode {decoded - started:.0f}s "
        f"total {time.time() - started:.0f}s arrival-minus-obs p50 {np.nanmedian(latency):.1f} min",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sensor", choices=[*SENSORS, "all"])
    parser.add_argument("first_cycle")
    parser.add_argument("last_cycle")
    parser.add_argument(
        "--shards",
        nargs="+",
        required=True,
        help="shard directories holding the radiance files",
    )
    parser.add_argument("--out", required=True, help="directory of the tables")
    parser.add_argument(
        "--reference-dir",
        help="noaa_rad_tables output whose schema the tables are cast to",
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    files = shards.read_index(args.shards)
    failed = 0
    for sensor in SENSORS if args.sensor == "all" else [args.sensor]:
        index = radiances.granule_index(files, sensor)
        for cycle in pd.date_range(args.first_cycle, args.last_cycle, freq="6h"):
            try:
                build(
                    sensor,
                    cycle,
                    files,
                    index,
                    args.out,
                    args.reference_dir,
                    args.workers,
                )
            except Exception as error:
                traceback.print_exc()
                print("FAIL", sensor, cycle, error, flush=True)
                failed += 1
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
