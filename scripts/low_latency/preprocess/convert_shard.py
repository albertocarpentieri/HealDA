# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode the conventional reports of WIS2 shards into report-level rows.

Usage:
    python -m scripts.low_latency.preprocess.convert_shard SHARD_DIR... --rows-dir ROWS \
        [--tag TAG] [--workers N] [--include-mesonet]

Writes ``ROWS/levels_<tag>.parquet`` with columns sid, t (epoch s), lon, lat, elev, typ,
cat, pob, zob, tob, qob, uob, vob, derived_p, lm (cache arrival, epoch s), fam, centre.
``tables.prepbufr_tables`` turns these rows into per-cycle tables.
"""

import pandas as pd

from scripts.low_latency.preprocess import bufr_values, levels, shards

FAMILIES = levels.LAND | levels.MARINE | levels.SONDE | levels.AIRCRAFT
_DECODER = None


def work(file):
    global _DECODER
    if _DECODER is None:
        from pybufrkit.decoder import Decoder

        _DECODER = Decoder()
    fam, centre = shards.family(file.key), shards.centre(file.key)
    rows, failed, reports = [], 0, 0
    for message in bufr_values.split_messages(shards.read_payload(file)):
        try:
            decoded = bufr_values.decode_message(message, _DECODER)
        except Exception:
            failed += 1
            continue
        for report in decoded:
            reports += 1
            for row in levels.report_rows(report, fam, file.key):
                row["lm"], row["fam"], row["centre"] = file.arrival, fam, centre
                rows.append(row)
    return rows, failed, reports


def main():
    parser = shards.decoder_arguments(__doc__.split("\n")[0], workers=80)
    parser.add_argument(
        "--include-mesonet",
        action="store_true",
        help="also decode the centres in levels.MESONET_CENTRES, which metar.py handles",
    )
    args = shards.parse_decoder_arguments(parser)
    files = [
        f
        for f in shards.read_index(args.shard_dirs)
        if shards.family(f.key) in FAMILIES
        and (args.include_mesonet or shards.centre(f.key) not in levels.MESONET_CENTRES)
    ]
    rows, failed, reports = [], 0, 0
    for file_rows, file_failed, file_reports in shards.decode_parallel(
        work, files, args.workers
    ):
        rows += file_rows
        failed += file_failed
        reports += file_reports
    out = f"{args.rows_dir}/levels_{args.tag}.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    print(
        f"{len(df)} level rows from {reports} reports in {len(files)} files; "
        f"{failed} failed messages -> {out}",
        flush=True,
    )
    if len(df):
        print(df.groupby(["fam", "typ"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
