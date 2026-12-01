# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the shards written by ``scripts.low_latency.download.download_wis2_shard``.

A shard directory holds ``shard.bin``, the concatenated cache objects, and
``index.tsv``: key, size, LastModified, offset, length.
"""

import argparse
import multiprocessing
import os
from typing import NamedTuple

import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")


class ShardFile(NamedTuple):
    shard_dir: str
    key: str
    # Time the object reached the cache (LastModified), epoch seconds.
    arrival: float
    offset: int
    length: int


def family(key):
    """Observation family of a cache key ``data/<centre>/data/core/...``: the topic path
    (``weather/surface-based-observations/synop``, ``weather/space-based-observations/
    <satellite>/<instrument>``), or ``gts:TTA`` (e.g. ``gts:ISM``) for a bulletin of a
    GTS-to-WIS2 gateway."""
    p = key.split("/")
    if len(p) > 6 and p[3] == "core" and p[4] in ("weather", "ocean"):
        return "/".join(p[4:8] if p[5] == "space-based-observations" else p[4:7])
    if "gts-to-wis2" in p[1]:
        return "gts:" + p[4] + p[5] + p[6]
    return "other"


def centre(key):
    return key.split("/")[1] if key.startswith("data/") else ""


def read_index(shard_dirs):
    """Every object of the shards, a key present in several shards once."""
    files, seen = [], set()
    for shard_dir in shard_dirs:
        with open(f"{shard_dir}/index.tsv") as f:
            for line in f:
                key, _, last_modified, offset, length = line.rstrip("\n").split("\t")
                if key in seen:
                    continue
                seen.add(key)
                arrival = pd.Timestamp(last_modified).tz_localize(None) - EPOCH
                files.append(
                    ShardFile(
                        shard_dir,
                        key,
                        arrival.total_seconds(),
                        int(offset),
                        int(length),
                    )
                )
    return files


_DESCRIPTORS = {}


def read_payload(file):
    """Bytes of one object; each process keeps one descriptor per shard open."""
    if file.shard_dir not in _DESCRIPTORS:
        _DESCRIPTORS[file.shard_dir] = os.open(
            f"{file.shard_dir}/shard.bin", os.O_RDONLY
        )
    return os.pread(_DESCRIPTORS[file.shard_dir], file.length, file.offset)


def arrival_time(file):
    return pd.Timestamp(file.arrival, unit="s")


def decode_parallel(work, items, workers, chunksize=64):
    """Results of ``work`` over ``items`` on ``workers`` processes, in completion order."""
    with multiprocessing.Pool(workers) as pool:
        yield from pool.imap_unordered(work, items, chunksize=chunksize)


def decoder_arguments(description, workers=32):
    """Command line shared by the decoders that turn shards into row files."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("shard_dirs", nargs="+", help="shard directories to decode")
    parser.add_argument("--rows-dir", required=True, help="directory of the row files")
    parser.add_argument(
        "--tag",
        help="suffix of the row files written, default the first shard directory's name",
    )
    parser.add_argument("--workers", type=int, default=workers)
    return parser


def parse_decoder_arguments(parser):
    args = parser.parse_args()
    if args.tag is None:
        args.tag = os.path.basename(os.path.normpath(args.shard_dirs[0]))
    os.makedirs(args.rows_dir, exist_ok=True)
    return args
