# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download selected objects of the WIS2 global cache into one shard file plus an index.

Usage:
    python -m scripts.low_latency.download.download_wis2_shard INVENTORY.tsv SHARD_DIR \
        [--start LAST_MODIFIED] [--end LAST_MODIFIED] [--key-regex REGEX] [--threads N]

Takes the inventory rows whose LastModified is in ``[start, end)`` and whose key matches
``key-regex``. Writes ``SHARD_DIR/shard.bin``, the concatenated payloads, and
``SHARD_DIR/index.tsv``: key, size, LastModified, offset, length, tab separated. A rerun
appends the objects the index does not hold yet. Exits 1 if any object could not be
fetched.
"""

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from scripts.low_latency.download import wis2_bucket


def select(inventory, start, end, pattern):
    rows = []
    with open(inventory) as f:
        for line in f:
            key, size, last_modified = line.rstrip("\n").split("\t")
            in_window = (start is None or start <= last_modified) and (
                end is None or last_modified < end
            )
            if in_window and (pattern is None or pattern.search(key)):
                rows.append((key, int(size), last_modified))
    rows.sort(key=lambda row: row[2])
    return rows


def fetch(row):
    return row, wis2_bucket.fetch(row[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("inventory", help="TSV written by wis2_inventory")
    parser.add_argument("shard_dir")
    # LastModified values are ISO 8601 UTC strings and are compared as strings.
    parser.add_argument("--start", help="first LastModified, e.g. 2026-01-01T00:00:00")
    parser.add_argument("--end", help="LastModified bound, exclusive")
    parser.add_argument("--key-regex", help="keep only keys matching this regex")
    parser.add_argument("--threads", type=int, default=96)
    args = parser.parse_args()

    pattern = re.compile(args.key_regex) if args.key_regex else None
    rows = select(args.inventory, args.start, args.end, pattern)
    os.makedirs(args.shard_dir, exist_ok=True)
    index_path = f"{args.shard_dir}/index.tsv"
    shard_path = f"{args.shard_dir}/shard.bin"
    done = set()
    if os.path.exists(index_path):
        with open(index_path) as f:
            done = {line.split("\t")[0] for line in f}
    todo = [row for row in rows if row[0] not in done]
    print(
        f"{len(rows)} selected, {len(done)} already done, {len(todo)} to fetch",
        flush=True,
    )

    failed = 0
    with (
        open(shard_path, "ab") as shard,
        open(index_path, "a") as index,
        ThreadPoolExecutor(args.threads) as pool,
    ):
        offset = shard.tell()
        for n, ((key, size, last_modified), data) in enumerate(pool.map(fetch, todo)):
            if data is None:
                failed += 1
                continue
            shard.write(data)
            index.write(f"{key}\t{size}\t{last_modified}\t{offset}\t{len(data)}\n")
            offset += len(data)
            if n % 2000 == 0:
                shard.flush()
                index.flush()
                print(f"{n} of {len(todo)} done, {failed} failed", flush=True)
    print(f"finished, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
