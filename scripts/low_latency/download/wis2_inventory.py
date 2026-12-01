# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List the objects of the WIS2 global cache below a set of key prefixes.

Usage: python -m scripts.low_latency.download.wis2_inventory PREFIXES.txt INVENTORY.tsv

Writes one line per object: key, size in bytes, LastModified (the time the object
reached the cache), tab separated.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from scripts.low_latency.download import wis2_bucket


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prefixes", help="text file, one key prefix per line")
    parser.add_argument("output", help="inventory TSV to write")
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()
    with open(args.prefixes) as f:
        prefixes = [line.strip() for line in f if line.strip()]
    with ThreadPoolExecutor(args.threads) as pool, open(args.output, "w") as out:
        listings = pool.map(wis2_bucket.list_objects, prefixes)
        for prefix, rows in zip(prefixes, listings):
            for key, size, last_modified in rows:
                out.write(f"{key}\t{size}\t{last_modified}\n")
            print(len(rows), prefix, flush=True)


if __name__ == "__main__":
    main()
