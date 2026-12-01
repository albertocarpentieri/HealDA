# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Walk the whole WIS2 global cache bucket, every centre and topic, and list every object.

Usage: python -m scripts.low_latency.download.wis2_survey OUT_DIR

Writes ``OUT_DIR/leaves.txt``, the prefixes that hold objects, and
``OUT_DIR/inventory_all.tsv`` in the format of ``wis2_inventory``.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

from scripts.low_latency.download import wis2_bucket


def object_prefixes(pool):
    leaves, level = [], ["data/"]
    while level:
        below = []
        for prefix, (children, objects) in zip(
            level, pool.map(wis2_bucket.list_children, level)
        ):
            below += children
            if objects:
                leaves.append(prefix)
        level = below
        print("level done, frontier", len(level), "leaves", len(leaves), flush=True)
    return leaves


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out_dir")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with ThreadPoolExecutor(args.threads) as pool:
        leaves = object_prefixes(pool)
        with open(f"{args.out_dir}/leaves.txt", "w") as f:
            f.write("\n".join(leaves) + "\n")
        with open(f"{args.out_dir}/inventory_all.tsv", "w") as out:
            listings = pool.map(wis2_bucket.list_objects, leaves)
            for prefix, rows in zip(leaves, listings):
                out.writelines(
                    f"{key}\t{size}\t{last_modified}\n"
                    for key, size, last_modified in rows
                )
                print(len(rows), prefix, flush=True)


if __name__ == "__main__":
    main()
