# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the key prefixes of the WIS2 global cache that hold the observations decoded here.

Usage: python -m scripts.low_latency.download.wis2_prefixes PREFIXES.txt

Bucket keys are ``data/<centre>/data/core/<topic>/...``. The list holds the conventional
families of every centre that publishes a ``weather/`` or ``ocean/`` topic, followed by
the fixed prefixes in ``FIXED_PREFIXES``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from scripts.low_latency.download import wis2_bucket

CONVENTIONAL_FAMILIES = [
    "weather/surface-based-observations/synop/",
    "weather/surface-based-observations/temp/",
    "weather/surface-based-observations/ship/",
    "weather/surface-based-observations/temp-ship/",
    "weather/surface-based-observations/wind-profile/",
    "weather/surface-based-observations/wind-profile-radar/",
    "ocean/surface-based-observations/moored-buoys-and-moorings/",
    "ocean/surface-based-observations/drifting-buoys/",
]

SPACE = "data/core/weather/space-based-observations/"
# Centres that redistribute ATMS, CrIS, AMSU-A and MHS radiances.
RADIANCE_CENTRES = ["fr-meteofrance", "hk-hko", "int-eumetsat", "sg-mss"]
RADIANCE_PRODUCTS = [
    "metop-b/amsu-a/",
    "metop-b/mhs/",
    "metop-c/amsu-a/",
    "metop-c/mhs/",
    "noaa-20/atms/",
    "noaa-20/cris/",
    "noaa-21/atms/",
    "noaa-21/cris/",
]
FIXED_PREFIXES = [
    # GPS radio occultation
    f"data/int-eumetsat/{SPACE}metop-b/gras/",
    f"data/int-eumetsat/{SPACE}metop-c/gras/",
    f"data/int-eumetsat/{SPACE}metop-sga1/ro/",
    f"data/int-eumetsat/{SPACE}lemur-2/stratos/",
    f"data/cn-cma/{SPACE}fy-3e/gnos-2/",
    # GTS-to-WIS2 gateways: upper air (U), surface (S) and oceanographic (O) bulletins
    *[
        f"data/{gateway}/data/core/I/{letter}/"
        for gateway in ("de-dwd-gts-to-wis2", "jp-jma-gts-to-wis2")
        for letter in "USO"
    ],
    # Radiances
    *[
        f"data/{centre}/{SPACE}{product}"
        for centre in RADIANCE_CENTRES
        for product in RADIANCE_PRODUCTS
    ],
    f"data/int-eumetsat/{SPACE}metop-sga1/mws/",
    f"data/us-cimss/{SPACE}noaa-20/cris/",
    f"data/us-cimss/{SPACE}noaa-21/cris/",
    f"data/us-noaa-nws/{SPACE}metop-b/amsu-a/",
    f"data/us-noaa-nws/{SPACE}metop-c/amsu-a/",
    # Metop AVHRR winds
    f"data/int-eumetsat/{SPACE}metop-b/avhrr-3/",
    f"data/int-eumetsat/{SPACE}metop-c/avhrr-3/",
    # METAR text bulletins
    "data/kr-kma/data/core/weather/aviation/metar/",
]


def conventional_prefixes(threads):
    centres, _ = wis2_bucket.list_children("data/")
    roots = [f"{centre}data/core/" for centre in centres]
    with ThreadPoolExecutor(threads) as pool:
        topics = list(pool.map(wis2_bucket.list_children, roots))
    prefixes = []
    for children, _ in topics:
        # A child looks like data/<centre>/data/core/weather/
        for child in children:
            topic = child.split("/core/")[1]
            prefixes += [
                child + family[len(topic) :]
                for family in CONVENTIONAL_FAMILIES
                if family.startswith(topic)
            ]
    return prefixes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", help="text file to write, one prefix per line")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    prefixes = conventional_prefixes(args.threads) + FIXED_PREFIXES
    with open(args.output, "w") as f:
        f.write("\n".join(prefixes) + "\n")
    print(len(prefixes), "prefixes")


if __name__ == "__main__":
    main()
