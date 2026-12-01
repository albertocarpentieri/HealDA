# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local NOAA dump files as the input of earth2studio's NNJA data sources.

The earth2studio NNJA sources download ``gdas.<date>.t<HH>z.<product>`` from NOAA's
archive into a cache keyed by the archive URI and decode the cached file. A dump
downloaded from NOMADS is decoded by the same code once it is linked at that cache path.
The URI has no dump kind in it: the GFS-cutoff dump, the GDAS dump from NOMADS and the
archive copy of one cycle all map to the same cache path, so each kind needs its own
cache directory.
"""

import os

KINDS = ("gfs", "gdas", "archive")
CONVENTIONAL_PRODUCTS = {
    "prepbufr": "prepbufr.nr",
    "gpsro": "gpsro.tm00.bufr_d.nr",
    "satwnd": "satwnd.tm00.bufr_d",
}
RADIANCE_PRODUCTS = {
    "atms": "atms.tm00.bufr_d",
    "amsua": "1bamua.tm00.bufr_d",
    "mhs": "1bmhs.tm00.bufr_d",
    "iasi": "mtiasi.tm00.bufr_d",
    "cris": "crisf4.tm00.bufr_d",
}


def dump_path(dump_dir, kind, cycle, product):
    """File written by download_noaa_dumps.sh for a cycle (a pandas Timestamp)."""
    return f"{dump_dir}/{cycle:%Y%m%d}/{kind}.t{cycle:%H}z.{product}"


def use_cache(cache_dir, kind):
    """Make ``cache_dir`` the earth2studio cache of dump kind ``kind``. Call it before
    earth2studio is imported. A directory already used for another kind is refused."""
    cache_dir = os.path.abspath(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    marker = f"{cache_dir}/DUMP_KIND"
    if os.path.exists(marker):
        with open(marker) as f:
            found = f.read().strip()
        if found != kind:
            raise RuntimeError(
                f"{cache_dir} is the cache of {found} dumps; use another directory "
                f"for {kind}"
            )
    else:
        with open(marker, "w") as f:
            f.write(kind + "\n")
    os.environ["EARTH2STUDIO_CACHE"] = cache_dir
    return cache_dir


def link_dump(dump, cached, cache_dir):
    """Put the local file ``dump`` at ``cached``, the cache path of its archive URI."""
    dump = os.path.abspath(dump)
    if not os.path.exists(dump):
        raise FileNotFoundError(dump)
    if not os.path.abspath(cached).startswith(cache_dir + os.sep):
        raise RuntimeError(f"cache path {cached} is not under {cache_dir}")
    os.makedirs(os.path.dirname(cached), exist_ok=True)
    if os.path.lexists(cached) and not (
        os.path.islink(cached) and os.readlink(cached) == dump
    ):
        os.remove(cached)
    if not os.path.lexists(cached):
        os.symlink(dump, cached)
