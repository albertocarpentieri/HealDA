#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NOAA observation dumps from the NOMADS obsproc directory.
#
# Usage: download_noaa_dumps.sh OUT_DIR
#
# Writes OUT_DIR/<YYYYMMDD>/<kind>.t<HH>z.<product>. A file already complete is skipped,
# a partial one is resumed, and each size is checked against the server's
# content-length. A dump not posted yet is skipped without an error.
#
# Environment:
#   KINDS       dump kinds, default "gfs". gfs is the GFS-cutoff dump, posted about
#               cycle + 3 h; gdas is the final dump, posted about cycle + 6 h.
#   DAYS        UTC days as YYYYMMDD, default the last three days, oldest first.
#               NOMADS keeps a dump for about two days.
#   HOURS       cycles, default "00 06 12 18"
#   PRODUCTS    file suffixes, default the conventional, GPS-RO, satellite wind and
#               radiance dumps listed below
#   NOMADS_URL  default https://nomads.ncep.noaa.gov/pub/data/nccf/com/obsproc/prod

set -uo pipefail

OUT=${1:?usage: download_noaa_dumps.sh OUT_DIR}
URL=${NOMADS_URL:-https://nomads.ncep.noaa.gov/pub/data/nccf/com/obsproc/prod}
KINDS=${KINDS:-gfs}
HOURS=${HOURS:-00 06 12 18}
DAYS=${DAYS:-$(for back in 2 1 0; do date -u -d "$back days ago" +%Y%m%d; done)}
CONVENTIONAL="prepbufr.nr gpsro.tm00.bufr_d.nr satwnd.tm00.bufr_d"
RADIANCES="atms.tm00.bufr_d 1bamua.tm00.bufr_d 1bmhs.tm00.bufr_d mtiasi.tm00.bufr_d crisf4.tm00.bufr_d"
PRODUCTS=${PRODUCTS:-$CONVENTIONAL $RADIANCES}

size() { stat -c %s "$1" 2>/dev/null; }

get() { # day kind hour product
  local name=$2.t$3z.$4 dir=$OUT/$1
  local file=$dir/$name remote=$URL/$2.$1/$name header want
  header=$(curl -sI -m 30 "$remote" | tr -d '\r')
  echo "$header" | head -1 | grep -q " 200" || return 0
  want=$(echo "$header" | grep -i content-length | awk '{print $2}')
  [ "$(size "$file")" = "$want" ] && return 0
  mkdir -p "$dir"
  for _ in 1 2 3 4 5 6; do
    curl -s -m 1800 -C - -o "$file.part" "$remote"
    [ "$(size "$file.part")" = "$want" ] && mv "$file.part" "$file" && break
  done
  echo "$(date -u +%FT%TZ) $1 $name want=$want got=$(size "$file")" \
    "posted=$(echo "$header" | grep -i last-modified | cut -d' ' -f2-)"
}

for day in $DAYS; do
  for hour in $HOURS; do
    for kind in $KINDS; do
      for product in $PRODUCTS; do get "$day" "$kind" "$hour" "$product" & done
    done
    wait
  done
done
