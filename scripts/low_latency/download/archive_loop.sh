#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Continuous archive of the short-retention observation sources.
#
# Usage: archive_loop.sh ARCHIVE_DIR
#
# Runs until it is stopped. It is a plain long-running process: start it under any
# scheduler, a service manager, or nohup. A cron entry can instead run single passes
# with PASSES=1 METAR_POLL=0; the METAR poller then needs its own process.
#
# Each pass stores
#   ARCHIVE_DIR/wis2/<stamp>/{index.tsv,shard.bin}
#       the WIS2 global cache objects below the prefixes of PREFIXES whose LastModified
#       is in [end of the previous pass, now - 3 min). The cache keeps an object for
#       about 3.4 days.
#   ARCHIVE_DIR/noaa/<YYYYMMDD>/<kind>.t<HH>z.<product>
#       the NOAA GFS-cutoff dumps of the last three days (conventional, GPS-RO,
#       satellite winds, radiances), and the GDAS radiance dumps while KEEP_GDAS_RAD=1.
#       NOMADS keeps a dump for about two days. The GDAS conventional dumps are not
#       stored: NOAA's open-data archive receives them within two days. It receives the
#       GDAS radiance dumps about a month later.
# and a background poller stores
#   ARCHIVE_DIR/metar/<YYYYMMDD>/<HH>Z_<fetch time>.TXT.gz
#       the NWS hourly METAR cycle files. A cycle file grows during its hour and is
#       overwritten after 24 h, so it is fetched every 10 min and each changed version
#       is kept with its fetch time, which bounds the arrival time of every report to
#       10 min.
#
# Environment:
#   PERIOD         seconds between passes, default 7200
#   PASSES         number of passes, default unlimited
#   PREFIXES       prefix list for the WIS2 inventory, default
#                  ARCHIVE_DIR/wis2/prefixes.txt, written by wis2_prefixes if absent
#   WIS2_START     LastModified from which the first pass starts, default everything
#                  the cache holds
#   THREADS        download threads, default 128
#   KEEP_GDAS_RAD  1 (default) also stores the GDAS radiance dumps
#   METAR_POLL     1 (default) runs the METAR poller
#   PYTHON         interpreter, default python3

set -uo pipefail

A=${1:?usage: archive_loop.sh ARCHIVE_DIR}
PERIOD=${PERIOD:-7200}
PASSES=${PASSES:-0}
PREFIXES=${PREFIXES:-$A/wis2/prefixes.txt}
THREADS=${THREADS:-128}
PYTHON=${PYTHON:-python3}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RADIANCES="atms.tm00.bufr_d 1bamua.tm00.bufr_d 1bmhs.tm00.bufr_d mtiasi.tm00.bufr_d crisf4.tm00.bufr_d"
METAR_URL=${METAR_URL:-https://tgftp.nws.noaa.gov/data/observations/metar/cycles}

mkdir -p "$A/wis2" "$A/noaa" "$A/metar" "$A/logs"
A=$(cd "$A" && pwd)
# The Python modules are run as scripts.low_latency.download.<name> from the repository root.
cd "$HERE/../../.."

metar_poll() {
  local back hour day dir last tmp since
  while true; do
    for back in 0 1 2; do
      hour=$(date -u -d "$back hours ago" +%H)
      day=$(date -u -d "$back hours ago" +%Y%m%d)
      dir=$A/metar/$day
      mkdir -p "$dir"
      last=$dir/.last_$hour
      tmp=$dir/.tmp_$hour
      since='Thu, 01 Jan 1970 00:00:00 GMT'
      [ -e "$last" ] && since=$last
      if curl -s -m 120 -o "$tmp" -z "$since" "$METAR_URL/${hour}Z.TXT" && [ -s "$tmp" ]; then
        if ! cmp -s "$tmp" "$last" 2>/dev/null; then
          cp "$tmp" "$last"
          gzip -c "$tmp" > "$dir/${hour}Z_$(date -u +%Y%m%dT%H%M%S).TXT.gz"
        fi
      fi
      rm -f "$tmp"
    done
    sleep 600
  done
}

if [ "${METAR_POLL:-1}" = 1 ]; then
  metar_poll >> "$A/logs/metar_poll.log" 2>&1 &
  poller=$!
  trap 'kill "$poller" 2>/dev/null' EXIT
fi

[ -s "$PREFIXES" ] || "$PYTHON" -m scripts.low_latency.download.wis2_prefixes "$PREFIXES" || exit 1

pass=0
while true; do
  stamp=$(date -u +%Y%m%dT%H%M)
  echo "== pass $stamp"
  lo=${WIS2_START:-}
  [ -s "$A/wis2/last_lm.txt" ] && lo=$(cat "$A/wis2/last_lm.txt")
  hi=$(date -u -d '3 minutes ago' +%Y-%m-%dT%H:%M:%S)
  if "$PYTHON" -m scripts.low_latency.download.wis2_inventory "$PREFIXES" "$A/wis2/inventory_latest.tsv" \
      > "$A/logs/inventory_$stamp.log" 2>&1; then
    if "$PYTHON" -m scripts.low_latency.download.download_wis2_shard "$A/wis2/inventory_latest.tsv" \
        "$A/wis2/$stamp" ${lo:+--start "$lo"} --end "$hi" --threads "$THREADS" \
        > "$A/logs/download_$stamp.log" 2>&1; then
      echo "$hi" > "$A/wis2/last_lm.txt"
    fi
    echo "$(date -u +%FT%TZ) wis2 [$lo, $hi): $(wc -l < "$A/wis2/$stamp/index.tsv" 2>/dev/null) files," \
      "$(du -sh "$A/wis2/$stamp" 2>/dev/null | cut -f1); $(tail -n 1 "$A/logs/download_$stamp.log")"
  else
    echo "$(date -u +%FT%TZ) wis2 inventory FAILED (see logs/inventory_$stamp.log)"
  fi

  KINDS=gfs bash "$HERE/download_noaa_dumps.sh" "$A/noaa"
  if [ "${KEEP_GDAS_RAD:-1}" = 1 ]; then
    KINDS=gdas PRODUCTS=$RADIANCES bash "$HERE/download_noaa_dumps.sh" "$A/noaa"
  fi

  echo "$(date -u +%FT%TZ) pass done; archive size $(du -sh "$A" | cut -f1)"
  pass=$((pass + 1))
  [ "$PASSES" -gt 0 ] && [ "$pass" -ge "$PASSES" ] && break
  sleep "$PERIOD"
done
