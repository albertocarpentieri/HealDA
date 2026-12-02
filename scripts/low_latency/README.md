# Low-latency observations for HealDA

Download and preprocessing of observations that are public before NOAA posts the GDAS
dump, so an analysis can run earlier than cycle + 6 h.

HealDA is trained on NOAA's GDAS observation dumps. In real time the GDAS dump of a
cycle is posted about 6 h after the cycle time. An analysis at time `T` reads the
observations of `time_length` six-hourly frames ending at `T`; when it runs, the GDAS
dumps of the earlier frames are already public, and only the last frame is missing.
These scripts fill that frame from one of two earlier sources:

- NOAA's GFS-cutoff dump of cycle `T`, posted about `T` + 3 h, in the same format as
  the GDAS dump and decoded by the same code;
- the WMO WIS2 global cache, where reports arrive minutes to a few hours after
  observation, decoded here from BUFR and text into the same tables.

Two further sources cover families that WIS2 holds only in part: the NWS METAR cycle
files, and the GOES and Himawari wind products on NOAA's open-data buckets.

The scripts are not part of the installed package. Run them from the repository root as
`python -m scripts.low_latency.<...>`.

## Data sources

| Source | Endpoint | Content | Available | Retention |
| --- | --- | --- | --- | --- |
| WIS2 global cache | `https://wis2globalcache.s3.amazonaws.com` (bucket `wis2globalcache`, anonymous) | SYNOP, ship, buoy, TEMP, aircraft, wind profiles, GPS-RO, Meteosat and Metop winds, ATMS / CrIS / AMSU-A / MHS radiances, METAR from two publishers | minutes to hours after observation | about 3.4 days |
| NOAA NOMADS obsproc | `https://nomads.ncep.noaa.gov/pub/data/nccf/com/obsproc/prod/{gfs,gdas}.YYYYMMDD/` | PrepBUFR, GPS-RO, satellite winds and radiance dumps, GFS-cutoff (`gfs`) and final (`gdas`) | `gfs` about cycle + 3 h, `gdas` about cycle + 6 h | about 2 days |
| NOAA open-data archive | `s3://noaa-reanalyses-pds/observations/reanalysis/` (read by earth2studio) | the GDAS dumps | conventional about 2 days after the cycle, radiances about a month | permanent |
| NWS METAR cycle files | `https://tgftp.nws.noaa.gov/data/observations/metar/cycles/HHZ.TXT` | METAR text reports, worldwide | median 8 min after observation | each file is overwritten after 24 h |
| NOAA open-data buckets, geostationary winds | `s3://noaa-goes19`, `s3://noaa-goes18` (`ABI-L2-DMWF`, `ABI-L2-DMWVF`), `s3://noaa-himawari9` (`AHI-L2-FLDK-Winds`), anonymous | derived motion winds of GOES-19, GOES-18 and Himawari-9, NetCDF | 20 to 40 min after the scan | not established here |

`metar_nws` also reads the station table
`https://aviationweather.gov/data/cache/stations.cache.json.gz` (positions and
elevations of the METAR stations).

The time an object reached the WIS2 cache is its S3 `LastModified`. The downloaders keep
it, and every row decoded from the object carries it (`lm`, epoch seconds, or `arrival`),
so tables can be cut at the wall-clock time of a run.

Bucket keys are `data/<centre>/data/core/<topic>/...`. The *family* of a key
(`preprocess/shards.py`) is its topic, for example
`weather/surface-based-observations/synop`, or `gts:TTA` (for example `gts:ISM`) for a
bulletin relayed by one of the two GTS-to-WIS2 gateways.

## Requirements

- `numpy` (2.0 or later), `pandas`, `pyarrow`;
- `pybufrkit` to decode the WIS2 BUFR files; `eccodes` is optional and not used by the
  decoders here;
- `healda` itself (GPS-RO level coordinates, IR channel presets, the earth2studio
  adapter) and `earth2grid` (HEALPix index of the satellite winds), for `gpsro`,
  `winds`, `radiances_cycles` and the NOAA table builders;
- `earth2studio` with the NNJA data sources, for the NOAA table builders
  (`noaa_conv_tables`, `noaa_rad_tables`);
- `h5py` or `netCDF4` to read the GOES and Himawari files (`geo_winds`);
- `bash`, `curl` and GNU `date` for the shell downloaders.

`convert_shard`, `metar`, `metar_nws` and the downloaders need only the first two items.

## Scripts

Download (`download/`):

| Script | Purpose |
| --- | --- |
| `wis2_prefixes.py` | write the list of bucket prefixes that hold the observations decoded here |
| `wis2_inventory.py` | list key, size and `LastModified` of every object below a prefix list |
| `wis2_survey.py` | walk the whole bucket, every centre and topic |
| `download_wis2_shard.py` | download the inventory rows of a `LastModified` range into one shard (`shard.bin` + `index.tsv`) |
| `download_noaa_dumps.sh` | NOAA GFS-cutoff and GDAS dumps from NOMADS, resumable, size-checked |
| `archive_loop.sh` | continuous archive of the three short-retention sources |
| `wis2_bucket.py` | S3 listing and download helpers used by the scripts above |
| `download_metar_nws.py` | poll the NWS METAR cycle files and store each changed version with its fetch time (the same files as the poller of `archive_loop.sh`) |
| `download_geo_winds.py` | list and download the GOES and Himawari wind files of a time range (`index.tsv` keeps each `LastModified`) |

Preprocessing (`preprocess/`):

| Module | Input | Output |
| --- | --- | --- |
| `convert_shard.py` | shards | `levels_<tag>.parquet`: SYNOP, ship, buoy, TEMP and aircraft report levels |
| `metar.py` | shards | `metar_<tag>.parquet`: METAR-class surface reports |
| `gpsro.py` | shards | `gpsro_<tag>.parquet`: GPS-RO bending-angle levels |
| `winds.py` | shards | `satwnd_<tag>.parquet` (Meteosat, Metop AVHRR winds), `profile_<tag>.parquet` (profilers, pilot balloons, high-resolution sondes) |
| `metar_nws.py` | NWS METAR snapshots | `nwsmetar_<tag>.parquet`: METAR surface reports |
| `geo_winds.py` | GOES and Himawari wind files | `geowind_<sat>_<YYYYMMDD>.parquet`: satellite winds |
| `radiances_cycles.py` | shards | `<sensor>/<YYYYMMDDHH>.parquet` satellite tables with per-row arrival times |
| `noaa_conv_tables.py` | NOAA dump files | `prepbufr/`, `gpsro/`, `satwnd/` `<YYYYMMDDHH>.parquet` tables |
| `noaa_rad_tables.py` | NOAA dump files | `<sensor>/<YYYYMMDDHH>.parquet` satellite tables |
| `tables.py` | level rows | per-cycle PrepBUFR tables; `read_cycle_tables` / `write_cycle_tables` |
| `bufr_values.py`, `levels.py`, `metar_text.py`, `radiances.py`, `shards.py`, `noaa_dumps.py` | | BUFR value decode, report-to-level rules, METAR text parser, radiance frame, shard reader, dump-file cache |

Every script prints its usage with `--help` (the shell scripts document theirs in the
header).

## Row files and tables

The shard decoders write *rows*: one parquet file per run with every decoded
observation and its arrival time. Tables for the model are cut from the rows for a list
of cycles and an arrival cutoff.

`levels_*`, `metar_*`, `nwsmetar_*`, `profile_*` (one row per report level and report
type):

| Column | Meaning |
| --- | --- |
| `sid` | station identifier |
| `t` | observation time, epoch seconds |
| `lat`, `lon`, `elev` | degrees north, degrees east in [0, 360), station elevation in m |
| `typ` | NCEP report type: 181/281 land SYNOP mass/wind, 180/280 ship and buoy, 187/287 METAR, 120/220 radiosonde, 131/231 AMDAR, 221 pilot balloon, 228 wind profiler |
| `cat` | PrepBUFR level category |
| `pob`, `zob`, `tob`, `qob`, `uob`, `vob` | pressure (hPa), height (m), temperature (degrees C), specific humidity (mg/kg), wind components (m/s) |
| `derived_p` | 1 where the pressure was derived from mean-sea-level pressure |
| `lm` | cache arrival, epoch seconds |
| `fam`, `centre` | family and publishing centre of the source object |
| `lm_bound` | `nwsmetar_*` only: 1 where `lm` is an upper bound, because the report was already in the first snapshot stored for its hour file |

`tables.prepbufr_tables(rows)` gives `{cycle: pyarrow.Table}` in the PrepBUFR archive
schema (`healda.observations.schema.table_schema("prepbufr")`): `SID` and the float32
columns `XOB, YOB, DHR, XDR, YDR, HRDR, ELV, TYP, CAT, POB, PQM, ZOB, QOB, QQM, TOB,
TQM, UOB, VOB, WQM`. A report belongs to the six-hourly cycle within 3 h of it; a report
at exactly cycle - 3 h is also in the previous cycle's table.

Surface mass rows (types 180, 181, 183, 187) carry `ZOB` = station elevation, as in
PrepBUFR: the HealDA loader drops a mass report without a height.

`gpsro_*`: the columns of `table_schema("gpsro")` (`satellite_id`, `transmitter_id`,
`occ_latitude`, `occ_longitude`, `tangent_latitude`, `tangent_longitude`, `qfro`,
`earth_radius_curvature`, `geoid_undulation`, `obs_time`, `impact_parameter`,
`bending_angle`, `impact_height_m`, `heit_at_impact_m`, `dry_pressure_hpa`,
`standard_atmosphere_pressure_hpa`, `blended_pressure_5km_hpa`) plus `arrival`,
`source_key`, `family`, `refrac_source` (`bufr` or `abel`) and `occ_id`.
`gpsro.tables_at(cutoff, cycles, rows)` gives the per-cycle tables.

`satwnd_*`: the columns of `table_schema("satwnd")` (`time_utc`, `da_window`, `cycle`,
`latitude`, `longitude`, `hpx4096_nest`, `wind_u_derived`, `wind_v_derived`,
`assigned_pressure`, `satellite_id`, `wind_computation_method`, `ncep_dump_subtype`,
`sdmedit_wind_quality_mark`, `satellite_zenith_angle`, `gsi_observation_type`,
`gsi_internal_subtype`, `gsi_type_mapping_tier`) plus `arrival`, `source_key`, `src`,
`variant`, `qifn`, `ee`, `hgt_method`. `winds.tables_at(cutoff, cycles, rows,
product="satwnd" | "profile")` gives the per-cycle tables.

`geowind_*`: the `table_schema("satwnd")` columns plus `arrival`, `source_key`, `band`,
`target` (`cloud` or `clear`), `qi`, `qinf`, `expected_error` (the last three for
Himawari only). `geo_winds.tables_at(cutoff, cycles, rows)` gives the per-cycle tables.

Satellite tables (`radiances_cycles`, `noaa_rad_tables`) are in
`table_schema(sensor, "ir32")`: one row per footprint, one `...__ch_NNNNN` column per
channel. `radiances_cycles` writes next to each table `<YYYYMMDDHH>_arrival.npy`, the
cache arrival time of each row.

`healda.observations.schema.validate(table, kind)` checks any of these tables.

## Usage

All paths below are examples.

### 1. Download

One-off, for a `LastModified` range:

```bash
python -m scripts.low_latency.download.wis2_prefixes prefixes.txt
python -m scripts.low_latency.download.wis2_inventory prefixes.txt inventory.tsv
python -m scripts.low_latency.download.download_wis2_shard inventory.tsv shards/a \
    --start 2026-01-01T00:00:00 --end 2026-01-01T12:00:00
KINDS="gfs gdas" bash scripts/low_latency/download/download_noaa_dumps.sh dumps
```

NWS METAR and geostationary winds:

```bash
python -m scripts.low_latency.download.download_metar_nws metar_snapshots
python -m scripts.low_latency.download.download_geo_winds \
    --start 2026-01-01T00 --end 2026-01-01T12 --out geo_raw --himawari-minutes 0
```

`download_metar_nws` runs until it is stopped (`--once` for one pass). Start it before
the period of interest: the arrival time of a report is the fetch time of the first
snapshot that contains it.

Continuously, every two hours, into `archive/wis2/<stamp>/`, `archive/noaa/` and
`archive/metar/`:

```bash
bash scripts/low_latency/download/archive_loop.sh archive
```

The loop is an ordinary long-running process with no scheduler dependency; run it under
a batch scheduler, a service manager or `nohup`. Its environment variables are listed in
the script header. One day of the listed prefixes was about 19 GB at the time of
writing.

### 2. Decode the WIS2 shards into rows

```bash
python -m scripts.low_latency.preprocess.convert_shard shards/a --rows-dir rows
python -m scripts.low_latency.preprocess.metar shards/a --rows-dir rows \
    --stations tables/gdas/prepbufr/2026010100.parquet
python -m scripts.low_latency.preprocess.gpsro shards/a --rows-dir rows
python -m scripts.low_latency.preprocess.winds shards/a --rows-dir rows
```

The other two sources:

```bash
python -m scripts.low_latency.preprocess.metar_nws metar_snapshots --rows-dir rows \
    --stations stations.cache.json.gz
python -m scripts.low_latency.preprocess.geo_winds geo_raw --rows-dir rows
```

Each shard decoder takes one or more shard directories and writes `rows/<product>_<tag>.parquet`;
`--tag` defaults to the name of the first shard directory. `metar` reads the positions
of the airports of text bulletins from a PrepBUFR table (step 3) and drops the reports
that duplicate a SYNOP report of `rows/levels_*.parquet`, so run it after
`convert_shard`.

### 3. Build the tables

NOAA dumps, one cycle at a time:

```bash
python -m scripts.low_latency.preprocess.noaa_conv_tables conv 2026010100 \
    --kind gdas --dump-dir dumps --cache-dir cache/gdas --out tables/gdas
python -m scripts.low_latency.preprocess.noaa_conv_tables satwnd 2026010100 \
    --kind gdas --dump-dir dumps --cache-dir cache/gdas --out tables/gdas
python -m scripts.low_latency.preprocess.noaa_rad_tables all \
    --kind gfs --dump-dir dumps --cache-dir cache/gfs --out tables/gfs
```

`--kind` is `gfs`, `gdas` or, for `noaa_conv_tables`, `archive` (earth2studio downloads
the GDAS dump from NOAA's open-data archive; it includes the restricted aircraft
reports, types 131, 133, 134, 135 and 231, 233, 234, 235, that the NOMADS `.nr` files
leave out).

**Each kind must have its own `--cache-dir`.** The dump files are decoded by
earth2studio's NNJA sources, whose cache is keyed by the archive URI of the cycle, and
that URI is the same for the GFS-cutoff dump, the GDAS dump and the archive copy. In a
shared cache the first file linked or downloaded for a cycle is decoded for all three.
`noaa_dumps.use_cache` records the kind in `CACHE/DUMP_KIND` and refuses a directory
used for another kind.

WIS2 radiances, per cycle:

```bash
python -m scripts.low_latency.preprocess.radiances_cycles all 2026-01-01T00 2026-01-01T12 \
    --shards shards/a shards/b --out tables/wis2 --reference-dir tables/gdas
```

The conventional, GPS-RO and wind tables of WIS2 are cut from the rows in Python at run
time (next step), because they depend on the arrival cutoff.

### 4. Run the analysis

The tables are in the schema of this repository's `healda`; run the analysis with it.
An older `healda` does not read the IASI and CrIS tables, whose channel columns hold
brightness temperature (`brightness_temperature__ch_NNNNN`).

GDAS tables for the frames before the analysis time, WIS2 observations that had arrived
one hour after it for the last frame:

```python
import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa

from healda.inference import load_da_model
from scripts.low_latency.preprocess import gpsro, metar, tables, winds

T = pd.Timestamp("2026-01-01 12:00")  # analysis time
cutoff = T + pd.Timedelta(hours=1)  # wall-clock time of the run
model = load_da_model("healda.checkpoint", "cuda")

# Frames before T: NOAA dumps.
streams = ("prepbufr", "gpsro", "satwnd")
noaa = {k: tables.read_cycle_tables(f"tables/gdas/{k}") for k in streams}
inputs = {k: {c: t for c, t in noaa[k].items() if c < T} for k in streams}


def like(table, example):
    return table.select(example.column_names).cast(example.schema)


# Frame T, conventional: WIS2 reports that had arrived by the cutoff.
arrived = (cutoff - pd.Timestamp("1970-01-01")).total_seconds()
rows = pd.concat(pd.read_parquet(f) for f in glob.glob("rows/levels_*.parquet"))
rows = tables.dedupe(rows[rows["lm"] <= arrived])
conventional = tables.prepbufr_tables(rows, cycles=[T])[T]
more = [
    metar.tables_at(cutoff, [T], metar.load_rows("rows")).get(T),
    winds.tables_at(cutoff, [T], winds.load_rows("rows", "profile"), "profile").get(T),
]
inputs["prepbufr"][T] = pa.concat_tables(
    [conventional, *(like(t, conventional) for t in more if t is not None)]
)

# Frame T, GPS-RO and satellite winds, in the schema of the NOAA tables.
occultations = gpsro.tables_at(cutoff, [T], gpsro.load_rows("rows"))[T]
inputs["gpsro"][T] = like(occultations, next(iter(noaa["gpsro"].values())))
amv = winds.tables_at(cutoff, [T], winds.load_rows("rows", "satwnd")).get(T)
if amv is not None:
    inputs["satwnd"][T] = like(amv, next(iter(noaa["satwnd"].values())))

# Radiances: NOAA tables before T, WIS2 footprints that had arrived by the cutoff at T.
# IASI has NOAA tables only: it contributes to the frames before T.
satellite = {}
for sensor in ("atms", "amsua", "mhs", "cris", "iasi"):
    cycles = tables.read_cycle_tables(f"tables/gdas/{sensor}")
    satellite[sensor] = {c: t for c, t in cycles.items() if c < T}
    if not os.path.exists(f"tables/wis2/{sensor}/{T:%Y%m%d%H}.parquet"):
        continue
    table = tables.read_cycle_tables(f"tables/wis2/{sensor}", [T])[T]
    arrival = np.load(f"tables/wis2/{sensor}/{T:%Y%m%d%H}_arrival.npy")
    satellite[sensor][T] = table.filter(pa.array(arrival <= np.datetime64(cutoff)))

analysis = model.run_analysis(
    [T],
    prepbufr_tables=inputs["prepbufr"],
    gpsro_tables=inputs["gpsro"],
    satwnd_tables=inputs["satwnd"],
    satellite_tables=satellite,
)
```

The NWS METAR reports replace the WIS2 METAR rows (`metar.tables_at` above); the two
hold the same US reports, so use one:

```python
from scripts.low_latency.preprocess import metar_nws

nws = metar_nws.tables_at(cutoff, [T], metar_nws.load_rows("rows")).get(T)
```

The GOES and Himawari winds are appended to the satellite-wind table of frame `T`:

```python
from scripts.low_latency.preprocess import geo_winds

geo = geo_winds.tables_at(cutoff, [T], geo_winds.load_rows("rows", [T]))
if T in geo:
    example = next(iter(noaa["satwnd"].values()))
    parts = [like(geo[T], example)]
    if T in inputs["satwnd"]:
        parts.append(inputs["satwnd"][T])
    inputs["satwnd"][T] = pa.concat_tables(parts)
```

With the GFS-cutoff dump instead, frame `T` is
`tables.read_cycle_tables("tables/gfs/<stream>", [T])[T]` for each stream and sensor, and
the run can start when NOAA has posted the dump.

## Data sources and terms

The scripts download from third-party services. The terms below are a summary as
understood at the time of writing; they change, and users must check the current terms
of each source themselves before using or redistributing the data.

| Source | Terms | Attribution |
| --- | --- | --- |
| WIS2 global cache | core data of the WMO Unified Data Policy (Resolution 1, Cg-Ext(2021)): free and unrestricted | the originating centre, as named in the cache key |
| EUMETSAT products in WIS2 (Meteosat and Metop winds, Metop radiances) | EUMETSAT core data, CC BY 4.0 | EUMETSAT |
| NOAA NOMADS dumps; JPSS and GOES data on NOAA's open-data buckets | NOAA open data | attribution to NOAA is requested; use does not imply endorsement by NOAA |
| NNJA (NOAA-NASA Joint Archive of Observations for Earth System Reanalysis) | CC BY 4.0 | cite <https://psl.noaa.gov/data/nnja_obs/> |
| NWS METAR text | US government data | NOAA / National Weather Service |
| Himawari data on NOAA's open-data bucket | produced and managed by the Japan Meteorological Agency (JMA) | NOAA and JMA request attribution |

## Known limitations

Numbers are from a validation against the GDAS dumps over a few days (two to nine
cycles, depending on the family).

General

- Quality marks are fixed. Every WIS2 conventional value has PrepBUFR quality mark 2
  (not checked), which the loader accepts; `sdmedit_wind_quality_mark` is null. The only
  screening is `tables.sanity_screen` (range limits, a temperature ceiling by pressure
  and a 10 K sounding spike test). NOAA's quality control is not reproduced.
- WIS2 holds a subset of what GDAS holds. Per cycle about 103,000 temperature values
  reached the model from WIS2 against 174,000 from GDAS, and 67,000 pressure values
  against 111,000. About 2,100 METAR airports, 340 US coastal and buoy platforms, 430 to
  570 land SYNOP stations and 35 radiosonde stations of GDAS are not in the cache. No
  aircraft data other than AMDAR bulletins of the GTS gateways are decoded.
- AMSU-B and AIRS have no WIS2 source.
- `archive_loop.sh` does not download the GOES and Himawari files; run
  `download_geo_winds` separately.

Conventional (`convert_shard`)

- Radiosonde wind rows (type 220) and pilot-balloon rows on pressure levels (type 221)
  carry no height, and the loader drops them.
- Radiosonde levels are thinned to one level per 3 % of pressure plus the surface,
  standard, tropopause and maximum-wind levels: a median of 102 levels against 182 in
  GDAS.
- Station pressure is derived from mean-sea-level pressure where it is not reported
  (2 % of land rows, with rms 3.5 hPa against GDAS; 44 % of marine rows, where it is
  exact). Derived rows have `derived_p` = 1.
- Humidity is derived from dewpoint with one saturation formula; sonde humidity is
  1.5 % higher than GDAS at the median.
- Reports without a station identifier, text-only SYNOP and text TEMP bulletins are not
  decoded. Type 183 is not produced.
- `tables.dedupe` keys on station, minute, type and pressure rounded to 0.1 hPa. It
  merged about 670 distinct rows per cycle and left about 1,500 repeated copies.
- Aircraft pressure is the standard-atmosphere pressure of the reported altitude.

METAR (`metar`)

- The cache holds METAR-class reports from two publishers only: about 21 to 23 % of the
  GDAS METAR stations, mostly US airports.
- The report class is assigned from the form of the station identifier.
- Station pressure of text reports is the altimeter setting reduced with the elevation
  of the station catalogue; a station absent from the catalogue is dropped. Variable
  wind directions are missing values and gusts are ignored.
- A report within 3 km and 30 min of a WMO SYNOP report is dropped; NOAA keeps both.

NWS METAR (`metar_nws`)

- Validated against the GFS-cutoff PrepBUFR of three cycles: 4,570 of the 4,571 type
  187 stations of the dump are in the files and every report of the dump has a match at
  the same station and minute. Temperature and wind agree (rms 0.04 C and 0.04 m/s).
- Station pressure is the altimeter setting reduced with the elevation of the
  aviationweather.gov station table, which differs from NOAA's elevation for 86 % of
  the stations (median 3 m, more than 50 m for 99 stations). Pressure differs from the
  dump by 0.04 hPa rms where the two elevations agree and by 14 hPa rms over all
  matched reports (0.11 hPa per metre of elevation difference).
- 861 stations are in the files and not in the dump. A report without an altimeter
  group takes its pressure from the SLP remark (`derived_p` = 1); the dump holds none of
  these reports.
- A report from a station absent from the station table is dropped (44 stations in the
  validation). Variable wind directions give no wind row and gusts are ignored.
- Arrival times have the resolution of the poll interval (10 min): the median delay
  from observation to arrival was 8 min, and 95 % of the reports arrived within 20 min.
- Reports are not checked against SYNOP reports of the same station.

Geostationary winds (`geo_winds`)

- Validated against the GDAS dumps of 2026-11-29 and 2026-11-30. The GOES-18 and
  GOES-19 winds of types 240, 245, 246 and 251 are the rows of the dump one to one
  (u and v within 0.04 to 0.26 m/s rms). The clear-sky water vapour winds (type 247)
  are 6 to 8 % more numerous than in the dump.
- The Himawari files are NOAA's product. The dump carries JMA's winds, a different
  product: there were 2 to 17 times more winds per type than in the dump, and 4 to 16 %
  of the dump's winds had a wind of the files within 15 min, with 1.3 to 2.3 m/s rms.
  The files are given JMA's subsets (NC005044 to NC005046) so that they take the
  Himawari report types; this typing is an assumption. The 3.9 um winds have no type
  and are left out of the tables.
- The only screening is the product's own quality flag and range limits. No quality
  indicator threshold is applied and `sdmedit_wind_quality_mark` is null.
- 54 to 78 % of the winds of a cycle window had arrived one hour after the cycle.
- Only GOES-18, GOES-19 and Himawari-9 are mapped.

GPS-RO (`gpsro`)

- No validation report was written for this decoder; the numbers come from its raw
  comparison output. WIS2 held 1,741 to 2,555 occultations per cycle against 5,268 to
  5,599 in GDAS; 46 % of the WIS2 occultations had arrived one hour after the cycle and
  79 % three hours after.
- Sources without a refractivity profile get one from an Abel inversion of the bending
  angle, with an exponential extrapolation of 7 km scale height above the top level.
  The derived heights and pressures (`impact_height_m`, `heit_at_impact_m`,
  `dry_pressure_hpa`, `blended_pressure_5km_hpa`) are therefore approximations for those
  sources. The blended pressure differed from GDAS by 3.1 % rms at 0 to 5 km, 4.4 % at
  20 to 40 km and 13.5 % at 40 to 60 km; bending angles by 2.9 to 3.5 % rms with no
  bias.

Winds (`winds`)

- WIS2 provides Meteosat and Metop AVHRR winds only: 22 % of the GDAS satellite-wind
  rows are of a family WIS2 carries.
- The GSI type of Metop AVHRR winds is assumed: single-satellite winds with wind
  computation method 1 are typed as NC005081 (type 244). No Metop wind matched a GDAS
  wind in the validation, so this typing is not validated. Dual and triple Metop
  products carry satellite identifiers 852 and 853, have no type and are left out of
  the tables.
- Meteosat winds are typed with the NC005067 to NC005069 templates by wind computation
  method. Matched winds agree with GDAS to 0.05 m/s rms.
- Wind-profiler heights are taken as heights above mean sea level and the pressure is
  the standard-atmosphere pressure of that height. GDAS held no profiler reports of
  type 228 in the validation, so these rows are not validated.

WIS2 radiances (`radiances_cycles`)

- ATMS values are antenna temperatures, as in the archive. CrIS is identical to NOAA's
  dump.
- AMSU-A and MHS values differ from NOAA's dumps: EUMETSAT-sourced minus NOAA is +0.39
  to +1.09 K for AMSU-A and +0.08 to +0.40 K for MHS, depending on the channel. The
  cause is not established. NOAA also blanks channels (Metop-B AMSU-A 3, 6 and 15,
  Metop-C AMSU-A 4) that the WIS2 files carry.
- Footprint counts are 0.1 to 0.6 % lower than NOAA's for ATMS, MHS and CrIS and 3 to
  5 % lower for AMSU-A. 84 to 89 % of the footprints had arrived when the window closed
  (cycle + 3 h).
- `radiances.py` holds an IASI decode that `radiances_cycles` does not expose: the
  cache holds a 500-channel subset with 29 of the 32 `ir32` channels, and no IASI table
  was validated.

NOAA dumps (`noaa_conv_tables`, `noaa_rad_tables`)

- The GFS-cutoff radiance dump holds 69 to 90 % of the footprints of the GDAS dump,
  depending on the sensor.
- The builders use earth2studio's cache layout (`local_path` of the archive URI) to
  feed it local files.
