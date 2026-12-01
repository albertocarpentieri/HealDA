# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

import pandas as pd
import pytest

from scripts.low_latency.preprocess import (
    levels,
    metar,
    metar_nws,
    metar_text,
    shards,
    tables,
)


def test_family_of_a_cache_key():
    core = "data/fr-meteofrance/data/core/weather/"
    assert (
        shards.family(core + "surface-based-observations/synop/a.bufr4")
        == "weather/surface-based-observations/synop"
    )
    assert (
        shards.family(core + "space-based-observations/noaa-20/atms/a.bin")
        == "weather/space-based-observations/noaa-20/atms"
    )
    gateway = "data/de-dwd-gts-to-wis2/data/core/I/S/M/A/01/EDZW/a.bufr"
    assert shards.family(gateway) == "gts:ISM"


def test_altimeter_setting_gives_standard_atmosphere_pressure():
    assert metar.altimeter_to_station_pressure(101325.0, 0.0) == 101325.0
    # ICAO standard atmosphere at 1000 m.
    assert metar.altimeter_to_station_pressure(101325.0, 1000.0) == pytest.approx(
        89875.0, abs=20.0
    )


def test_specific_humidity_prefers_dewpoint_then_relative_humidity():
    saturated = levels.specific_humidity(293.15, 293.15, None, 101325.0)
    assert saturated == pytest.approx(0.0145, rel=0.02)
    half = levels.specific_humidity(293.15, None, 50.0, 101325.0)
    assert half == pytest.approx(saturated / 2, rel=0.02)
    # A dewpoint above the temperature is not used.
    assert levels.specific_humidity(293.15, 300.0, None, 101325.0) is None


def test_wind_components_from_direction_and_speed():
    u, v = levels.uv(270.0, 10.0)
    assert u == pytest.approx(10.0)
    assert v == pytest.approx(0.0, abs=1e-9)
    assert levels.uv(400.0, 10.0) == (None, None)


def test_sonde_thinning_keeps_flagged_levels_and_three_percent_steps():
    standard = 65536
    sounding = [
        {"p": 100000.0, "flag": 0},
        {"p": 99900.0, "flag": standard},
        {"p": 99000.0, "flag": 0},
        {"p": 97000.0, "flag": 0},
        {"p": 85000.0, "flag": 0},
    ]
    kept = [level["p"] for level in levels.thin_levels(sounding)]
    assert kept == [100000.0, 99900.0, 85000.0]


def test_metar_text_report():
    bulletin = (
        "SAKO31 RKSI 010600\n"
        "METAR RKSI 010600Z 27010KT 9999 FEW030 M02/M08 Q1023 NOSIG=\n"
        "METAR RKSS 010600Z NIL=\n"
        "SPECI RKPC 010612Z VRB03KT CAVOK 12/ A2992="
    )
    first, second = metar_text.parse_bulletin(bulletin)
    assert (first["icao"], first["day"], first["hour"], first["minute"]) == (
        "RKSI",
        1,
        6,
        0,
    )
    assert first["wdir"] == 270.0
    assert first["wspd"] == pytest.approx(10 * 0.514444)
    assert first["T"] == pytest.approx(271.15)
    assert first["Td"] == pytest.approx(265.15)
    assert first["qnh"] == 102300.0
    assert second["speci"] and second["wdir"] is None
    assert second["T"] == pytest.approx(285.15) and second["Td"] is None
    assert second["qnh"] == pytest.approx(29.92 * 3386.389)


def test_prepbufr_tables_cycles_and_surface_height():
    cycle = pd.Timestamp("2025-01-01 06:00")
    seconds = (cycle - pd.Timestamp("1970-01-01")).total_seconds()
    nan = math.nan
    row = dict(
        lon=10.0,
        lat=50.0,
        elev=123.0,
        typ=181,
        cat=0.0,
        pob=1000.0,
        zob=nan,
        tob=5.0,
        qob=3000.0,
        uob=nan,
        vob=nan,
    )
    reports = pd.DataFrame(
        [
            dict(row, sid="A", t=seconds + 3600.0),
            # At cycle - 3 h a report is also in the previous cycle's table, at +3 h.
            dict(row, sid="B", t=seconds - 3 * 3600.0),
        ]
    )
    result = tables.prepbufr_tables(reports)
    assert sorted(result) == [cycle - pd.Timedelta(hours=6), cycle]
    current = result[cycle].to_pandas().set_index("SID")
    assert current.loc["A", "DHR"] == 1.0
    assert current.loc["B", "DHR"] == -3.0
    # A surface mass report takes the station elevation as its height.
    assert current.loc["A", "ZOB"] == 123.0
    assert current.loc["A", "PQM"] == tables.QUALITY_NOT_CHECKED
    assert math.isnan(current.loc["A", "WQM"])
    previous = result[cycle - pd.Timedelta(hours=6)].to_pandas()
    assert list(previous["SID"]) == ["B"] and previous["DHR"][0] == 3.0


def test_nws_metar_report():
    report = metar_nws.parse_report(
        "KMCX 010955Z AUTO 00000KT 7SM CLR M02/M03 A3023 RMK AO2 SLP245 T10181030"
    )
    assert (report["sid"], report["day"], report["hour"], report["minute"]) == (
        "KMCX",
        1,
        9,
        55,
    )
    assert report["auto"] and report["cor"] == 0
    assert report["wspd"] == 0.0 and report["wdir"] == 0.0
    # The remark gives tenths of a degree.
    assert report["T"] == pytest.approx(-1.8) and report["Td"] == pytest.approx(-3.0)
    assert report["alt"] == pytest.approx(30.23 * 33.8639)
    assert report["slp"] == pytest.approx(1024.5)

    corrected = metar_nws.parse_report("CYVR 010900Z CCB VRB03KT 15SM 08/ Q1013")
    assert corrected["cor"] == 2 and corrected["vrb"] and corrected["wdir"] is None
    assert corrected["T"] == 8.0 and corrected["Td"] is None
    assert corrected["alt"] == 1013.0
    assert metar_nws.parse_report("KABC 010900Z NIL") is None


def test_nws_metar_rows():
    report = metar_nws.parse_report("KDEN 010953Z 27010KT 10SM CLR 05/M05 A3000")
    mass, wind = metar_nws.report_rows(report, 0.0, 60.0, 0, (39.85, 255.34, 1656.0))
    assert (mass["typ"], wind["typ"]) == (187, 287)
    # 30.00 inHg (1015.9 hPa) at 1656 m is about 832 hPa.
    assert mass["pob"] == pytest.approx(832.0, abs=1.0)
    assert mass["zob"] == 1656.0 and mass["tob"] == 5.0 and mass["qob"] > 0
    assert wind["uob"] == pytest.approx(10 * 0.514444) and abs(wind["vob"]) < 1e-9
    assert metar_nws.station_pressure_from_altimeter(1013.25, 0.0) == pytest.approx(
        1013.25
    )


def test_geo_wind_file_names():
    geo_winds = pytest.importorskip("scripts.low_latency.preprocess.geo_winds")
    goes = geo_winds.parse_key(
        "ABI-L2-DMWF/2026/332/18/OR_ABI-L2-DMWF-M6C14_G19_s20263321800208_"
        "e20263321809516_c20263321825312.nc"
    )
    assert (goes["sat"], goes["said"], goes["swcm"], goes["subset"]) == (
        "goes19",
        273,
        1,
        "NC005030",
    )
    assert geo_winds.scan_day(goes) == "20261128"
    himawari = geo_winds.parse_key(
        "AHI-L2-FLDK-Winds/2026/11/29/1800/NDMW-AHI-C08CS_v1r2_h09_"
        "s202611291800209_e202611291809447_c202611291829000.nc"
    )
    assert (himawari["said"], himawari["target"], himawari["swcm"]) == (174, "clear", 5)
    assert geo_winds.scan_day(himawari) == "20261129"
    assert geo_winds.parse_key("OR_ABI-L2-CMIPF-M6C14_G19_s20263321800208.nc") is None
