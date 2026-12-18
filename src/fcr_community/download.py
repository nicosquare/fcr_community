"""Rebuild the study's inputs under ``data/`` (``uv run fcr-download``).

Sources and defaults follow docs/spec.md decisions 1, 13 and 15:

* ``fcr-prices``: FCR Cooperation results (regelleistung.net), one workbook
  per day plus ``fr_block_prices.csv``; default Nov 2023 - Oct 2024.
  Licence unclear: kept local, never committed.
* ``rte``: RTE balancing_capacity procured reserves (needs RTE_CLIENT_ID and
  RTE_CLIENT_SECRET, exported or in ``.env``); same default period.
* ``pvgis``: hourly PV for Lyon, 35 deg tilt, south, 14 % losses,
  1 kWc, every PVGIS-SARAH3 year 2005-2023.
* ``enedis``: fictitious curves RES1 and RES2 ]3-6 kVA] and the
  characteristics table (Licence Ouverte 2.0).
* ``frequency``: pre-processed TransnetBW 1-s frequency from Zenodo record
  5105820, the cleansed yearly zips 2012-2021 (about 2.8 GB), md5 checked.
  Copyright TransnetBW: kept local, never committed or redistributed.
  Zenodo refuses some hosts (403); then save the zips from the record page
  in a browser into ``data/frequency`` and rerun to check their md5.

Existing files are kept unless ``--force``. Each source folder gets a
``SOURCE.json`` with URLs, retrieval time and checksums.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import BinaryIO
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd

from open_energy_lab.core.credentials import read_credentials
from open_energy_lab.demand.enedis import (
    ENEDIS_DATASETS_URL,
    fetch_enedis_raw,
    fetch_enedis_table_csv,
)
from open_energy_lab.market.entsoe import (DEFAULT_ENTSOE_ENDPOINT, EntsoeMarketDataRequest,
                                           fetch_entsoe_day_ahead_prices)
from open_energy_lab.market.fcr_prices import (
    fcr_cooperation_results_url,
    fetch_fcr_cooperation_day,
    fetch_rte_procured_reserves,
    parse_fcr_cooperation_day,
)
from open_energy_lab.weather.pvgis_series import fetch_pvgis_series, pvgis_series_url

TIMEZONE = "Europe/Paris"  # French market and local clock time
PARIS = ZoneInfo(TIMEZONE)
PVGIS_FILE = "lyon_{year}.json"
MAIN_CURVES = "RES1_3-6kVA"  # decision 13 main case
DEFAULT_START = date(2023, 11, 1)
DEFAULT_END = date(2024, 10, 31)  # inclusive, the Enedis load year (decision 13)
PVGIS_SITE = {"latitude": 45.76, "longitude": 4.84, "peak_power_kw": 1.0,
              "loss_percent": 14.0, "tilt_deg": 35.0, "azimuth_deg": 0.0}
PVGIS_YEARS = range(2005, 2024)
ENEDIS_CURVES = {MAIN_CURVES: "3ket93wc3f10d6z-rym-eyn6",
                 "RES2_3-6kVA": "abqtc7nb39rpdemk0pm3ssbx"}
ENEDIS_CHARACTERISTICS = "7qfw76boszg70pojeei4tvti"
FREQUENCY_RECORD = "https://zenodo.org/api/records/5105820"
FREQUENCY_FILES = tuple(f"{year}_cleansed.zip" for year in range(2012, 2022))
SOURCES = ("fcr-prices", "spot", "rte", "pvgis", "enedis", "frequency")


def download_fcr_prices(folder: Path, start: date, end: date, *, force: bool = False,
                        transport: Callable[[str], bytes] | None = None,
                        pause_s: float = 0.5) -> Path:
    rows, files = [], {}
    for day in _days(start, end):
        path = folder / f"{day.isoformat()}.xlsx"
        if force or not path.exists():
            _write(path, fetch_fcr_cooperation_day(day, transport=transport))
            time.sleep(pause_s)
        workbook = path.read_bytes()
        files[path.name] = _sha256(workbook)
        rows += [(b.start.isoformat(), b.end.isoformat(), b.price_eur_per_mw)
                 for b in parse_fcr_cooperation_day(day, workbook)]
    table = folder / "fr_block_prices.csv"
    pd.DataFrame(rows, columns=["start", "end", "price_eur_per_mw"]).to_csv(table, index=False)
    _provenance(folder, source="FCR Cooperation results, regelleistung.net",
                url=fcr_cooperation_results_url(start), files=files,
                note="EUR per MW per product duration; licence unclear, keep local")
    return table


def download_rte(folder: Path, start: date, end: date, *, force: bool = False,
                 env_file: Path = Path(".env")) -> None:
    keys = read_credentials(("RTE_CLIENT_ID", "RTE_CLIENT_SECRET"), env_file=env_file)
    files = {}
    for day in _days(start, end):
        path = folder / f"{day.isoformat()}.json"
        if force or not path.exists():
            begin = datetime.combine(day, datetime.min.time(), PARIS)
            _write(path, fetch_rte_procured_reserves(
                begin, datetime.combine(day + timedelta(days=1), datetime.min.time(), PARIS),
                client_id=keys["RTE_CLIENT_ID"], client_secret=keys["RTE_CLIENT_SECRET"]))
        files[path.name] = _sha256(path.read_bytes())
    _provenance(folder, source="RTE balancing_capacity v5 procured_reserves",
                url="https://data.rte-france.com/cgu", files=files,
                note="reuse allowed with the source cited (CGU art. 9); price unit unchecked")


def download_spot(folder: Path, start: date, end: date, *, force: bool = False,
                  env_file: Path = Path(".env")) -> Path:
    """French day-ahead prices (ENTSO-E A44), hourly EUR/MWh, one request for the period."""
    table = folder / "fr_day_ahead.csv"
    if table.exists() and not force:
        return table
    token = read_credentials(("ENTSOE_API_TOKEN",), env_file=env_file)["ENTSOE_API_TOKEN"]
    prices = fetch_entsoe_day_ahead_prices(EntsoeMarketDataRequest(
        requested_start_utc=datetime.combine(start, datetime.min.time(), PARIS).astimezone(UTC),
        requested_end_utc=datetime.combine(end + timedelta(days=1), datetime.min.time(), PARIS).astimezone(UTC),
        source_endpoint=DEFAULT_ENTSOE_ENDPOINT, raw_retention_policy="digest_only",
        normalization_version="fcr-community-1"), api_token=token)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(p.interval.start_utc.isoformat(), p.value) for p in prices],
                 columns=["start_utc", "eur_per_mwh"]).to_csv(table, index=False)
    _provenance(folder, source="ENTSO-E Transparency Platform, day-ahead prices (A44), France",
                url="https://transparency.entsoe.eu/", files={table.name: _sha256(table.read_bytes())},
                note="hourly EUR/MWh; ENTSO-E terms of use, keep local")
    return table


def download_pvgis(folder: Path, *, force: bool = False,
                   transport: Callable[[str], bytes] | None = None) -> None:
    files = {}
    for year in PVGIS_YEARS:
        path = folder / PVGIS_FILE.format(year=year)
        if force or not path.exists():
            _write(path, fetch_pvgis_series(year=year, transport=transport, **PVGIS_SITE))
        files[path.name] = _sha256(path.read_bytes())
    _provenance(folder, source="PVGIS seriescalc v5.3 (PVGIS-SARAH3)",
                url=pvgis_series_url(year=PVGIS_YEARS[0], **PVGIS_SITE), files=files,
                note="hourly W per kWc at HH:10 UTC")


def download_enedis(folder: Path, *, force: bool = False,
                    transport: Callable[[str], bytes] | None = None) -> None:
    files = {}
    for name, dataset in ENEDIS_CURVES.items():
        path = folder / f"{name}.zip"
        if force or not path.exists():
            _write(path, fetch_enedis_raw(dataset, transport=transport))
        files[path.name] = _sha256(path.read_bytes())
    path = folder / "characteristics.csv"
    if force or not path.exists():
        _write(path, fetch_enedis_table_csv(ENEDIS_CHARACTERISTICS, transport=transport))
    files[path.name] = _sha256(path.read_bytes())
    _provenance(folder, source="Enedis open data, fictitious residential load curves",
                url=ENEDIS_DATASETS_URL, files=files, note="Licence Ouverte 2.0")


def download_frequency(folder: Path, *, force: bool = False,
                       opener: Callable[[str], BinaryIO] | None = None) -> None:
    """Stream the cleansed yearly zips to ``folder``, checking Zenodo's md5."""
    open_url = opener or (lambda url: urllib.request.urlopen(url, timeout=60))
    try:
        with open_url(FREQUENCY_RECORD) as response:
            entries = {e["key"]: e for e in json.load(response)["files"]}
    except urllib.error.HTTPError as error:
        if error.code == 403:
            raise RuntimeError("Zenodo refuses this host; save the <year>_cleansed.zip "
                               "files from https://zenodo.org/records/5105820 in a "
                               f"browser into {folder} and rerun") from error
        raise
    files = {}
    for name in FREQUENCY_FILES:
        entry, path = entries[name], folder / name
        expected = entry["checksum"].removeprefix("md5:")
        if force or not path.exists() or _file_hashes(path)[0] != expected:
            print(f"frequency: {name} ({entry['size'] / 1e6:.0f} MB)")
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(name + ".part")
            with open_url(entry["links"]["self"]) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if _file_hashes(partial)[0] != expected:
                partial.unlink()
                raise ValueError(f"{name}: md5 differs from the Zenodo record")
            partial.replace(path)
        files[name] = _file_hashes(path)[1]
    _provenance(folder, source="Kruse, Schaefer, Witthaut, Pre-Processed Power Grid "
                "Frequency Time Series v3 (doi:10.5281/zenodo.5105820), TransnetBW",
                url=FREQUENCY_RECORD, files=files,
                note="copyright TransnetBW: never commit or redistribute; naive CET/CEST times")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fcr-download", description=__doc__.split("\n")[0])
    parser.add_argument("--source", choices=("all", *SOURCES), action="append",
                        help="repeatable; default all except rte")
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args(argv)
    chosen = args.source or [s for s in SOURCES if s != "rte"]
    if "all" in chosen:
        chosen = list(SOURCES)
    data, failed = args.data_dir, []
    steps = {
        "fcr-prices": lambda: download_fcr_prices(data / "fcr_prices", args.start, args.end,
                                                  force=args.force),
        "spot": lambda: download_spot(data / "spot", args.start, args.end, force=args.force,
                                      env_file=args.env_file),
        "rte": lambda: download_rte(data / "rte_procured_reserves", args.start, args.end,
                                    force=args.force, env_file=args.env_file),
        "pvgis": lambda: download_pvgis(data / "pvgis", force=args.force),
        "enedis": lambda: download_enedis(data / "enedis", force=args.force),
        "frequency": lambda: download_frequency(data / "frequency", force=args.force),
    }
    for source in chosen:
        print(f"{source}: downloading")
        try:
            steps[source]()
            print(f"{source}: done")
        except Exception as error:  # report and go on with the other sources
            print(f"{source}: failed ({type(error).__name__}: {error})")
            failed.append(source)
    return 1 if failed else 0


def _days(start: date, end: date):
    if end < start:
        raise ValueError("end is before start")
    return (start + timedelta(days=i) for i in range((end - start).days + 1))


def _write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    partial.replace(path)


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _file_hashes(path: Path) -> tuple[str, str]:
    """(md5, sha256) of a file read in chunks: the frequency zips are large."""
    md5, sha256 = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _provenance(folder: Path, *, source: str, url: str, files: dict[str, str], note: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {"source": source, "url": url, "note": note,
              "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "sha256": files}
    (folder / "SOURCE.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
