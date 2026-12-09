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
* ``frequency``: TransnetBW 1-s frequency cannot be fetched by script
  (copyright; Zenodo refuses automated clients); prints the manual steps.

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
import time
from zoneinfo import ZoneInfo

import pandas as pd

from open_energy_lab.core.credentials import read_credentials
from open_energy_lab.demand.enedis import (
    ENEDIS_DATASETS_URL,
    fetch_enedis_raw,
    fetch_enedis_table_csv,
)
from open_energy_lab.market.fcr_prices import (
    fcr_cooperation_results_url,
    fetch_fcr_cooperation_day,
    fetch_rte_procured_reserves,
    parse_fcr_cooperation_day,
)
from open_energy_lab.weather.pvgis_series import fetch_pvgis_series, pvgis_series_url

DEFAULT_START = date(2023, 11, 1)
DEFAULT_END = date(2024, 10, 31)  # inclusive, the Enedis load year (decision 13)
PVGIS_SITE = {"latitude": 45.76, "longitude": 4.84, "peak_power_kw": 1.0,
              "loss_percent": 14.0, "tilt_deg": 35.0, "azimuth_deg": 0.0}
PVGIS_YEARS = range(2005, 2024)
ENEDIS_CURVES = {"RES1_3-6kVA": "3ket93wc3f10d6z-rym-eyn6",
                 "RES2_3-6kVA": "abqtc7nb39rpdemk0pm3ssbx"}
ENEDIS_CHARACTERISTICS = "7qfw76boszg70pojeei4tvti"
FREQUENCY_STEPS = """\
TransnetBW frequency (decision 1) is downloaded by hand and never redistributed:
  1. Open https://zenodo.org/record/5105820 (pre-processed TransnetBW frequency,
     via https://kit-iai-dracos.github.io/PGF_IAI/database/).
  2. Download the yearly files and put them in {folder}.
"""
SOURCES = ("fcr-prices", "rte", "pvgis", "enedis", "frequency")
PARIS = ZoneInfo("Europe/Paris")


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


def download_pvgis(folder: Path, *, force: bool = False,
                   transport: Callable[[str], bytes] | None = None) -> None:
    files = {}
    for year in PVGIS_YEARS:
        path = folder / f"lyon_{year}.json"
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


def check_frequency(folder: Path) -> bool:
    present = folder.is_dir() and any(folder.iterdir())
    print(f"frequency: {'files present in ' + str(folder) if present else 'missing'}")
    if not present:
        print(FREQUENCY_STEPS.format(folder=folder))
    return present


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
        "rte": lambda: download_rte(data / "rte_procured_reserves", args.start, args.end,
                                    force=args.force, env_file=args.env_file),
        "pvgis": lambda: download_pvgis(data / "pvgis", force=args.force),
        "enedis": lambda: download_enedis(data / "enedis", force=args.force),
    }
    for source in chosen:
        if source == "frequency":
            if not check_frequency(data / "frequency"):
                failed.append(source)
            continue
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


def _provenance(folder: Path, *, source: str, url: str, files: dict[str, str], note: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {"source": source, "url": url, "note": note,
              "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "sha256": files}
    (folder / "SOURCE.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
