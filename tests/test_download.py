from datetime import date
import hashlib
import io
import json
import zipfile

import pandas as pd

import pytest

from fcr_community.download import FREQUENCY_FILES, download_fcr_prices, download_frequency


def _workbook(price: float) -> bytes:
    cells = (
        '<row r="1"><c r="A1" t="inlineStr"><is><t>PRODUCTNAME</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>FRANCE_SETTLEMENTCAPACITY_PRICE_[EUR/MW]</t></is></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>NEGPOS_00_04</t></is></c>'
        f'<c r="B2" t="n"><v>{price}</v></c></row>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{cells}</sheetData></worksheet>",
        )
    return buffer.getvalue()


def test_fcr_prices_are_cached_per_day_and_tabulated(tmp_path):
    calls = []

    def transport(url: str) -> bytes:
        calls.append(url)
        return _workbook(float(len(calls)))

    table = download_fcr_prices(tmp_path, date(2024, 6, 1), date(2024, 6, 2),
                                transport=transport, pause_s=0)
    download_fcr_prices(tmp_path, date(2024, 6, 1), date(2024, 6, 2),
                        transport=transport, pause_s=0)

    assert len(calls) == 2  # the second run reuses the stored workbooks
    prices = pd.read_csv(table)
    assert prices["price_eur_per_mw"].tolist() == [1.0, 2.0]
    assert prices["start"].iloc[1] == "2024-06-02T00:00:00+02:00"
    assert (tmp_path / "SOURCE.json").exists()


def _zenodo(bodies: dict[str, bytes], calls: list[str]):
    # shape of https://zenodo.org/api/records/5105820 (checked 2026-12-11)
    entries = [{"key": name, "size": len(body),
                "checksum": "md5:" + hashlib.md5(body).hexdigest(),
                "links": {"self": f"https://z/{name}/content"}}
               for name, body in bodies.items()]

    def opener(url: str):
        calls.append(url)
        if url.startswith("https://z/"):
            return io.BytesIO(bodies[url.split("/")[3]])
        return io.BytesIO(json.dumps({"files": entries}).encode())
    return opener


def test_frequency_zips_are_md5_checked_and_cached(tmp_path):
    bodies, calls = {name: name.encode() for name in FREQUENCY_FILES}, []
    download_frequency(tmp_path, opener=_zenodo(bodies, calls))
    download_frequency(tmp_path, opener=_zenodo(bodies, calls))

    assert len(calls) == 2 + len(FREQUENCY_FILES)  # the second run only reads the record
    assert (tmp_path / FREQUENCY_FILES[0]).read_bytes() == FREQUENCY_FILES[0].encode()
    assert json.loads((tmp_path / "SOURCE.json").read_text())["sha256"].keys() == set(FREQUENCY_FILES)


def test_frequency_download_with_a_wrong_md5_leaves_no_file(tmp_path):
    bodies = {name: name.encode() for name in FREQUENCY_FILES}
    opener = _zenodo(bodies, [])
    bodies[FREQUENCY_FILES[0]] = b"corrupted"  # served body no longer matches the record
    with pytest.raises(ValueError, match="md5"):
        download_frequency(tmp_path, opener=opener)
    assert not any(tmp_path.iterdir())
