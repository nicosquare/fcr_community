from datetime import date
import io
import zipfile

import pandas as pd

from fcr_community.download import check_frequency, download_fcr_prices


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


def test_missing_frequency_prints_manual_steps(tmp_path, capsys):
    assert check_frequency(tmp_path / "frequency") is False
    assert "zenodo.org/record/5105820" in capsys.readouterr().out
