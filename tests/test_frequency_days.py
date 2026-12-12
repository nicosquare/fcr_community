"""fcr-frequency-days on a synthetic Zenodo-shaped zip (no TransnetBW data)."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd

from fcr_community.frequency_days import build_frequency_days


def _record_zip(path, values):
    times = pd.date_range("2021-03-01", periods=len(values), freq="1s").strftime("%Y-%m-%d %H:%M:%S")
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("2021.csv", "".join(f"{t},{v:.6f}\n" for t, v in zip(times, values)))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("2021_cleansed/TransnetBW/2021.zip", inner.getvalue())


def test_kept_days_are_saved_and_a_done_year_is_skipped(tmp_path, capsys):
    values = 50.0 + 0.01 * np.sin(np.arange(2 * 86400) / 600)
    values[86400 + 3600] = 50.3  # spike on 2 March: dropped
    _record_zip(tmp_path / "2021_cleansed.zip", values)

    assert build_frequency_days(tmp_path, tmp_path / "days") == 1
    day = np.load(tmp_path / "days" / "2021-03-01.npy")
    assert day.dtype == np.float32 and len(day) == 86400
    np.testing.assert_allclose(day, values[:86400], atol=1e-5)
    assert not (tmp_path / "days" / "2021-03-02.npy").exists()
    assert json.loads((tmp_path / "days" / "2021.json").read_text())["days"] == ["2021-03-01"]

    capsys.readouterr()
    assert build_frequency_days(tmp_path, tmp_path / "days") == 1
    assert capsys.readouterr().out == ""
