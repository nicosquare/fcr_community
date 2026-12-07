from pathlib import Path

import numpy as np

from fcr_community.paper_figures import DOWNSAMPLE_S, synthetic_day, write_all


def test_synthetic_day_fails_only_the_event_product() -> None:
    _, _, _, metrics = synthetic_day()
    assert metrics["non_delivery"].tolist() == [False, False, True, False, False, False]


def test_figures_are_written_with_downsampled_data(tmp_path: Path) -> None:
    paths = write_all(tmp_path)
    assert all(p.exists() for p in paths)
    data = np.loadtxt(tmp_path / "data/fcr_day.dat", skiprows=1)
    assert data.shape == (24 * 3600 // DOWNSAMPLE_S, 5)
    day = (tmp_path / "fcr_day.tex").read_text()
    assert "figures/data/fcr_day.dat" in day and day.count(r"\fill[red!10]") == 3  # one per panel
