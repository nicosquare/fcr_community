from pathlib import Path

import numpy as np

from fcr_community.paper_figures import DOWNSAMPLE_S, community_day, rules_day, synthetic_day, write_all


def test_synthetic_day_fails_only_the_event_product() -> None:
    _, _, _, metrics = synthetic_day()
    assert metrics["non_delivery"].tolist() == [False, False, True, False, False, False]


def test_community_fails_the_event_product_and_the_virtual_battery_does_not() -> None:
    day = community_day()
    assert day["metrics"]["non_delivery"].tolist() == [False, False, True, False, False, False]
    assert not day["virtual_metrics"]["non_delivery"].any()
    assert int(np.argmax(day["pooled"] >= 1000.0)) + 1 == 5


def test_figures_are_written_with_downsampled_data(tmp_path: Path) -> None:
    paths = write_all(tmp_path)
    assert all(p.exists() for p in paths)
    data = np.loadtxt(tmp_path / "data/fcr_day.dat", skiprows=1)
    assert data.shape == (24 * 3600 // DOWNSAMPLE_S, 5)
    day = (tmp_path / "fcr_day.tex").read_text()
    assert "figures/data/fcr_day.dat" in day and day.count(r"\fill[red!10]") == 3  # one per panel
    community = np.loadtxt(tmp_path / "data/community_day.dat", skiprows=1)
    assert community.shape == (24 * 3600 // DOWNSAMPLE_S, 7)


def test_rules_flag_only_the_depleted_community() -> None:
    rules = rules_day(community_day())
    assert rules["offers"].tolist() == [0.0] * 4 + [1000.0] * 5 + [2000.0] * 3
    assert [e.deviation for e in rules["events"]["community"]] == [False] * 4 + [True] * 3
    assert not any(e.deviation for e in rules["events"]["virtual"])
    held_f4 = [e for e in rules["events"]["held"] if e.check == "F4" and e.direction > 0]
    assert held_f4 and not any(e.deviation for e in held_f4)  # a 10 s feed passes F4
