"""Member draws and series on synthetic curves and PV (decisions 13 and 16)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fcr_community.community import draw_members, member_series, split_curves


def test_split_is_50_25_25_disjoint_and_order_free():
    ids = [str(100 + i) for i in range(500)]
    split = split_curves(ids)
    assert [len(split[k]) for k in ("train", "validation", "test")] == [250, 125, 125]
    assert len(set().union(*split.values())) == 500
    assert split_curves(ids[::-1]) == split


def test_draws_follow_decision_16():
    ids = [str(i) for i in range(125)]
    members = draw_members(ids, 100, seed=1)
    assert len({m.curve_id for m in members}) == 100
    assert {m.pv_kwc for m in members} == {3.0, 6.0, 9.0}
    assert {(m.battery.capacity_kwh, m.battery.max_discharge_kw) for m in members} == {(5, 2.5), (10, 5), (15, 6)}
    mixed = draw_members(ids, 50, seed=1, mixed=True)
    assert sum(m.battery is not None for m in mixed) == 10 == sum(m.pv_kwc > 0 for m in mixed)
    with pytest.raises(ValueError):
        draw_members(ids, 126, seed=1)


def _curves():
    # Week 13 of 2024 (Mon 25 - Sun 31 March, DST on Sunday): W = 1000 * weekday + 10 * half-hour.
    local = pd.date_range(pd.Timestamp("2024-03-25", tz="Europe/Paris"),
                          pd.Timestamp("2024-04-01", tz="Europe/Paris"), freq="30min", inclusive="left")
    values = 1000 * local.day_of_week.to_numpy() + 1000 + 10 * (local.hour * 2 + local.minute // 30).to_numpy()
    return pd.DataFrame({"a": values, "b": 2 * values}, index=local.tz_convert("UTC"))


def _pv(year, slope):
    t = pd.date_range(f"{year}-01-01 00:10", f"{year}-12-31 23:10", freq="h", tz="UTC")
    return pd.Series(slope * (t - t[0]).total_seconds() / 3600, index=t)


def test_series_map_week_weekday_and_clock_time():
    members = draw_members(["a", "b"], 2, seed=0)
    pv = {2018: _pv(2018, 1.0), 2005: _pv(2005, 0.0)}
    index, load, pv_kw = member_series(members, _curves(), pv, [date(2018, 4, 1)])  # week 13 Sunday

    assert len(index) == 96
    col = [m.curve_id for m in members].index("a")
    expected = (7000 + 10 * (np.arange(96) // 2)) / 1000
    expected[8:12] = 7.030  # the 23-h source day has no 02:xx: held from 01:30
    np.testing.assert_allclose(load[:, col], expected)
    np.testing.assert_allclose(load[:, 1 - col], 2 * expected)
    mid = pd.Timestamp("2018-04-01 00:07:30", tz="Europe/Paris").tz_convert("UTC")
    hours = (mid - pd.Timestamp("2018-01-01 00:10", tz="UTC")).total_seconds() / 3600
    np.testing.assert_allclose(pv_kw[0], [m.pv_kwc * hours / 1000 for m in members])


def test_a_23_hour_day_has_92_steps():
    members = draw_members(["a"], 1, seed=0)
    index, load, pv_kw = member_series(members, _curves(), {2005: _pv(2005, 0.0)}, [date(2024, 3, 31)])
    assert len(index) == len(load) == len(pv_kw) == 92
    assert load[8, 0] == pytest.approx(7.060)  # local 03:00 on both days


def test_sensitivity_values_reach_every_battery():
    members = draw_members([str(i) for i in range(20)], 10, seed=0, efficiency=0.95, soc_limits=(0.1, 0.9))
    assert {(m.battery.charge_efficiency, m.battery.discharge_efficiency, m.battery.min_soc,
             m.battery.max_soc, m.battery.initial_soc) for m in members} == {(0.95, 0.95, 0.1, 0.9, 0.5)}
