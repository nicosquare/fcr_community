"""Rolling runner (decisions 20 and 21) on synthetic curves, PV, prices and frequency."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fcr_community.community import draw_members
from fcr_community.runner import (
    apply_overrides, clock_frequency, corrected_baseline, grid_bill, pair_frequency_day, shortfall_charge,
    simulate,
)

TEST = (date(2020, 4, 1), date(2021, 3, 31))


def test_pairing_takes_the_same_date_or_the_nearest_kept_day():
    kept = [date(2020, 11, 5), date(2020, 11, 9), date(2021, 2, 28), date(2019, 11, 6)]
    assert pair_frequency_day(date(2023, 11, 5), kept, TEST) == date(2020, 11, 5)
    assert pair_frequency_day(date(2023, 11, 6), kept, TEST) == date(2020, 11, 5)  # 2019 is outside the window
    assert pair_frequency_day(date(2024, 2, 29), kept, TEST) == date(2021, 2, 28)


def test_clock_frequency_skips_or_repeats_the_dst_hour():
    values, normal = np.arange(86400.0), date(2020, 6, 1)
    spring, autumn = clock_frequency(date(2024, 3, 31), values, normal), clock_frequency(date(2024, 10, 27), values, normal)
    assert spring.size == 82800 and spring[7200] == 3 * 3600
    assert autumn.size == 90000 and autumn[3 * 3600] == 2 * 3600


def test_a_23_hour_source_day_lends_its_1_am_hour_to_the_missing_2_am():
    values = np.arange(82800.0)  # 2021-03-28: 00:00-01:59 then 03:00 onwards
    out = clock_frequency(date(2024, 6, 1), values, date(2021, 3, 28))
    assert out.size == 86400 and out[2 * 3600] == 3600 and out[3 * 3600] == 7200


def test_correction_stays_within_the_power_the_reserve_leaves():
    # planned 1 kW charge; load 3 kW above forecast asks 2 kW discharge, but 5 kW - 4 kW reserve leaves 1 kW
    out = corrected_baseline(np.array([[1.0, 1.0]]), np.array([[3.0, -0.5]]), np.array([[4.0, 0.0]]),
                             np.full(2, 5.0), np.full(2, 5.0))
    np.testing.assert_allclose(out, [[-1.0, 1.5]])


def test_overrides_read_toml_values_and_reject_unknown_keys():
    config = {"period": {"end": date(2024, 10, 31)}, "community": {"size": 50}}
    apply_overrides(config, ["period.end=2023-11-30", "community.size=100"])
    assert config == {"period": {"end": date(2023, 11, 30)}, "community": {"size": 100}}
    try:
        apply_overrides(config, ["community.sise=3"])
    except KeyError:
        pass
    else:
        raise AssertionError("typo accepted")


@pytest.mark.parametrize("replan", [{}, {"replan_hours": 1.0, "decay_hours": 2.0}, {"sell": False}])  # daily; hourly (decision 23); SC
def test_two_days_carry_the_battery_state_and_deliver_mild_frequency(replan):
    local = pd.date_range(pd.Timestamp("2023-11-01", tz="Europe/Paris"), periods=48 * 7 * 10, freq="30min")
    curves = pd.DataFrame({"a": 400.0 + 200 * (local.hour >= 18), "b": 300.0}, index=local.tz_convert("UTC"))
    pv = {y: pd.Series(np.clip(np.sin((t.hour - 6) / 12 * np.pi), 0, None) * 800,
                       index=t) for y in range(2005, 2024)
          for t in [pd.date_range(f"{y}-01-01 00:10", f"{y}-12-31 23:10", freq="h", tz="UTC")]}
    starts = pd.date_range(pd.Timestamp("2023-12-01", tz="Europe/Paris"), periods=6 * 20, freq="4h")
    prices = pd.DataFrame({"start": starts, "price_eur_per_mw": 50.0})
    seconds = np.arange(86400)
    frequency = lambda day: 50.0 + 0.03 * np.sin(2 * np.pi * seconds / 3600)
    members = draw_members(["a", "b"], 2, seed=1)

    blocks, flows = simulate(members, curves, pv, prices, frequency, date(2023, 12, 6), date(2023, 12, 7),
                             retail={"import": 0.1361, "shared": 0.0437, "export": 0.011}, **replan)

    sold = blocks["reserve_kw"] > 0
    assert len(blocks) == 12 and (sold.all() if replan.get("sell", True) else not sold.any())
    assert not blocks["non_delivery"].any() and not (blocks["e_e"] > 1e-9).any()  # NaN: nothing sold
    assert flows["net_kw"].shape == flows["stored_kwh"].shape == (192, 2)
    assert (np.diff(flows["time"]) == 900).all()  # one continuous run across midnight and 08:00
    capacity = np.array([m.battery.capacity_kwh for m in members])
    assert (flows["stored_kwh"] >= 0.05 * capacity - 1e-9).all() and (flows["stored_kwh"] <= 0.95 * capacity + 1e-9).all()


def test_grid_bill_nets_member_meters_inside_the_community():
    net = np.array([[2.0, -1.0], [-4.0, 0.0]])  # kW per 15 min: a imports 2, b exports 1; then a exports 4
    bill = grid_bill(net, {"import": 0.2, "shared": 0.05, "export": 0.01})
    assert bill["import_kwh"] == 0.5 and bill["export_kwh"] == 1.25 and bill["shared_kwh"] == 0.25
    assert np.isclose(bill["bill_eur"], 0.2 * 0.25 + 0.05 * 0.25 - 0.01 * 1.0)


def test_shortfall_charge_pays_back_the_price_plus_spot_or_a_fifth_of_it():
    blocks = pd.DataFrame({"start": ["2024-01-15 00:00:00+01:00", "2024-01-15 04:00:00+01:00"],
                           "hours": [4.0, 4.0], "price_eur_per_mw": [8.0, 8.0], "unheld_kw": [500.0, 0.0]})
    spot = pd.Series([10.0, -1.0, 0.1, 100.0, 50.0, 50.0, 50.0, 50.0],
                     index=pd.date_range("2024-01-14 23:00", periods=8, freq="h", tz="UTC"))
    # 2 EUR/MW/h; per hour max(0.4, |spot|) = 10, 1, 0.4, 100; 0.5 MW unheld
    assert np.allclose(shortfall_charge(blocks, spot), [0.5 * (4 * 2 + 111.4), 0.0])
