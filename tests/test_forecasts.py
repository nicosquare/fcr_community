"""Forecasts of decision 14 on synthetic curves, PV and prices."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from fcr_community.community import draw_members, member_series
from fcr_community.forecasts import (
    forecast_block_prices, forecast_inputs, horizon, load_history_is_real,
)


def _curves(weeks):
    # One household over the load year's calendar: W = 100 * (days since start) + 10 * half-hour.
    local = pd.date_range(pd.Timestamp("2023-11-01", tz="Europe/Paris"),
                          pd.Timestamp("2023-11-01", tz="Europe/Paris") + pd.DateOffset(days=7 * weeks),
                          freq="30min", inclusive="left")
    day = (local.tz_localize(None).normalize() - pd.Timestamp("2023-11-01")).days.to_numpy()
    values = 100.0 * day + 10 * (local.hour * 2 + local.minute // 30).to_numpy()
    return pd.DataFrame({"a": values}, index=local.tz_convert("UTC"))


def _pv(years, level):
    out = {}
    for y in years:
        t = pd.date_range(f"{y}-01-01 00:10", f"{y}-12-31 23:10", freq="h", tz="UTC")
        out[y] = pd.Series(float(level(y)), index=t)
    return out


def test_horizon_runs_from_8_on_d_minus_1_to_end_of_d():
    h = horizon(date(2023, 12, 6))
    assert h[0] == pd.Timestamp("2023-12-05 08:00", tz="Europe/Paris")
    assert h[-1] == pd.Timestamp("2023-12-06 23:45", tz="Europe/Paris") and len(h) == 64 + 96


def test_horizon_starts_at_8_local_after_a_25_hour_day():
    h = horizon(date(2024, 10, 28))
    assert h[0] == pd.Timestamp("2024-10-27 08:00", tz="Europe/Paris") and len(h) == 64 + 96


def test_load_is_the_mean_of_the_last_four_same_weekdays_and_pv_skips_the_actual_year():
    curves = _curves(weeks=10)
    members = draw_members(["a"], 1, seed=0)
    pv = _pv(range(2005, 2024), level=lambda y: 1000 * (y == 2023) + 500)  # actual year 2023 is the odd one
    day = date(2023, 12, 27)  # Wednesday; curve days map one to one in this window
    index, load, pv_kw = forecast_inputs(members, curves, pv, day)

    actual_index, actual_load, _ = member_series(members, curves, pv, [day - timedelta(days=k) for k in (7, 14, 21, 28)])
    lag_means = actual_load[:, 0].reshape(4, 96).mean(axis=0)
    np.testing.assert_allclose(load[-96:, 0], lag_means)
    assert lag_means.max() < (100 * (day - timedelta(days=7) - date(2023, 11, 1)).days + 480) / 1000  # nothing newer than D-7
    np.testing.assert_allclose(pv_kw, 0.5 * members[0].pv_kwc)  # 2023 (1.5 kW/kWc) excluded


def test_a_23_hour_target_takes_its_lags_at_the_same_clock_time():
    curves = _curves(weeks=24)
    members = draw_members(["a"], 1, seed=0)
    pv = _pv(range(2005, 2024), level=lambda y: 0)
    day = date(2024, 3, 31)  # spring change: no 02:xx
    index, load, _ = forecast_inputs(members, curves, pv, day)

    target = index[index.date == day]
    assert len(target) == 92
    lag_days = [(day - timedelta(days=k) - date(2023, 11, 1)).days for k in (7, 14, 21, 28)]
    at_3 = np.flatnonzero((target.hour == 3) & (target.minute == 0))[0]
    assert load[len(index) - 92 + at_3, 0] == pytest.approx((100 * np.mean(lag_days) + 60) / 1000)


def test_prices_come_from_the_previous_day():
    starts = pd.date_range("2024-01-01", periods=12, freq="4h", tz="Europe/Paris")
    prices = pd.DataFrame({"start": starts, "price_eur_per_mw": np.arange(12.0)})
    np.testing.assert_array_equal(forecast_block_prices(prices, date(2024, 1, 2)), np.arange(6.0))
    with pytest.raises(ValueError):
        forecast_block_prices(prices, date(2024, 1, 4))


def test_first_weeks_of_the_load_year_are_flagged():
    assert not load_history_is_real(date(2023, 11, 15))
    assert not load_history_is_real(date(2023, 11, 29))  # D-1 = 28 Nov, history from 31 Oct
    assert load_history_is_real(date(2023, 11, 30))
    assert load_history_is_real(date(2019, 6, 12))
    assert not load_history_is_real(date(2019, 11, 6))  # maps onto Nov 2023


def test_decay_fit_recovers_an_ar1_error():
    from fcr_community.forecasts import fit_decay

    rng = np.random.default_rng(0)
    rho, series = np.exp(-1 / 3.0), []  # tau = 3 h
    for _ in range(200):
        e = np.zeros((24, 5))
        for h in range(1, 24):
            e[h] = rho * e[h - 1] + rng.normal(size=5)
        series.append(e)
    a, beta = fit_decay(series)
    assert abs(a - 3.0) < 0.3 and abs(beta - 1.0) < 0.1  # AR(1): plain exponential
