"""Forecasts the 08:00 D-1 planner sees (docs/spec.md decision 14).

* ``forecast_inputs``: 15-min steps from 08:00 D-1 to the end of D, with
  per-member load and PV forecasts in kW.

  - Load: the household's mean over the same weekday 7, 14, 21 and 28 days
    earlier, at the same local clock time (all known by 08:00 D-1).
  - PV: mean of the other PVGIS years (the actual PV's year excluded), same
    instant, over the 15 days centred on the date, times the member's kWc.

* ``forecast_block_prices``: each block of D at the same block's price on
  D-1, the latest auction known at 08:00 D-1.
* ``load_history_is_real``: False for days whose 28-day history falls
  before the start of the load year, where it wraps to the end of that
  year; such days are not used for testing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fcr_community.community import Member, _pv_source_day, _steps, member_series
from fcr_community.download import DEFAULT_START, PVGIS_YEARS, TIMEZONE

ISSUE_HOUR = 8
LOAD_LAGS_DAYS = (7, 14, 21, 28)
PV_WINDOW_DAYS = 7  # +- around the date
BLOCKS = 6


def issue_time(day: date) -> pd.Timestamp:
    """08:00 local clock on ``day`` (midnight plus 8 h is 07:00 or 09:00 on DST days)."""

    return pd.Timestamp(datetime.combine(day, time(ISSUE_HOUR)), tz=TIMEZONE)


def horizon(day: date) -> pd.DatetimeIndex:
    """Steps from 08:00 on ``day - 1`` (issue time) to the end of ``day``."""

    before = _steps(day - timedelta(days=1))
    before = before[before >= issue_time(day - timedelta(days=1))]
    return before.append(_steps(day))


def _clock_minutes(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.hour * 60 + index.minute).to_numpy()


def _load_forecast(members: Sequence[Member], curves: pd.DataFrame, pv: Mapping[int, pd.Series],
                   targets: Sequence[date]) -> list[np.ndarray]:
    lags = sorted({t - timedelta(days=k) for t in targets for k in LOAD_LAGS_DAYS})
    index, load, _ = member_series(members, curves, pv, lags)
    days = index.date
    by_day = {}
    for lag in lags:
        frame = pd.DataFrame(load[days == lag], index=_clock_minutes(index[days == lag]))
        by_day[lag] = frame[~frame.index.duplicated()]  # 25-h day: first 02:xx
    out = []
    for target in targets:
        clock = _clock_minutes(_steps(target))
        stack = [by_day[target - timedelta(days=k)].reindex(clock).to_numpy() for k in LOAD_LAGS_DAYS]
        out.append(np.nanmean(stack, axis=0))  # a 23-h lag day lacks 02:xx
    return out


def _pv_forecast_unit_kw(pv: Mapping[int, pd.Series], target: date) -> np.ndarray:
    """1 kWc forecast for the steps of ``target``."""

    actual_year = _pv_source_day(target).year
    years = [y for y in PVGIS_YEARS if y != actual_year]
    mid = _steps(target).tz_convert("UTC") + pd.Timedelta(minutes=7.5)
    samples = []
    for year in years:
        # each year sampled within itself, so a window across New Year never reaches the actual year
        times, values = pv[year].index.as_unit("ns").asi8, pv[year].to_numpy()
        same_date = target.replace(year=year, day=28) if (target.month, target.day) == (2, 29) else target.replace(year=year)
        for k in range(-PV_WINDOW_DAYS, PV_WINDOW_DAYS + 1):
            t = (mid + pd.Timedelta(days=(same_date - target).days + k)).as_unit("ns").asi8
            inside = (t >= times[0]) & (t <= times[-1])
            samples.append(np.where(inside, np.interp(t, times, values), np.nan))
    return np.nanmean(samples, axis=0) / 1000


def forecast_inputs(members: Sequence[Member], curves: pd.DataFrame, pv: Mapping[int, pd.Series],
                    day: date) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Horizon steps (local) and load and PV forecasts in kW, each (steps, members)."""

    targets = [day - timedelta(days=1), day]
    loads = _load_forecast(members, curves, pv, targets)
    kwc = np.array([m.pv_kwc for m in members])
    pvs = [_pv_forecast_unit_kw(pv, t)[:, None] * kwc[None, :] for t in targets]
    index = horizon(day)
    skip = len(_steps(targets[0])) - (len(index) - len(_steps(day)))  # steps of D-1 before 08:00
    return index, np.vstack(loads)[skip:], np.vstack(pvs)[skip:]


def read_block_prices(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path)
    prices["start"] = pd.to_datetime(prices["start"], utc=True).dt.tz_convert(TIMEZONE)
    return prices.sort_values("start")


def forecast_block_prices(prices: pd.DataFrame, day: date) -> np.ndarray:
    """EUR/MW for the six blocks of ``day``: D-1's clearing prices, block by block."""

    previous = prices[prices["start"].dt.date == day - timedelta(days=1)]
    if len(previous) != BLOCKS:
        raise ValueError(f"{day - timedelta(days=1)}: {len(previous)} block prices, expected {BLOCKS}")
    return previous["price_eur_per_mw"].to_numpy(dtype=float)


def _curve_date(day: date) -> date:
    """Date of the load curve that ``member_series`` maps onto ``day``."""

    week, weekday = day.isocalendar()[1:]
    week = min(week, 52)
    first = date.fromisocalendar(DEFAULT_START.year, week, weekday)
    return first if first >= DEFAULT_START else date.fromisocalendar(DEFAULT_START.year + 1, week, weekday)


def load_history_is_real(day: date) -> bool:
    """True when the load lags of the forecast for ``day`` (targets D-1 and D) lie in the load year."""

    return all(_curve_date(t) - timedelta(days=max(LOAD_LAGS_DAYS)) >= DEFAULT_START
               for t in (day - timedelta(days=1), day))
