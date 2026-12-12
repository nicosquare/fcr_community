"""Community members and their actual load and PV (docs/spec.md decisions 13 and 16).

* ``split_curves``: the 500 Enedis RES1 curves split by household into
  train / validation / test, 50/25/25, with a fixed seed so every run tests
  on the same households.
* ``draw_members``: per member one curve of the split (without
  replacement), PV 3/6/9 kWc and a battery of 5/10/15 kWh at C/2 capped at
  6 kW, each with equal chance; ``mixed`` gives PV and a battery to 20 % of
  the members only.
* ``member_series``: 15-min load and PV in kW for given local days. Load:
  the curve day with the same ISO week and weekday (weeks 53 use week 52),
  matched on local clock time, each 30-min value held for two steps. PV:
  PVGIS Lyon for 1 kWc, same year when available (else a fixed map onto
  2005-2023), shifted by whole days in UTC (the sun follows solar time) and
  interpolated to the middle of each step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from open_energy_lab.demand.enedis import read_fictitious_curves
from open_energy_lab.simulator.scenario import BatteryComponent
from open_energy_lab.weather.pvgis_series import parse_pvgis_series

from fcr_community.download import MAIN_CURVES, PVGIS_FILE, PVGIS_YEARS, TIMEZONE

SPLIT_SEED = 13  # fixed: changing it changes the test households
PV_KWC = (3.0, 6.0, 9.0)
BATTERY_KWH = (5.0, 10.0, 15.0)
MAX_BATTERY_KW = 6.0
MIXED_EQUIPPED_SHARE = 0.2
# Decision 19 (HTW Berlin Stromspeicher-Inspektion 2025); 0.95 and (0.1, 0.9) are sensitivities.
EFFICIENCY = 0.94
SOC_LIMITS = (0.05, 0.95)


@dataclass(frozen=True, slots=True)
class Member:
    curve_id: str
    pv_kwc: float
    battery: BatteryComponent | None


def split_curves(curve_ids: Sequence[str]) -> dict[str, list[str]]:
    """Train / validation / test households, 50/25/25, independent of the input order."""

    ids = np.random.default_rng(SPLIT_SEED).permutation(sorted(curve_ids)).tolist()
    n_train, n_val = len(ids) // 2, len(ids) // 4
    return {"train": ids[:n_train], "validation": ids[n_train:n_train + n_val],
            "test": ids[n_train + n_val:]}


def make_battery(name: str, capacity_kwh: float, *, power_kw: float | None = None,
                 initial_soc: float | None = None, efficiency: float = EFFICIENCY,
                 soc_limits: tuple[float, float] = SOC_LIMITS) -> BatteryComponent:
    """Home battery: power C/2 capped at 6 kW unless given, SOC mid-window unless given."""

    power = min(capacity_kwh / 2, MAX_BATTERY_KW) if power_kw is None else power_kw
    return BatteryComponent(name=name, capacity_kwh=capacity_kwh, max_charge_kw=power,
                            max_discharge_kw=power, charge_efficiency=efficiency,
                            discharge_efficiency=efficiency,
                            initial_soc=sum(soc_limits) / 2 if initial_soc is None else initial_soc,
                            min_soc=soc_limits[0], max_soc=soc_limits[1])


def draw_members(curve_ids: Sequence[str], n: int, seed: int, *, mixed: bool = False,
                 efficiency: float = EFFICIENCY,
                 soc_limits: tuple[float, float] = SOC_LIMITS) -> list[Member]:
    rng = np.random.default_rng(seed)
    curves = rng.choice(sorted(curve_ids), size=n, replace=False)  # raises if n > len(curve_ids)
    equipped = np.ones(n, dtype=bool)
    if mixed:
        equipped[:] = False
        equipped[rng.choice(n, size=round(MIXED_EQUIPPED_SHARE * n), replace=False)] = True
    kwc, kwh = rng.choice(PV_KWC, size=n), rng.choice(BATTERY_KWH, size=n)
    battery = lambda i, kwh: make_battery(f"member_{i}", kwh, efficiency=efficiency, soc_limits=soc_limits)
    return [Member(str(c), float(p) if e else 0.0, battery(i, float(b)) if e else None)
            for i, (c, p, b, e) in enumerate(zip(curves, kwc, kwh, equipped))]


def load_inputs(data: Path) -> tuple[pd.DataFrame, dict[int, pd.Series]]:
    """Enedis RES1 3-6 kVA curves (W) and PVGIS Lyon 1 kWc series (W) by year."""

    curves = read_fictitious_curves(data / "enedis" / f"{MAIN_CURVES}.zip")
    pv = {y: parse_pvgis_series((data / "pvgis" / PVGIS_FILE.format(year=y)).read_bytes()) for y in PVGIS_YEARS}
    return curves, pv


def _steps(day: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=TIMEZONE)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="15min", inclusive="left")


def _curve_day_by_week(curves: pd.DataFrame) -> dict[tuple[int, int], pd.DataFrame]:
    """Curve values per (ISO week, weekday), indexed by local clock time of day."""

    local = curves.index.tz_convert(TIMEZONE)
    out = {}
    for day, frame in curves.groupby(local.date):
        clock = local[local.date == day]
        clock = pd.to_timedelta(clock.hour * 3600 + clock.minute * 60, unit="s")
        frame = frame.set_axis(clock)
        frame = frame[~frame.index.duplicated()]  # 25-h day: keep the first 02:xx
        grid = pd.timedelta_range("0h", "23h30min", freq="30min")
        week, weekday = day.isocalendar()[1:]
        out[(week, weekday)] = frame.reindex(grid).ffill().bfill()  # 23-h day: no 02:xx
    return out


def _pv_source_day(day: date) -> date:
    year = day.year if day.year in PVGIS_YEARS else PVGIS_YEARS[0] + (day.year - PVGIS_YEARS[0]) % len(PVGIS_YEARS)
    return day.replace(year=year, day=28) if (day.month, day.day) == (2, 29) and year % 4 else day.replace(year=year)


def member_series(members: Sequence[Member], curves: pd.DataFrame, pv: Mapping[int, pd.Series],
                  days: Sequence[date]) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Step starts (local) and load and PV in kW, each (steps, members)."""

    by_week = _curve_day_by_week(curves[sorted({m.curve_id for m in members})])
    ids = [m.curve_id for m in members]
    kwc = np.array([m.pv_kwc for m in members])
    index, loads, pvs = [], [], []
    for day in days:
        steps = _steps(day)
        week, weekday = day.isocalendar()[1:]
        source = by_week[(min(week, 52), weekday)]
        clock = pd.to_timedelta(steps.hour * 3600 + (steps.minute // 30) * 1800, unit="s")
        loads.append(source.loc[clock, ids].to_numpy() / 1000)
        src_day = _pv_source_day(day)
        shift = pd.Timedelta(days=(src_day - day).days)
        series = pv[src_day.year]
        mid = (steps.tz_convert("UTC") + pd.Timedelta(minutes=7.5) + shift).as_unit("ns").asi8
        unit_kw = np.interp(mid, series.index.as_unit("ns").asi8, series.to_numpy()) / 1000
        pvs.append(unit_kw[:, None] * kwc[None, :])
        index.append(steps)
    return index[0].append(index[1:]), np.vstack(loads), np.vstack(pvs)
