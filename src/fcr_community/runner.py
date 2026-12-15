"""Rolling runner: forecast, plan, 1 s replay, day after day (docs/spec.md decisions 14, 20, 21).

At 08:00 on day d the planner (OEL ``solve_community_mpc``) gets the forecasts
from 08:00 d to the end of d+1, the actual stored energy, d's remaining offers
fixed, and sets d+1's six offers. The plan is then replayed at 1 s from 08:00 d
to 08:00 d+1 on the paired measured frequency (decision 21). Each battery
follows its planned baseline plus its own forecast error (actual minus
forecast net load), clipped to the power its reserve leaves (decision 20);
SOC limits clamp it in the replay and the rest goes to the grid.

FCR delivery is measured against the baseline the battery could follow at
that moment, so a battery held at a SOC limit by its own load counts as an
FCR shortfall only in the direction FCR asks for.

The run starts at 08:00 the day before ``start`` at mid SOC with no reserve
(warm-up); blocks and flows are recorded from 00:00 ``start`` to the end of
``end``.

    uv run fcr-run configs/base.toml --out results/runs/<name> [--set period.end=2023-11-30 ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from open_energy_lab.control.community_mpc import CommunityMPCProblem, solve_community_mpc
from open_energy_lab.simulator.community import replay_community
from open_energy_lab.simulator.fcr_frequency import delivery_metrics, fcr_activation
from open_energy_lab.simulator.fcr_performance import performance_events

from fcr_community.community import Member, draw_members, load_inputs, member_series, split_curves
from fcr_community.download import TIMEZONE
from fcr_community.forecasts import (
    forecast_block_prices, forecast_inputs, issue_time, load_history_is_real, read_block_prices,
)

# Decision 21: frequency days by set; a simulated date takes the same calendar date in the window.
FREQUENCY_SETS = {"train": (date(2012, 1, 1), date(2018, 12, 31)),
                  "validation": (date(2019, 1, 1), date(2019, 12, 31)),
                  "test": (date(2020, 4, 1), date(2021, 3, 31))}
BLOCK_HOURS = 4
STEP_S = 900
DAY_S = 86400
# interior point: 15 s against 87 s for primal simplex on a plan with unheld offers (cn-06, 2026-12-14)
SOLVER = {"solver": "ipm", "run_crossover": "on"}


def pair_frequency_day(day: date, kept: Sequence[date], window: tuple[date, date]) -> date:
    """Same calendar date inside ``window`` (29 Feb -> 28 Feb), or the nearest kept day there."""

    first, last = window
    if (last - first).days > 366:
        raise ValueError("pairing needs a window of at most one year")
    for year in (first.year, first.year + 1):
        target = date(year, 2, 28) if (day.month, day.day) == (2, 29) and year % 4 else day.replace(year=year)
        if first <= target <= last:
            break
    inside = [k for k in kept if first <= k <= last]
    return min(inside, key=lambda k: (abs((k - target).days), k))


def _clock_seconds(day: date) -> np.ndarray:
    start = pd.Timestamp(day, tz=TIMEZONE)
    seconds = pd.date_range(start, start + pd.DateOffset(days=1), freq="s", inclusive="left")
    return (seconds.hour * 3600 + seconds.minute * 60 + seconds.second).to_numpy()


def clock_frequency(day: date, values: np.ndarray, source_day: date) -> np.ndarray:
    """1 s Hz for local ``day`` from the frequency of local ``source_day``, matched on clock time.

    A 23-h day skips 02:xx and a 25-h day repeats it; a 23-h source day lends its
    01:xx hour to the missing 02:xx, a 25-h source keeps its first 02:xx.
    """

    clock = _clock_seconds(source_day)
    if values.shape != clock.shape:
        raise ValueError(f"{source_day}: {values.size} values for a {clock.size} s day")
    by_clock = np.full(DAY_S, np.nan)
    by_clock[clock[::-1]] = values[::-1]  # repeated clock seconds keep the first
    missing = np.flatnonzero(np.isnan(by_clock))
    by_clock[missing] = by_clock[missing - 3600]
    return by_clock[_clock_seconds(day)]


def corrected_baseline(planned: np.ndarray, forecast_error: np.ndarray, reserve: np.ndarray,
                       max_charge: np.ndarray, max_discharge: np.ndarray) -> np.ndarray:
    """Decisions 20 and 22, charge-positive kW: the plan minus the net-load forecast error,
    within P minus the held reserve."""

    return np.clip(planned - forecast_error, -(max_discharge - reserve), max_charge - reserve)


def _block(t: pd.Timestamp) -> tuple[date, int]:
    return t.date(), t.hour // BLOCK_HOURS


def simulate(members: Sequence[Member], curves: pd.DataFrame, pv: Mapping[int, pd.Series],
             block_prices: pd.DataFrame, frequency: Callable[[date], np.ndarray], start: date, end: date,
             *, retail: Mapping[str, float], gamma_hours: float = 0.0,
             margin: float = 0.0, threads: int = 1) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-block results and 15-min flows (net grid kW and stored kWh per member)."""

    batteries = [m.battery for m in members]
    if any(b is None for b in batteries):
        # shortcut: members without a battery are not in the planner yet; add them for the mixed case
        raise NotImplementedError("every member needs a battery")
    p = {k: np.array([getattr(b, k) for b in batteries]) for k in (
        "capacity_kwh", "max_charge_kw", "max_discharge_kw", "charge_efficiency",
        "discharge_efficiency", "min_soc", "max_soc")}
    e_min, e_max = p["min_soc"] * p["capacity_kwh"], p["max_soc"] * p["capacity_kwh"]
    actual_price = {_block(s): v for s, v in zip(block_prices["start"], block_prices["price_eur_per_mw"])}
    stored = np.array([b.initial_soc for b in batteries]) * p["capacity_kwh"]
    reserve, committed, unheld, offered_at = {}, {}, {}, {}
    rows, times, net, energy = [], [], [], []

    day = start - timedelta(days=1)  # warm-up: no reserve before ``start``
    while day <= end:
        target = day + timedelta(days=1)
        index, load_f, pv_f = forecast_inputs(members, curves, pv, target)
        steps_block = [_block(t) for t in index]
        keys = list(dict.fromkeys(steps_block))
        fixed = np.array([committed.get(k, 0.0) if k[0] == day else np.nan for k in keys])
        price = np.zeros(len(keys))
        price[[i for i, k in enumerate(keys) if k[0] == target]] = forecast_block_prices(block_prices, target)
        n = len(index)
        plan = solve_community_mpc(CommunityMPCProblem(
            batteries=batteries, initial_kwh=stored, load_kw=load_f, pv_kw=pv_f,
            import_price_eur_per_kwh=np.full(n, retail["import"]),
            export_price_eur_per_kwh=np.full(n, retail["export"]),
            shared_price_eur_per_kwh=np.full(n, retail["shared"]),
            block_of_step=np.array([keys.index(k) for k in steps_block]),
            capacity_price_eur_per_mw=price, fixed_reserve_kw=fixed, gamma_hours=gamma_hours,
            reserve_margin=np.full(len(keys), margin),  # FIX: one delta, so sold blocks keep theirs
        ), threads=threads, highs_options=SOLVER)
        for i, k in enumerate(keys):
            reserve[k] = plan.member_reserve_kw[i]  # shares may be re-split before a block starts (decision 8)
            unheld[k] = plan.unheld_kw[i]
            if k[0] == target:
                committed[k], offered_at[k] = plan.reserve_kw[i], price[i]

        window = index < issue_time(target)
        idx = index[window]
        actual_index, load_a, pv_a = member_series(members, curves, pv, [day, target])
        sel = actual_index.get_indexer(idx)
        load_a, pv_a = load_a[sel], pv_a[sel]
        r = np.array([reserve[k] for k, w in zip(steps_block, window) if w])
        baseline = corrected_baseline(plan.charge_kw[window] - plan.discharge_kw[window],
                                      (load_a - pv_a) - (load_f[window] - pv_f[window]),
                                      r / (1 - margin),  # held capacity: the margin is kept for FCR
                                      p["max_charge_kw"], p["max_discharge_kw"])
        offset = int((idx[0] - pd.Timestamp(day, tz=TIMEZONE)).total_seconds())
        f = np.concatenate([frequency(day), frequency(target)])[offset:offset + len(idx) * STEP_S]
        activation = fcr_activation(f)

        pos = 0
        for k in dict.fromkeys(b for b, w in zip(steps_block, window) if w):
            k_steps = sum(1 for b, w in zip(steps_block, window) if w and b == k)
            s15, s1 = slice(pos, pos + k_steps), slice(pos * STEP_S, (pos + k_steps) * STEP_S)
            total, held = committed.get(k, 0.0), reserve[k].sum()
            # the committed R stands; members split it as planned even when the plan could not hold it all
            shares = (reserve[k] / held if held > 0 else np.zeros_like(reserve[k]))[None, :]
            base_1s = np.repeat(baseline[s15], STEP_S, axis=0)
            rep = replay_community(activation[s1], dt_s=1.0, batteries=batteries, shares=shares,
                                   capacity_kw=total, baseline_kw=base_1s,
                                   product_steps=k_steps * STEP_S, stored_kwh=stored)
            before = rep.stored_energy_kwh[:-1]
            hi = np.minimum(p["max_charge_kw"], (e_max - before) / p["charge_efficiency"] * 3600)
            lo = -np.minimum(p["max_discharge_kw"], (before - e_min) * p["discharge_efficiency"] * 3600)
            requested = total * activation[s1]  # upward positive
            delivered = -(rep.participant_delivered_kw - np.clip(base_1s, lo, hi)).sum(axis=1)
            view = SimpleNamespace(dt_s=1.0, capacity_kw=rep.capacity_kw, requested_kw=requested,
                                   delivered_kw=delivered, error_kw=requested - delivered,
                                   readiness_shortfall_kw=rep.readiness_shortfall_kw,
                                   available_kw=rep.available_kw)
            stored = rep.stored_energy_kwh[-1]
            if start <= k[0] <= end:
                metrics = {m: v[0] for m, v in delivery_metrics(view, product_steps=k_steps * STEP_S).items()}
                # shortcut: events whose window crosses 08:00 are skipped; check across windows if F2/F4 matter
                events = performance_events(f[s1], delivered, total, dt_s=1.0) if total > 0 else []
                rows.append({
                    "start": idx[pos], "hours": k_steps / 4, "reserve_kw": total, "unheld_kw": unheld[k],
                    "price_forecast_eur_per_mw": offered_at.get(k, 0.0),
                    "price_eur_per_mw": actual_price.get(k, np.nan),
                    "revenue_eur": total / 1000 * actual_price.get(k, np.nan),
                    **metrics,
                    **{f"{c}_{kind}": sum(e.check == c and (kind == "events" or e.deviation) for e in events)
                       for c in ("F2", "F4") for kind in ("events", "deviations")},
                    "load_history_is_real": load_history_is_real(k[0]),
                })
                battery_15 = rep.participant_delivered_kw.reshape(k_steps, STEP_S, -1).mean(axis=1)
                times.append(idx[s15])
                net.append(load_a[s15] - pv_a[s15] + battery_15)
                energy.append(rep.stored_energy_kwh[:-1:STEP_S])
            pos += k_steps
        day = target

    flows = {"time": np.concatenate([t.tz_convert("UTC").as_unit("s").asi8 for t in times]),
             "net_kw": np.vstack(net), "stored_kwh": np.vstack(energy)}
    return pd.DataFrame(rows), flows


def apply_overrides(config: dict, overrides: Sequence[str]) -> dict:
    """``section.key=value`` with ``value`` read as TOML (numbers, dates, booleans, lists), else text."""

    for item in overrides:
        path, _, raw = item.partition("=")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        *parents, leaf = path.split(".")
        node = config
        for name in parents:
            node = node[name]  # KeyError on a typo instead of a silent new section
        if leaf not in node:
            raise KeyError(f"unknown setting {path}")
        node[leaf] = value
    return config


def _commit(path: Path) -> str:
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def run(config: dict, out: Path, data: Path = Path("data"), threads: int = 1) -> pd.DataFrame:
    c = config
    name = c["controller"]["name"]
    if name not in ("NOM", "FIX"):
        raise NotImplementedError(f"controller {name}: the runner has NOM and FIX (decision 22)")
    curves, pv = load_inputs(data)
    members = draw_members(split_curves(curves.columns)[c["community"]["households"]], c["community"]["size"],
                           c["community"]["seed"], mixed=c["community"]["mixed"],
                           efficiency=c["battery"]["efficiency"], soc_limits=tuple(c["battery"]["soc_limits"]))
    days_dir = data / "frequency" / "days"
    kept = sorted(date.fromisoformat(p.stem) for p in days_dir.glob("*.npy"))
    window = FREQUENCY_SETS[c["frequency"]["set"]]
    start, end = c["period"]["start"], c["period"]["end"]
    pairing = {}

    def frequency(day: date) -> np.ndarray:
        pairing[day] = pair_frequency_day(day, kept, window)
        return clock_frequency(day, np.load(days_dir / f"{pairing[day]}.npy").astype(float), pairing[day])

    blocks, flows = simulate(members, curves, pv, read_block_prices(data / "fcr_prices" / "fr_block_prices.csv"),
                             frequency, start, end, retail=c["prices"],
                             gamma_hours=c["controller"]["gamma_hours"],
                             margin=c["controller"]["margin"] if name == "FIX" else 0.0, threads=threads)
    out.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(out / "blocks.csv", index=False)
    np.savez_compressed(out / "flows.npz", **flows)
    root = Path(__file__).resolve().parents[2]
    (out / "meta.json").write_text(json.dumps({
        "config": config, "commit": _commit(root), "oel_commit": _commit(root / "oel"),
        "members": [{"curve": m.curve_id, "pv_kwc": m.pv_kwc, "battery_kwh": m.battery.capacity_kwh} for m in members],
        "frequency_days": {str(k): str(v) for k, v in sorted(pairing.items())},
    }, indent=1, default=str))
    return blocks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    config = apply_overrides(tomllib.loads(args.config.read_text()), args.set)
    blocks = run(config, args.out, args.data, args.threads)
    print(f"{len(blocks)} blocks, non-delivery {int(blocks['non_delivery'].sum())}, "
          f"revenue {blocks['revenue_eur'].sum():.2f} EUR -> {args.out}")


if __name__ == "__main__":
    main()
