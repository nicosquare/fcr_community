"""pgfplots figures for the working document (paper/figures), from synthetic scenarios.

Usage: ``uv run python -m fcr_community.paper_figures [paper/figures]``.
The scenarios match the OEL walkthroughs examples/fcr_frequency_response,
examples/fcr_community and examples/fcr_product_rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from open_energy_lab.simulator.community import (
    MIN_OFFER_KW, aggregate, capability_summary, offer_kw, replay_community,
)
from open_energy_lab.simulator.fcr_frequency import delivery_metrics, fcr_activation, replay_fcr
from open_energy_lab.simulator.fcr_performance import (
    F2_WINDOW_S, FILTER_TIME_CONSTANT_S, PerformanceEvent, performance_events,
)
from open_energy_lab.simulator.scenario import BatteryComponent

R_KW = 1000.0
PRODUCT_STEPS = 4 * 3600
DOWNSAMPLE_S = 60  # pgfplots handles ~1e3 points per series comfortably
LABELS = [f"{4 * k:02d}--{4 * k + 4:02d}h" for k in range(6)]


def synthetic_frequency() -> np.ndarray:
    """Seeded day of the walkthroughs: OU noise plus a -180 mHz, 40-min event at 09:00."""

    rng = np.random.default_rng(7)
    n = 6 * PRODUCT_STEPS
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = noise[i - 1] * (1 - 1 / 300) + rng.normal(0, 0.0016)
    frequency = 50.0 + noise
    frequency[9 * 3600 : 9 * 3600 + 40 * 60] -= 0.18
    return frequency


def synthetic_day() -> tuple[np.ndarray, BatteryComponent, object, dict[str, np.ndarray]]:
    """One 1 MW / 1 MWh battery on the synthetic day, recharging 12:00-13:30."""

    frequency = synthetic_frequency()
    n = frequency.size
    battery = BatteryComponent(
        name="site", capacity_kwh=1000.0, max_charge_kw=1500.0, max_discharge_kw=1500.0,
        charge_efficiency=0.95, discharge_efficiency=0.95,
        initial_soc=0.5, min_soc=0.1, max_soc=0.9,
    )
    t = np.arange(n)
    baseline_kw = np.where((t >= 12 * 3600) & (t < 13.5 * 3600), 300.0, 0.0)
    replay = replay_fcr(
        fcr_activation(frequency), dt_s=1.0, baseline_kw=baseline_kw,
        capacity_kw=R_KW, battery=battery,
    )
    return frequency, battery, replay, delivery_metrics(replay, product_steps=PRODUCT_STEPS)


def _coords(x: np.ndarray, y: np.ndarray) -> str:
    return " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(x, y))


def response_curve() -> str:
    # g_FCR is piecewise linear, so its breakpoints draw it exactly
    f0 = np.array([49.7, 49.8, 50.2, 50.3])
    f1 = np.array([49.7, 49.8, 49.99, 50.01, 50.2, 50.3])
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=0.75\linewidth, height=5cm, xlabel={{frequency $f$ [Hz]}},
  xtick={{49.7,49.8,...,50.3}}, xticklabel style={{/pgf/number format/.cd, fixed, precision=1}},
  ylabel={{activation $a$ ($+$ = discharge)}}, xmin=49.7, xmax=50.3, ymin=-1.1, ymax=1.1,
  grid=major, legend pos=north east, legend style={{font=\footnotesize}}]
\fill[gray!12] (axis cs:49.8,-1.1) rectangle (axis cs:50.2,1.1);
\addplot[blue, thick] coordinates {{{_coords(f0, fcr_activation(f0))}}};
\addlegendentry{{no deadband (default, RTE)}}
\addplot[orange, thick, dashed] coordinates {{{_coords(f1, fcr_activation(f1, deadband_hz=0.01))}}};
\addlegendentry{{$\pm$10 mHz deadband (sensitivity)}}
\end{{axis}}
\end{{tikzpicture}}
"""


def day_data(frequency: np.ndarray, replay) -> np.ndarray:
    k = DOWNSAMPLE_S
    mean = lambda x: x.reshape(-1, k).mean(axis=1)  # noqa: E731
    hours = np.arange(frequency.size // k) * k / 3600 + k / 7200
    return np.column_stack(
        [hours, mean(frequency), mean(replay.requested_kw), mean(replay.delivered_kw),
         replay.soc[:-1:k]]
    )


def day_figure(battery: BatteryComponent, metrics: dict[str, np.ndarray], data_path: str) -> str:
    # ready: a 15 min full activation falls short by at most 1 % of R (decision 9)
    held = 0.99 * R_KW * 0.25
    lo = battery.min_soc + held / battery.discharge_efficiency / battery.capacity_kwh
    hi = battery.max_soc - held * battery.charge_efficiency / battery.capacity_kwh
    failed = "".join(
        rf"\fill[red!10] (axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymin}}) rectangle "
        rf"(axis cs:{4 * k + 4},\pgfkeysvalueof{{/pgfplots/ymax}});" "\n"
        for k in np.flatnonzero(metrics["non_delivery"])
    )
    boundaries = "".join(
        rf"\draw[gray!40] (axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymin}}) -- "
        rf"(axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymax}});" "\n"
        for k in range(1, 6)
    )
    background = failed + boundaries
    return rf"""\pgfplotstableread{{{data_path}}}\fcrday
\begin{{tikzpicture}}
\begin{{groupplot}}[group style={{group size=1 by 3, vertical sep=6mm, xticklabels at=edge bottom}},
  width=0.9\linewidth, height=4.2cm, xmin=0, xmax=24, xtick={{0,4,...,24}},
  every axis plot/.append style={{line width=0.5pt}}, legend style={{font=\footnotesize}}]
\nextgroupplot[ylabel={{$f$ [Hz]}}, ymin=49.75, ymax=50.08]
{background}\addplot[blue] table[x=hour, y=f] {{\fcrday}};
\nextgroupplot[ylabel={{power [kW]}}, ymin=-1100, ymax=700, legend pos=north east]
{background}\addplot[gray, name path=req] table[x=hour, y=req] {{\fcrday}};
\addlegendentry{{requested}}
\addplot[blue, name path=del] table[x=hour, y=del] {{\fcrday}};
\addlegendentry{{delivered}}
\addplot[red, draw=none] fill between[of=req and del];
\addlegendentry{{shortfall}}
\nextgroupplot[ylabel={{SOC}}, xlabel={{hour of day}}, ymin=0, ymax=1, legend pos=north west]
{background}\fill[green!15] (axis cs:0,{lo:.4f}) rectangle (axis cs:24,{hi:.4f});
\addlegendimage{{area legend, fill=green!15, draw=none}}
\addlegendentry{{ready band (15 min at $R$)}}
\addplot[blue] table[x=hour, y=soc] {{\fcrday}};
\draw[gray, dotted] (axis cs:0,{battery.min_soc}) -- (axis cs:24,{battery.min_soc});
\draw[gray, dotted] (axis cs:0,{battery.max_soc}) -- (axis cs:24,{battery.max_soc});
\end{{groupplot}}
\end{{tikzpicture}}
"""


def readiness_figure(metrics: dict[str, np.ndarray]) -> str:
    def rows(values: np.ndarray) -> str:
        return " ".join(f"({lab},{v:.1f})" for lab, v in zip(LABELS, values))

    recovery = np.nan_to_num(metrics["recovery_s"]) / 60
    common = rf"width=0.75\linewidth, height=5cm, symbolic x coords={{{','.join(LABELS)}}}, xtick=data, enlarge x limits=0.1"
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[{common}, ybar, bar width=9pt, ymin=0, ylabel={{minutes}},
  legend style={{at={{(0.5,-0.22)}}, anchor=north, legend columns=-1, font=\footnotesize}}]
\addplot[fill=gray!50, draw=none] coordinates {{{rows(metrics["not_ready_s"] / 60)}}};
\addlegendentry{{not ready}}
\addplot[fill=red!70, draw=none] coordinates {{{rows(recovery)}}};
\addlegendentry{{recovery after shortfall}}
\addlegendimage{{line legend, black, mark=*}}
\addlegendentry{{next available $R$ [kW]}}
\end{{axis}}
\begin{{axis}}[{common}, axis y line*=right, axis x line=none, ymin=0, ylabel={{next available $R$ [kW]}}]
\addplot[black, mark=*] coordinates {{{rows(metrics["next_available_kw"])}}};
\draw[gray, dotted] (axis cs:{LABELS[0]},{R_KW}) -- (axis cs:{LABELS[-1]},{R_KW});
\end{{axis}}
\end{{tikzpicture}}
"""


def metrics_table(metrics: dict[str, np.ndarray]) -> str:
    def cell(v: float, fmt: str) -> str:
        return "--" if np.isnan(v) else format(v, fmt)

    body = "\n".join(
        f"{lab} & {'yes' if metrics['non_delivery'][k] else 'no'} & "
        f"{metrics['undelivered_kwh'][k]:.0f} & {cell(metrics['e_p_max'][k], '.2f')} & "
        f"{cell(metrics['e_e'][k], '.3f')} & {metrics['not_ready_s'][k] / 60:.0f} & "
        f"{cell(metrics['recovery_s'][k] / 60, '.0f')} & {metrics['next_available_kw'][k]:.0f} \\\\"
        for k, lab in enumerate(LABELS)
    )
    return rf"""\begin{{tabular}}{{lrrrrrrr}}
\toprule
product & failed & undelivered [kWh] & $e^P$ & $e^E$ & not ready [min] & recovery [min] & next $R$ [kW] \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


def make_community(seed: int, n: int = 50) -> list[BatteryComponent]:
    """Home batteries: 5, 10 or 13.5 kWh, 3 or 5 kW, starting SOC 30-70 %."""

    rng = np.random.default_rng(seed)
    batteries = []
    for i in range(n):
        capacity, power = float(rng.choice([5.0, 10.0, 13.5])), float(rng.choice([3.0, 5.0]))
        batteries.append(BatteryComponent(
            name=f"p{i}", capacity_kwh=capacity, max_charge_kw=power, max_discharge_kw=power,
            charge_efficiency=0.95, discharge_efficiency=0.95,
            initial_soc=float(rng.uniform(0.3, 0.7)), min_soc=0.1, max_soc=0.9,
        ))
    return batteries


def _stored(batteries: list[BatteryComponent]) -> np.ndarray:
    return np.array([b.initial_soc * b.capacity_kwh for b in batteries])


def community_day() -> dict[str, object]:
    """Walkthrough community on the synthetic day (zero baselines) vs one virtual battery."""

    community = make_community(seed=1)
    total = aggregate(capability_summary(community, stored_kwh=_stored(community)))
    activation = fcr_activation(synthetic_frequency())
    r_kw = 0.9 * float(total["sustainable_kw"])
    replay = replay_community(
        activation, dt_s=1.0, batteries=community, shares=None,
        capacity_kw=r_kw, product_steps=PRODUCT_STEPS,
    )
    capacity = sum(b.capacity_kwh for b in community)
    virtual = BatteryComponent(
        name="virtual", capacity_kwh=capacity,
        max_charge_kw=sum(b.max_charge_kw for b in community),
        max_discharge_kw=sum(b.max_discharge_kw for b in community),
        charge_efficiency=0.95, discharge_efficiency=0.95,
        initial_soc=_stored(community).sum() / capacity, min_soc=0.1, max_soc=0.9,
    )
    virtual_replay = replay_fcr(activation, dt_s=1.0, baseline_kw=0.0, capacity_kw=r_kw, battery=virtual)
    pooled = np.cumsum([
        float(aggregate(capability_summary(c, stored_kwh=_stored(c)))["sustainable_kw"])
        for c in (make_community(seed=s) for s in range(1, 9))
    ])
    return {
        "community": community, "total": total, "r_kw": r_kw, "pooled": pooled,
        "replay": replay, "virtual_replay": virtual_replay,
        "metrics": delivery_metrics(replay, product_steps=PRODUCT_STEPS),
        "virtual_metrics": delivery_metrics(virtual_replay, product_steps=PRODUCT_STEPS),
    }


def capability_figure(total: dict[str, np.ndarray], pooled: np.ndarray) -> str:
    envelope = {
        r"$P^\uparrow$": total["p_up_kw"], r"$P^\downarrow$": total["p_down_kw"],
        r"$E^\uparrow/T_{\min}$": total["e_up_kwh"] / 0.25,
        r"$E^\downarrow/T_{\min}$": total["e_down_kwh"] / 0.25,
    }
    names = ["Pu", "Pd", "Eu", "Ed"]
    gray = " ".join(f"({k},{float(v):.1f})" for k, v in zip(names, envelope.values()))
    k_needed = int(np.argmax(pooled >= MIN_OFFER_KW)) + 1
    below = " ".join(f"({k},{v:.1f})" for k, v in enumerate(pooled, 1) if v < MIN_OFFER_KW)
    above = " ".join(f"({k},{v:.1f})" for k, v in enumerate(pooled, 1) if v >= MIN_OFFER_KW)
    return rf"""\begin{{tikzpicture}}
\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=18mm}},
  height=5cm, ymin=0, legend style={{font=\footnotesize}}]
\nextgroupplot[width=0.45\linewidth, ylabel={{kW}}, title={{one community (50 members)}},
  symbolic x coords={{{",".join(names)},Sc}}, xtick=data,
  xticklabels={{{",".join("{" + k + "}" for k in envelope)},{{$\sum c_i$}}}},
  xticklabel style={{font=\footnotesize, rotate=30, anchor=east}}, ybar, bar width=9pt, bar shift=0pt]
\addplot[fill=gray!50, draw=none] coordinates {{{gray}}};
\addplot[fill=blue!60, draw=none] coordinates {{(Sc,{float(total["sustainable_kw"]):.1f})}};
\nextgroupplot[width=0.5\linewidth, ylabel={{$\sum c$ [kW]}}, xlabel={{communities pooled $K$}},
  title={{pool qualifies from $K={k_needed}$}}, xtick={{1,...,{pooled.size}}}, ybar, bar width=9pt, bar shift=0pt,
  xmin=0.4, xmax={pooled.size + 0.6}]
\addplot[fill=gray!50, draw=none] coordinates {{{below}}};
\addplot[fill=green!50!black, draw=none] coordinates {{{above}}};
\draw[black, dotted, thick] (axis cs:0.4,{MIN_OFFER_KW}) -- (axis cs:{pooled.size + 0.6},{MIN_OFFER_KW});
\end{{groupplot}}
\end{{tikzpicture}}
"""


def community_day_data(day: dict[str, object]) -> np.ndarray:
    k = DOWNSAMPLE_S
    replay = day["replay"]
    mean = lambda x: x.reshape(-1, k).mean(axis=1)  # noqa: E731
    hours = np.arange(replay.requested_kw.size // k) * k / 3600 + k / 7200
    capacity = np.array([b.capacity_kwh for b in day["community"]])
    soc = replay.stored_energy_kwh[:-1:k] / capacity
    return np.column_stack([
        hours, mean(replay.requested_kw), mean(replay.delivered_kw),
        *np.percentile(soc, [10, 50, 90], axis=1), day["virtual_replay"].soc[:-1:k],
    ])


def community_day_figure(day: dict[str, object], data_path: str) -> str:
    failed = "".join(
        rf"\fill[red!10] (axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymin}}) rectangle "
        rf"(axis cs:{4 * k + 4},\pgfkeysvalueof{{/pgfplots/ymax}});" "\n"
        for k in np.flatnonzero(day["metrics"]["non_delivery"])
    )
    boundaries = "".join(
        rf"\draw[gray!40] (axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymin}}) -- "
        rf"(axis cs:{4 * k},\pgfkeysvalueof{{/pgfplots/ymax}});" "\n"
        for k in range(1, 6)
    )
    background = failed + boundaries
    return rf"""\pgfplotstableread{{{data_path}}}\communityday
\begin{{tikzpicture}}
\begin{{groupplot}}[group style={{group size=1 by 2, vertical sep=6mm, xticklabels at=edge bottom}},
  width=0.9\linewidth, height=4.2cm, xmin=0, xmax=24, xtick={{0,4,...,24}},
  every axis plot/.append style={{line width=0.5pt}}, legend style={{font=\footnotesize}}]
\nextgroupplot[ylabel={{power [kW]}}, ymin=-200, ymax=80,
  legend style={{at={{(0.5,1.03)}}, anchor=south, legend columns=-1}}]
{background}\addplot[gray, name path=req] table[x=hour, y=req] {{\communityday}};
\addlegendentry{{requested}}
\addplot[blue, name path=del] table[x=hour, y=del] {{\communityday}};
\addlegendentry{{delivered (community)}}
\addplot[red, draw=none] fill between[of=req and del];
\addlegendentry{{shortfall}}
\nextgroupplot[ylabel={{SOC}}, xlabel={{hour of day}}, ymin=0, ymax=1, legend pos=north east]
{background}\addplot[draw=none, name path=p10, forget plot] table[x=hour, y=p10] {{\communityday}};
\addplot[draw=none, name path=p90, forget plot] table[x=hour, y=p90] {{\communityday}};
\addplot[blue!20] fill between[of=p10 and p90];
\addlegendentry{{members, 10--90\,\%}}
\addplot[blue] table[x=hour, y=p50] {{\communityday}};
\addlegendentry{{members, median}}
\addplot[black, dashed] table[x=hour, y=virtual] {{\communityday}};
\addlegendentry{{virtual battery}}
\draw[gray, dotted] (axis cs:0,0.1) -- (axis cs:24,0.1);
\draw[gray, dotted] (axis cs:0,0.9) -- (axis cs:24,0.9);
\end{{groupplot}}
\end{{tikzpicture}}
"""


def community_table(day: dict[str, object]) -> str:
    def cols(m: dict[str, np.ndarray], k: int) -> str:
        return (f"{'yes' if m['non_delivery'][k] else 'no'} & {m['undelivered_kwh'][k]:.0f} & "
                f"{m['not_ready_s'][k] / 60:.0f} & {m['next_available_kw'][k]:.0f}")

    body = "\n".join(
        f"{lab} & {cols(day['metrics'], k)} & {cols(day['virtual_metrics'], k)} \\\\"
        for k, lab in enumerate(LABELS)
    )
    head = r"failed & undel. & not ready & next $R$"
    return rf"""\begin{{tabular}}{{lrrrrrrrr}}
\toprule
 & \multicolumn{{4}}{{c}}{{community (fixed shares)}} & \multicolumn{{4}}{{c}}{{virtual battery}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
product & {head} & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


def rules_day(day: dict[str, object]) -> dict[str, object]:
    """Product rules walkthrough: whole-MW offers and RTE's F2/F4 checks on the community day."""

    committable = np.cumsum([
        0.9 * float(aggregate(capability_summary(c, stored_kwh=_stored(c)))["sustainable_kw"])
        for c in (make_community(seed=s) for s in range(1, 13))
    ])
    frequency = synthetic_frequency()
    activation = fcr_activation(frequency)
    r_kw = day["r_kw"]
    responses = {
        "community": r_kw * activation + day["replay"].error_kw,
        "virtual": r_kw * activation + day["virtual_replay"].error_kw,
    }
    held = np.repeat(activation[::10], 10)[: activation.size]  # centralised frequency every 10 s
    held_replay = replay_community(
        held, dt_s=1.0, batteries=day["community"], shares=None,
        capacity_kw=r_kw, product_steps=PRODUCT_STEPS,
    )
    held_response = r_kw * held + held_replay.error_kw
    events = {name: performance_events(frequency, r, r_kw, dt_s=1.0) for name, r in responses.items()}
    events["held"] = performance_events(frequency, held_response, r_kw, dt_s=1.0)
    events["held_q1"] = performance_events(frequency, held_response, r_kw, dt_s=1.0, quantisation_kw=0.01 * r_kw)
    return {
        "committable": committable, "offers": offer_kw(committable), "activation": activation,
        "r_kw": r_kw, "responses": responses, "events": events,
    }


def offer_figure(committable: np.ndarray, offers: np.ndarray) -> str:
    cont = " ".join(f"({k},{v:.1f})" for k, v in enumerate(committable, 1))
    whole = " ".join(f"({k},{v:.1f})" for k, v in enumerate(offers, 1))
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[width=0.75\linewidth, height=4.5cm, ybar, bar width=9pt, bar shift=0pt,
  ymin=0, xmin=0.4, xmax={committable.size + 0.6}, xtick={{1,...,{committable.size}}},
  xlabel={{communities pooled $K$}}, ylabel={{kW}}, legend pos=north west,
  legend style={{font=\footnotesize}}]
\addplot[fill=gray!40, draw=none] coordinates {{{cont}}};
\addlegendentry{{$0.9\sum c$ (continuous)}}
\addplot[fill=green!50!black, draw=none] coordinates {{{whole}}};
\addlegendentry{{offer (whole MW)}}
\end{{axis}}
\end{{tikzpicture}}
"""


def _first_f2_deviation(events: list[PerformanceEvent]) -> PerformanceEvent:
    return next(e for e in events if e.check == "F2" and e.case == 2 and e.deviation)


def envelope_data(rules: dict[str, object]) -> np.ndarray:
    event = _first_f2_deviation(rules["events"]["community"])
    t0, steps = round(event.t0_s), round(F2_WINDOW_S)
    window = slice(t0, t0 + steps + 1)
    a, r_kw = rules["activation"], rules["r_kw"]
    expected = r_kw * (a[window] - a[t0])
    filtered, y = np.empty_like(expected), 0.0
    alpha = 1.0 - np.exp(-1.0 / FILTER_TIME_CONSTANT_S)
    for i, x in enumerate(expected):
        filtered[i] = y = y + alpha * (x - y)
    measured = {k: v[window] - v[t0] for k, v in rules["responses"].items()}
    every = 3  # 301 points per series
    return np.column_stack([
        np.arange(steps + 1), np.minimum(expected, filtered), np.maximum(expected, filtered),
        measured["community"], measured["virtual"],
    ])[::every]


def envelope_figure(data_path: str) -> str:
    return rf"""\pgfplotstableread{{{data_path}}}\ftwoenvelope
\begin{{tikzpicture}}
\begin{{axis}}[width=0.9\linewidth, height=5cm, xmin=0, xmax=900, xlabel={{s after $t_0$}},
  ylabel={{change from $t_0$ [kW]}}, every axis plot/.append style={{line width=0.5pt}},
  legend style={{font=\footnotesize, at={{(0.5,1.03)}}, anchor=south, legend columns=-1}}]
\addplot[draw=none, name path=lo, forget plot] table[x=t, y=lo] {{\ftwoenvelope}};
\addplot[draw=none, name path=hi, forget plot] table[x=t, y=hi] {{\ftwoenvelope}};
\addplot[green!50!black, fill opacity=0.3] fill between[of=lo and hi];
\addlegendentry{{envelope}}
\addplot[black] table[x=t, y=virtual] {{\ftwoenvelope}};
\addlegendentry{{virtual battery}}
\addplot[blue] table[x=t, y=community] {{\ftwoenvelope}};
\addlegendentry{{community}}
\end{{axis}}
\end{{tikzpicture}}
"""


def _clock(seconds: float) -> str:
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}"


def performance_table(rules: dict[str, object]) -> str:
    ev = rules["events"]
    rows = []
    for row in zip(ev["community"], ev["virtual"], ev["held"], ev["held_q1"], strict=True):
        e = row[0]
        cells = " & ".join(
            (r"\textbf{%.0f}" if x.deviation else "%.0f") % (100 * x.outside_share) for x in row
        )
        rows.append(f"{_clock(e.t0_s)} & {e.check} & {e.case} & {'drop' if e.direction > 0 else 'rise'} & {cells} \\\\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lllrrrrr}}
\toprule
 & & & & \multicolumn{{2}}{{c}}{{frequency at 1~s}} & \multicolumn{{2}}{{c}}{{community, held 10~s}} \\
\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
$t_0$ & check & case & $f$ & community & virtual & $q=0$ & $q=1\,\%R$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""


def write_all(out: Path) -> list[Path]:
    frequency, battery, replay, metrics = synthetic_day()
    day = community_day()
    rules = rules_day(day)
    (out / "data").mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "data/fcr_day.dat", day_data(frequency, replay), fmt="%.5f",
               header="hour f req del soc", comments="")
    np.savetxt(out / "data/community_day.dat", community_day_data(day), fmt="%.5f",
               header="hour req del p10 p50 p90 virtual", comments="")
    np.savetxt(out / "data/f2_envelope.dat", envelope_data(rules), fmt="%.3f",
               header="t lo hi community virtual", comments="")
    files = {
        "fcr_response_curve.tex": response_curve(),
        "fcr_day.tex": day_figure(battery, metrics, "figures/data/fcr_day.dat"),
        "fcr_readiness.tex": readiness_figure(metrics),
        "fcr_metrics_table.tex": metrics_table(metrics),
        "community_capability.tex": capability_figure(day["total"], day["pooled"]),
        "community_day.tex": community_day_figure(day, "figures/data/community_day.dat"),
        "community_metrics_table.tex": community_table(day),
        "rules_offers.tex": offer_figure(rules["committable"], rules["offers"]),
        "rules_f2_envelope.tex": envelope_figure("figures/data/f2_envelope.dat"),
        "rules_performance_table.tex": performance_table(rules),
    }
    header = "% Generated by src/fcr_community/paper_figures.py (fcr_community repo); do not edit.\n"
    for name, text in files.items():
        (out / name).write_text(header + text)
    data = ["fcr_day.dat", "community_day.dat", "f2_envelope.dat"]
    return [*(out / "data" / name for name in data), *(out / name for name in files)]


if __name__ == "__main__":
    for path in write_all(Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")):
        print(path)
