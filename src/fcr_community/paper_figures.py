"""pgfplots figures for the working document (paper/figures), from synthetic scenarios.

Usage: ``uv run python -m fcr_community.paper_figures [paper/figures]``.
The scenario matches the OEL walkthrough examples/fcr_frequency_response.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from open_energy_lab.simulator.fcr_frequency import delivery_metrics, fcr_activation, replay_fcr
from open_energy_lab.simulator.scenario import BatteryComponent

R_KW = 1000.0
PRODUCT_STEPS = 4 * 3600
DOWNSAMPLE_S = 60  # pgfplots handles ~1e3 points per series comfortably
LABELS = [f"{4 * k:02d}--{4 * k + 4:02d}h" for k in range(6)]


def synthetic_day() -> tuple[np.ndarray, BatteryComponent, object, dict[str, np.ndarray]]:
    """Seeded day of the walkthrough: OU noise plus a -180 mHz, 40-min event at 09:00."""

    rng = np.random.default_rng(7)
    n = 6 * PRODUCT_STEPS
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = noise[i - 1] * (1 - 1 / 300) + rng.normal(0, 0.0016)
    frequency = 50.0 + noise
    frequency[9 * 3600 : 9 * 3600 + 40 * 60] -= 0.18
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
    lo = battery.min_soc + R_KW * 0.25 / battery.discharge_efficiency / battery.capacity_kwh
    hi = battery.max_soc - R_KW * 0.25 * battery.charge_efficiency / battery.capacity_kwh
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


def write_all(out: Path) -> list[Path]:
    frequency, battery, replay, metrics = synthetic_day()
    (out / "data").mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "data/fcr_day.dat", day_data(frequency, replay), fmt="%.5f",
               header="hour f req del soc", comments="")
    files = {
        "fcr_response_curve.tex": response_curve(),
        "fcr_day.tex": day_figure(battery, metrics, "figures/data/fcr_day.dat"),
        "fcr_readiness.tex": readiness_figure(metrics),
        "fcr_metrics_table.tex": metrics_table(metrics),
    }
    header = "% Generated by src/fcr_community/paper_figures.py (fcr_community repo); do not edit.\n"
    for name, text in files.items():
        (out / name).write_text(header + text)
    return [out / "data/fcr_day.dat", *(out / name for name in files)]


if __name__ == "__main__":
    for path in write_all(Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")):
        print(path)
