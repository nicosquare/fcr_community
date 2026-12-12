"""Screened frequency days under ``data/frequency/days`` (``uv run fcr-frequency-days``).

Decision 18 of docs/spec.md: full Paris days of TransnetBW frequency, gaps of
at most 5 min filled linearly, days with a longer gap or a 1 s step above
0.1 Hz dropped. Each kept day is saved as ``<YYYY-MM-DD>.npy`` (float32 Hz,
1 s, starting at local midnight; 23 or 25 h on DST days) so runs load single
days instead of parsing a year (about a minute and 4.5 GB). Each year gets a
``<year>.json`` with the rule and the kept days; a year with that file and the
same rule is skipped. Copyright TransnetBW: kept local, never committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from open_energy_lab.market.grid_frequency import read_transnetbw_frequency, screen_frequency_days

from fcr_community.download import TIMEZONE

RULE = {"max_gap_s": 300, "max_step_hz": 0.1, "timezone": TIMEZONE}


def build_frequency_days(source: Path, target: Path, *, force: bool = False) -> int:
    """Screen every ``<year>_cleansed.zip`` in ``source``; return the number of kept days."""

    target.mkdir(parents=True, exist_ok=True)
    total = 0
    for path in sorted(source.glob("*_cleansed.zip")):
        year = path.name.split("_")[0]
        summary = target / f"{year}.json"
        if not force and summary.exists() and json.loads(summary.read_text())["rule"] == RULE:
            total += len(json.loads(summary.read_text())["days"])
            continue
        kept = screen_frequency_days(read_transnetbw_frequency(path), **RULE)
        for day, series in kept.items():
            np.save(target / f"{day}.npy", series.to_numpy(dtype=np.float32))
        days = [str(d) for d in kept]
        summary.write_text(json.dumps({"source": path.name, "rule": RULE, "days": days}, indent=1))
        print(f"frequency days: {year} kept {len(days)}", flush=True)
        total += len(days)
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="rebuild years already done")
    args = parser.parse_args(argv)
    total = build_frequency_days(args.data / "frequency", args.data / "frequency" / "days", force=args.force)
    print(f"frequency days: {total} kept")


if __name__ == "__main__":
    main()
