# FCR from energy communities

Study of energy communities providing French FCR with MPC and a learned reserve margin. Built on [Open Energy Lab](https://github.com/nicosquare/open-energy-lab) (OEL), pinned as the `oel`
submodule. Reusable models, controllers and metrics belong in OEL; this repo holds the study: configs, runs,
notebooks and figures.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nicosquare/fcr_community.git
cd fcr_community
git submodule update --init oel        # not recursive: OEL's own submodules are not needed
uv sync --all-groups
uv run pytest
```

## Data

Inputs live in `data/` (gitignored, never committed). Rebuild them with:

```bash
uv run fcr-download                    # FCR prices, PVGIS, Enedis; checks frequency
uv run fcr-download --source rte       # needs RTE keys: copy .env.example to .env
```

TransnetBW frequency is copyrighted and has to be downloaded by hand; the
command prints the steps. Sources, licences and periods are in
`docs/spec.md` (decisions 1, 13, 15).

To use a newer OEL, update the submodule (`git -C oel pull origin main`) and commit the new pointer.
