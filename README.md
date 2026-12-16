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
uv run fcr-download                    # FCR prices, PVGIS, Enedis, frequency
uv run fcr-download --source rte       # needs RTE keys: copy .env.example to .env
uv run fcr-frequency-days              # screened frequency days (decision 18), ~20 min
uv run fcr-run configs/base.toml --out results/runs/<name>   # rolling runner (decisions 20, 21), ~36 s per day
rsync -a ciai-cpu-2:/nfs-stor/$USER/dev/fcr_community/results/ results/   # cluster runs, cluster to here only
```

TransnetBW frequency (Zenodo, about 2.8 GB) is copyrighted: never commit or
share it. Zenodo refuses some hosts (403); then save the
`<year>_cleansed.zip` files from https://zenodo.org/records/5105820 in a
browser into `data/frequency/` and rerun the command to check their md5. Sources, licences and periods are in
`docs/spec.md` (decisions 1, 13, 15).

To use a newer OEL, update the submodule (`git -C oel pull origin main`) and commit the new pointer.
