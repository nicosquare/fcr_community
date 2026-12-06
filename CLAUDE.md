# EPITA FCR community study

Read `docs/spec.md` first: question, plant/community model, controllers,
scenarios, metrics, milestones and the decisions with their sources.

- Lower intensity than BS2027 until 15 January 2027; venue to be decided
  with the EPITA host.
- TransnetBW frequency data is copyrighted: keep it under `data/`
  (gitignored), never commit or redistribute it.

## OEL is a submodule (`oel/`)

Reusable, tested code goes into Open Energy Lab; study code stays here.

1. Branch inside `oel/` (`git -C oel switch -c feature/<name>`).
2. Write the library code and its tests there; this repo uses it at once
   (editable install).
3. Push the branch and open an OEL PR; wait for the user to merge it.
4. Point `oel/` at the merged commit on OEL `main` and commit the pointer here.

Never pin `oel/` to an unmerged commit in a pushed commit of this repo.
Nothing study-specific (configs, runs, figures) goes into `oel/`.
Inside `oel/`, follow its `AGENTS.md` and run its tests before committing.

## Working rules

- Explain the plan before acting; decisions one at a time, with a
  recommendation. Be concise.
- Ask before every push. Small docs-only changes go straight to `main`;
  code, config and behaviour changes go through a branch and PR.
- Delete a branch only after `gh pr view N --json state,mergedAt` shows MERGED.
- Shared server: at most 10 threads per optimizer run and at most 4
  optimizer runs in parallel overall (other projects also solve here).
  Long jobs run detached.
- This repo is public: no restricted or private data, credentials or
  personal details. `data/`, `results/` and `paper/` stay untracked.
- Cite a source (link) for every physical or market number in the spec.

## Checks

```bash
uv sync
uv run pytest
```
