---
name: first-load
description: Load a validated dataset into Caliper as a snapshot, then run readiness and the measurement plan on it. Use after prepare-data and validate-data, and on every data refresh.
---

# First load

1. Prepare the tables (`prepare-data`) with as much history as exists: two
   years or more if the platforms and the KPI source have it.
2. Validate until there are no errors (`validate-data`):
   ```bash
   uv run caliper data validate data/brand --json
   ```
3. Load. This validates again, freezes the data into an immutable,
   content-addressed snapshot and records the load as a run:
   ```bash
   uv run caliper data load data/brand -w <workspace-id> --json
   ```
   Note `data.snapshot_id` and `data.run_id`. The summary shows the days,
   geos, each channel's spend and geo coverage, and the KPI's observed share.
   The workspace is required (`-w` or `CALIPER_WORKSPACE`), and only it sees the
   data: other workspaces' readiness, plans and data health never read it.
4. Readiness on that snapshot (the newest load is the default):
   ```bash
   uv run caliper readiness -w <workspace-id> --snapshot <snapshot_id> --json
   ```
   Walk the person through anything amber or red, with its fix. History
   counts from a channel's first spend to the end of the data; a year (52
   full weeks, 364 days) is green. A channel that launched during the data
   is told its history will build up, not to backfill. `recent_spend` is
   amber when a channel stopped before the end (the same rule as
   `W_DATA_CHANNEL_ENDS_EARLY` and `W_DATA_CHANNEL_WENT_DARK`): ask whether it
   was paused, or whether its newest data is missing.
5. The measurement plan:
   ```bash
   uv run caliper plan -w <workspace-id> --intake context/intake.yaml --snapshot <snapshot_id> --write --json
   ```
6. `uv run caliper doctor -w <workspace-id> --json` reports each channel's geo
   coverage from the workspace's newest load, and the app's Data health page shows
   the load's range, KPI coverage and warnings. Every readiness and plan run can be checked with
   `uv run caliper replay <run_id>`.

On a refresh, re-export the restatement windows (`prepare-data` section 4),
move `complete.end` forward, validate, and load again: each load is a new
snapshot, and older runs keep pointing at the data they saw.

To try the whole flow without a brand:
```bash
uv run caliper-sim export --world us_dtc --out data/demo/us_dtc --end yesterday
uv run caliper data validate data/demo/us_dtc --json
uv run caliper workspace create try --admin you@example.com
uv run caliper data load data/demo/us_dtc -w try --json
```
