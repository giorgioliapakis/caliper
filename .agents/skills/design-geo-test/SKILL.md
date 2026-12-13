---
name: design-geo-test
description: Design a geo test (a holdout or a scale test) on the loaded data, read its power and revenue at risk, and propose its launch for a person to approve. Use when someone asks to test a channel, or after `caliper recommend-test` suggests a test.
---

# Design a geo test

A **geo test** changes one channel's advertising in some regions and compares them with similar regions where nothing changed. In a **holdout** the channel is switched off in the test regions; a **scale test** cuts or raises its spend there. Caliper designs it, guards it and reads it out. It never changes an ad account: the design's output is a **change list** (which regions, channel, dates and treatment) that you apply in each platform once a person approves the launch.

1. Pick the channel and dates. If a fit exists, `caliper recommend-test <fit_run_id> --json` ranks tests by the model's estimate of their worth. That ranking is advice, not a proven pick: on simulated brands it has not chosen a better channel to test than chance (D642, D643; warning `W_VOI_ADVICE_ONLY`). Tell the person so, and let what they need to know decide: the channel whose return matters most to an upcoming budget call, or whose estimate is least certain, is a fine choice. Any clean test sharpens the tested channel's estimate (D639). A test needs at least 7 days and at least 3 times its length of daily history before it; leave room for a post-period (14 days by default) after it.

2. Look at it without recording anything:
   ```bash
   uv run caliper design -w <workspace> --channel meta --start 2026-11-02 --end 2026-11-29 --dry-run --json
   ```
   Options: `--treatment geo_holdout|geo_scale_down|geo_scale_up`, `--scale 0.5` (scale tests), `--max-share 0.3` (most of the KPI the test regions may hold), `--exclude-geos`, `--control-geos`, `--post-days`. The MCP tool `design_test` returns the same, read-only.

3. Read the answer (`data`):
   - `treatment_geos` / `control_geos`: where the change happens, and the regions it is compared with.
   - `mde_pct`: the smallest change in the test regions' KPI it would detect. `power`: the chance of detecting the effect the latest fit expects. `underpowered` means the test would probably come back inconclusive: make it longer, use more regions, or test a bigger channel.
   - `revenue_at_risk_pct`: revenue the test may cost, as a share of all revenue over its length, at the fit's upper ROI bound (`risk.roi_source`). Without a fit it assumes 3.0 (`risk_assumed`). The workspace's holdout cap reads this number from the design run; `over_cap` means a launch would be refused.
   - `change_list`: what will be applied. Every change with `campaigns: null` applies to every campaign on the channel, including automated types (Advantage+, Performance Max, Smart+) and campaigns created during the test.

4. Record it (a design run, replayable with `caliper replay <run_id>`), without `--dry-run`. `data.launch_proposal` is the `LaunchTest` proposal for exactly this design.

5. Audit the setup before proposing the launch (the `launch-test` skill): `caliper guard audit <experiment_id> --json`. A failed audit blocks the launch.

6. Propose the launch and stop. A person approves it on the Approvals page:
   ```bash
   uv run caliper proposals create launch.json -w <workspace> --token <agent token> --json
   ```
   Applying it (`caliper proposals apply <id>`, by a person) marks the test launched and returns the change list for you to apply in each platform.

Never present a design without its MDE, power and revenue at risk, and say when power is unknown.
