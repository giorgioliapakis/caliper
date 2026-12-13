---
name: first-fit
description: Fit the first marketing mix model for a brand and explain the results with their uncertainty. Use after validate-data and first-load, once readiness allows.
---

# First fit

This follows `validate-data` and `first-load`. A fit reads one **snapshot** (`snap_...`): the frozen, content-addressed copy of the data that `caliper data load -w <workspace-id> <dir>` recorded in this workspace. It reads nothing else, so it can be replayed exactly later. With no `--snapshot`, `caliper fit` uses the workspace's newest load, as `caliper readiness` does.

The default engine is **`caliper`**: Google Meridian 2.1's geo model, ported to Rust. It runs on this machine (about 25 seconds for the demo, a year of weekly data in 51 regions, at the sampler settings below), costs nothing and needs no Modal. Days where the KPI wasn't observed are left out of the model, never treated as zero, so data that `caliper data validate` and `caliper readiness` accept can be fitted as loaded. Meridian itself (`--engine meridian`) is an optional reference fit on paid compute (step 7).

No brand yet? Load the demo world into your workspace first. It has a deliberate 7-day KPI tracking gap in one region, which the fit leaves out:
```bash
uv run caliper-sim export --world us_dtc --out data/demo/us_dtc --end yesterday
uv run caliper data validate data/demo/us_dtc --json
uv run caliper data load data/demo/us_dtc -w <workspace-id> --json
```

1. Set who you are and which workspace you're in. People need the analyst, approver or admin role; agent tokens may fit too. `caliper fit` needs the token; local reads (`readiness`, `runs show`, `replay`, `jobs status`) read the database directly and need none, since whoever can reach it is the operator (D171).
   ```bash
   export CALIPER_TOKEN=<token>
   export CALIPER_WORKSPACE=<workspace-id>
   ```

2. Write `spec.json`, a `ModelSpec` ([JSON Schema](../../../contracts/schemas/model_spec.schema.json), source `caliper.contracts.ModelSpec`), from the intake and the load summary:
   - `kpi`: the KPI name in `dataset.yaml` (e.g. `revenue`); `kpi_is_revenue: false` for orders or signups, which needs a value per unit in the data.
   - `time_grain`: `week`. The loaded data is daily; it's summed into complete weeks before fitting (controls are averaged), and the run records how under `params.aggregation`.
   - `channels`: one per paid channel; `name` and `spend_column` are the `channel_id` from `channels`. Every channel uses geometric adstock with one shared `max_lag` and Hill saturation. `exposure_column` makes the engine model impressions (spend is still used for ROI); PyMC-Marketing refuses it.
   - `roi_prior` (LogNormal `mu`, `sigma` on log ROI) only where a past experiment supports it, and say so.
   - `seasonality`: `knots`. The baseline gets one knot per week unless you set `knots`. If any control or channel is **the same in every region** (a national price index, holidays, a national TV buy spread by population), one knot per week can't be told apart from it, and the fit refuses with `E_GEO_INVARIANT`. Then set `knots` to about one per 4 weeks (13 for a year), or drop those controls. The demo's `holiday` and `price_index` are national, hence `"knots": 13`.
   - `holdout.last_n_periods`: the last 8 to 12 weeks.
   - `controls`: the control names from `controls_daily`, or `[]`. Include the brand's promotion calendar (a 0/1 `promo` flag) when it has one: left out, promotions are credited to the channels that spend with demand (D382).
   - `geo_scale`: `"kpi"`. Each region is then scaled by its mean KPI instead of its population, so a region that sells more per head doesn't push its seasons into the channels (D380, D381). Unset means population, Meridian's choice; the calibrated interval is learned on `"kpi"` fits and gives a population-scaled run its widest widening (D386). It's an opt-in improvement, not the product default: on the fresh eval it cut ROI error and raised raw coverage, but it didn't pass the bar on false confidence ([D391](../../../DECISIONS.md#d391-converge-the-bar-failed-the-features-stay-opt-in-2026-10-30)).

   For example, for the demo:
   ```json
   {
     "kpi": "revenue",
     "time_grain": "week",
     "channels": [
       {"name": "google_search", "spend_column": "google_search"},
       {"name": "meta", "spend_column": "meta"},
       {"name": "pinterest", "spend_column": "pinterest"},
       {"name": "tiktok", "spend_column": "tiktok"}
     ],
     "controls": ["holiday", "price_index"],
     "seasonality": "knots",
     "knots": 13,
     "geo_scale": "kpi",
     "holdout": {"last_n_periods": 8},
     "sampler": {"chains": 4, "warmup": 1000, "draws": 1000, "seed": 1}
   }
   ```

3. Fit the newest load:
   ```bash
   uv run caliper fit --spec spec.json --json
   ```
   To fit a particular load, pass the `data.snapshot_id` that `caliper data load` printed. For long fits, queue a job instead, run a worker, and check it (`status` is `queued`, then `running`, then `succeeded` or `failed`; `run_id` is known from the start):
   ```bash
   uv run caliper fit --spec spec.json --snapshot <snapshot_id> --async --json
   uv run caliper jobs work --once
   uv run caliper jobs status <job_id> --json
   ```
   The same spec, data and seed always give the identical result. A second fit like the one above is recorded with `same_result_as` (the first run's id) and isn't treated as a new model: it doesn't replace the latest model or expire proposals.

   Errors you may see, before anything runs:
   - `E_NO_DATA`: nothing is loaded into this workspace yet: run `first-load`.
   - `E_SNAPSHOT_NOT_FOUND`, `E_SNAPSHOT_NOT_IN_WORKSPACE`: a workspace fits only snapshots loaded into it. Load the data with `-w <workspace-id>`.
   - `E_BAD_SPEC`: the spec doesn't match the schema; each error names the field (e.g. `channels[0].spend_column`) and says what to change.
   - `E_GEO_INVARIANT`: a control or channel is the same in every region under one knot per week; the message names them and the hint gives a `knots` value.
   - `E_COLLINEAR_CHANNELS`: two channels' spend moves in (near) perfect lockstep, or one is almost exactly a mix of others, so no model can split credit between them. The message names them. Combine them into one channel (add their spend) and fit that; to measure them apart, vary one on its own first (alternate them across regions for 6 to 8 weeks) or run a geo test. Readiness flags it in advance (the `lockstep` check, red).
   - `E_CHANNEL_NO_SPEND`: a channel in the spec has no spend in the weeks fitted (it launched in the days after the last whole week, or was dark for the whole window), or has spend but no impressions where it names an `exposure_column`, so there is nothing to estimate it from. The message names it. Leave it out of `channels` and fit again; fit it once it has spent. Daily data is summed into whole weeks from its first day, so the days after the last whole week aren't fitted.
   - `E_TIME_GRAIN`: the calendar has gaps or doesn't match `time_grain`.
   - `E_UNSUPPORTED_SPEC`: the engine can't express part of the spec; the message lists every problem.

4. Read the diagnostics and the estimates, without refitting:
   ```bash
   uv run caliper runs show <run_id> --estimates --json
   ```
   `data.converged` says whether the sampler converged, and `data.channels.<channel>` gives `roi`, `mroi` (the return on the next dollar) and `contribution` (revenue the channel caused), each with `estimate`, `ci_low` and `ci_high` (a 90% interval). If `converged` is false (R-hat ≥ 1.01, bulk or tail effective sample size below 400, divergences, or a parameter that couldn't be checked), the run isn't decision-ready and can't back a budget proposal: `caliper runs show <run_id> --json` lists the reasons under `data.diagnostics.problems`, overall first, then the slowest parameters by name (for example `beta_gm_dev[US-MT, google_search] R-hat 1.012` or `knot_values[6] bulk ESS 104`). Say so, then refit before reading results as decisions. More draws, or another seed, is the fix, not a looser threshold.

   What the demo needs, measured on an M-series Mac (4 chains, knots 13, one fit at a time). Since D623 the engine shifts each region's level by its media contribution, adapts a low-rank mass matrix and targets acceptance 0.9 (the same model, faster mixing):

   | warmup / draws | wall time | converged |
   |---|---|---|
   | 1000 / 1000 | about 25 s | 10 of 10 seeds (R-hat at most 1.008, bulk ESS at least 542, no divergences; D630) |

   So the example uses 1000 / 1000, the sampler the calibrated interval was learned at (D629). If a fit still misses by a little (R-hat just over 1.01, a single divergence), refit with another seed; if it misses by a lot, raise `draws`. Each refit is a new run; cite only the converged one.

   If the brand has finished geo or lift tests, fit once more with them (skill `analyse-test`, step 4): `--calibrate --calibrate-scope window` takes each geo test's ROI as the channel's ROI over the history, and the tested channel can then get a validated, narrower interval (D639, D640; conditions in that skill); the default `--calibrate-scope test` dates it to the test's own days and keeps every interval at its widest. Say which you used.

5. Explain ROI per channel **with its interval** and the caveats from the answer. Never quote an estimate without its interval. Point out channels the readiness report said can't be separated.

6. Anyone can check the run later. Replay fits it again from the manifest and checks the result is identical:
   ```bash
   uv run caliper replay <run_id> --json
   ```

7. Optional: a Meridian reference fit, to show Meridian's own numbers next to Caliper's. It runs on Modal, which costs money (a cent or two for a small model, about $0.14 for the demo at 4 x 1000 draws), so a person must have set `[compute] modal_enabled = true` in `caliper.toml`. Don't change it yourself. Expect it to take about **15 minutes on CPU for the demo** (a small model, a minute or two). Meridian can't leave unobserved KPI days out, so it needs a snapshot where every region's KPI is observed every day. Load that copy with `--no-promote`: it's recorded in the workspace and can be fitted by id, but it doesn't become the workspace's current data, so readiness, the app and the next `caliper fit` keep using the real load (with its gap). For the demo, export with `--clean` into another directory:
   ```sh
   uv run caliper-sim export --world us_dtc --out data/demo/us_dtc_complete --clean --end yesterday
   uv run caliper data load data/demo/us_dtc_complete -w <workspace-id> --no-promote --json
   uv run caliper fit --engine meridian --spec spec.json --snapshot <snapshot_id> --json
   ```
   With `--json`, the result is printed on stdout when the fit ends; progress goes to stderr meanwhile (`caliper: fit <run_id> (meridian): started`, then a line every 30 seconds, `CALIPER_PROGRESS_SECONDS` to change it). To not wait, add `--async`: it works with `--engine meridian` too. The job is checked (compute on, KPI complete) when you queue it, then `caliper jobs work --once` runs it and `caliper jobs status <job_id> --json` reports it, as in step 3.
   A cached fit of the same inputs costs nothing and is labelled `cache_hit`. Errors particular to the reference engines:
   - `H_COMPUTE_DISABLED`: paid compute is off. Ask a person; don't change it yourself.
   - `E_KPI_UNOBSERVED`: some region-week KPI cells are missing; the hint names them. Fit with the default engine instead, or fix the KPI source and load again.
   - `E_FIT_FAILED`: the remote fit failed. The run is marked failed and keeps the cost of its Modal calls (`caliper runs show <run_id> --json`, `manifest.compute_calls`).

   `caliper replay <run_id> --no-cache` refits a reference run on Modal as a new run (its parent is the original) and reports whether the two agree within Monte Carlo error.

8. Record findings in `context/model-learnings.md` with the run id and the snapshot id.
