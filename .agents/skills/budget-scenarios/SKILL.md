---
name: budget-scenarios
description: Explore what-if budget changes on a fitted model (cut or raise the total, pause a channel, move money between channels) with `caliper scenario`, and plans inside the brand's limits with Caliper's confident re-plan, and explain each with its uncertainty. Use when someone asks "what if we cut / add / move / pause budget", wants to compare spend scenarios, or wants a plan inside their constraints.
---

# Budget scenarios

Two tools, both recorded runs whose numbers are reproducible and come from code, not from you:
- **`caliper scenario`** answers "what happens if we do X" for a fixed change: a total cut or raise, a channel paused, a share moved between channels (D700). Each comes with the KPI change, the profit change, its ranges and the chance of a gain.
- **`caliper recommend-test --gate 0.8`** (the confident re-plan, D624) answers "what should we do within these limits": it picks a plan.

Never build a plan by ranking channels on average ROI, and never extrapolate a response curve by hand.

## 1. Start from a usable fit
You need a Caliper fit run that converged: the `fit.run_id` in `report.json`, or the run `caliper fit` printed. Check `uv run caliper runs show <fit_run_id> --estimates --json` (`converged: true`). If it didn't converge, stop and explain (skill `first-fit`, step 4). Read the brand's limits from `context/intake.yaml` (`goals`, and channels with `fixed_budget`).

## 2. A what-if: `caliper scenario`
It needs an advice run (`recommend-test <fit> --gate 0.8`; the report's is in `report.json` under `runs`, step `advice`).
```bash
uv run caliper scenario <advice_run_id> [--total 0.8] [--pause <channel>] \
  [--shift <from>:<to>[:share]] -w <workspace> --token <token> --json
```
Options repeat; with none you get the standard set (total x0.8, x0.9, x1.1, x1.25 and each channel paused), which `caliper report` also shows under "What if". `--shift meta:tiktok` moves 20% of meta's planned spend to tiktok, the total kept. A channel can't go past 3x its planned spend, and a channel with no planned spend can't receive a shift (the model has no curve for it).

Read each entry of `data.scenarios`:
- `spend_change` and `spend_change_pct`, over the advice run's plan weeks (`plan_weeks`); the changes are counted over those weeks plus `carryover_weeks`.
- `profit_change.recalibrated`: **the numbers to quote** (`median`, the centre; ranges by level; `chance_gain`). Don't quote `profit_change.median` as the centre: that is the raw one. On simulated brands the model under-rated what spend changes do at the margin, so cuts and pauses lose more and raises gain more than its raw numbers say; each direction (cuts and pauses, raises, shifts) has its own correction, which held on a holdout of 74 fresh simulated brands (D699). `profit_change.raw` is the posterior as it is, for comparison. A range of `null` reached past what the model's draws cover: say the range is wider than the model can state.
- `holdout`: how often such ranges held the truth on that holdout (`recalibrated_cover`), for this kind (`measured_on: kind`) or only its direction (a size it didn't test). Quote it beside the range. Raises' 90% ranges held 82% and shifts' 87%: slightly over-confident still; shifts' chance of a gain is barely better than raw.
- `size`: `tested`, `between_tested` (a cut between x0.8 and x0.9, or a raise between x1.1 and x1.25) or `untested` (warned, `W_SCENARIO_UNTESTED_SIZE`): say so when you quote it.
- `kpi_change`: the KPI change, raw ranges (not recalibrated; their 90% ranges held only 73-81% on the holdout, `holdout.kpi_raw_cover90`): call them too narrow.
- `profit_change` is null when the KPI has no value per unit: give the KPI change only.
- Read `caveats`. On an unconverged fit (`W_SCENARIO_UNCONVERGED`) don't quote the numbers.

A scenario is a what-if, not advice: to recommend a change, use the re-plan below.

## 3. A plan within limits: the confident re-plan
```bash
uv run caliper recommend-test <fit_run_id> --gate 0.8 \
  [--cap-monthly <total paid spend a month>] \
  [--adjustable <channels that may change, comma-separated>] \
  [--max-multiplier 1.5] [--min-multiplier 0.5] \
  [--horizon-weeks 26] -w <workspace> --token <token> --json
```
- `--gate 0.8` is required: it returns the confident plan (`data.gated`), the one Caliper ships. The ungated plan beside it isn't a recommendation.
- `--cap-monthly`: the total across every channel. Below today's total, channels are cut to meet it (`forced` cuts); above it, the channels that may change can grow past `--max-multiplier` together to reach it.
- `--adjustable`: leave out channels whose spend is fixed (contracts). Leaving the option off means every channel may move.
- Limits other than 0.5x to 1.5x and today's total are the brand's choice; the confident rule was chosen with the defaults, so say that once.
- The limits also shape the test ranking in the same output: a test is only worth something if its result could move the budget within them (with every channel fixed, none is).
- Each call is recorded (`data.run_id`); `caliper replay <run_id>` reproduces it. The test ranking in the same output is advice only (`W_VOI_ADVICE_ONLY`); it isn't about the budget.

Typical scenarios: today's total (no flags); a cut (`--cap-monthly` 10-20% below today's); an increase; one channel fixed; a cautious plan (`--max-multiplier 1.2 --min-multiplier 0.8`). Run at most a handful and say why each one.

## 4. Read each re-plan
From `data.gated`: `moves` (false means no change is confident enough: a valid answer), `spend` and `multipliers` per channel, `changed`, `forced`, `not_informed` (held because the data hasn't informed them: a test would), `gain_bad_case` (the gain over today's plan in the worst 20% of plausible scenarios), `gain_mean`, `chance_gain`, `sentence` and `guard` (the loss guard, on by default since D679: `action` `none`, `shrunk` when the plan was scaled back so its worst 1-in-10 scenario loses at most 5% of planned spend, `held` when no scaled-back version met that; `--loss-guard none` turns it off, which a scenario should only do to show what the guard changed). `data.today.planned_spend` is today's plan over the same horizon.

Present a small table per scenario: channel, today, proposed, change; then the bad-case and average gain, in the KPI's units (money only when the KPI is revenue or has `revenue_per_kpi`). These are the model's projections from its posterior widened by a fixed allowance for model error: a direction, not a promise. A cut that loses little in the bad case is often the most useful finding.

## 5. Hand off
- A scenario the person wants to act on becomes a proposal (skill `prepare-budget-proposal`), which a person approves; caps in `caliper.toml` still apply and you can't change them.
- Channels held as `not_informed`, or whose ranges span the target: suggest a geo test (skill `design-geo-test`) and say the ranking of tests is advice.
- Suggest acting gradually: move part of the way, keep the rest as a holdout, and compare in the next report (skill `read-report`).
