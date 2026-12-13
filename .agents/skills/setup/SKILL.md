---
name: setup
description: Set up Caliper for a brand from scratch, or refresh its context. Interviews a person about the business, writes context/intake.yaml, checks the data, and produces the measurement plan. Use when someone says "set up Caliper", "onboard our brand", or points you at a new company.
---

# Set up Caliper for a brand

You are replacing the first weeks of a measurement consultant's work. Ask before
you assume, and never invent the brand's facts or data.

## 1. Check the environment
```bash
uv run caliper doctor --json
```
Fix anything with `ok: false` using its `hint`. Run `uv run caliper db migrate` if the database isn't migrated.

## 2. Read what's already known
Read `context/intake.yaml` and `context/*.md` if they exist. Summarise them and ask whether to continue or start fresh. Flag anything older than 90 days.

## 3. Interview (a few questions at a time)
Start by asking how much measurement they know (`experience`: beginner, intermediate or advanced) and adapt to it: define jargon (ROI, incrementality, geo test, interval) for beginners; be direct and statistical with advanced users.
1. Business model, products, who buys, where (countries, regions).
2. KPI: what counts as success (revenue, orders, signups, installs), where it's recorded, and what one unit is worth if it isn't revenue (revenue, margin or lifetime value). See the `define-kpi` skill.
3. Channels: every paid channel, rough monthly budget, how budgets are set (fixed plan, follows sales, auto-bidding, agency: `budget_set_by` in the intake; the plan only asks again for channels where it's missing), and which can't be paused or held out in some regions.
4. Regions: which geo unit makes sense (`prepare-data`, section 1), and regions that must never be held out.
5. Seasonality, promotions, launches, outages, price changes in the last two years.
6. Past experiments (geo tests, platform lift studies, go-dark periods) and their results.
7. Decisions: how often budgets are set, and who approves changes (their emails become approvers).
   Goals and limits (`goals` in the intake; every field optional, leave out what they don't know):
   - `target_roi`: the return per unit spent a channel should reach (a ROAS target; 1 is break-even for revenue). For a KPI that isn't revenue, `target_cost_per_kpi` instead: the most one order or sign-up should cost. Ask what they use today and where it comes from; a target from a platform's own dashboard is usually higher than what a model or a test will show.
   - `monthly_budget`: the most paid media may spend a month in total, every channel included. Leave it out if the budget is "about what we spend now".
   - `max_channel_growth` and `min_channel_cut`: how far one budget change may move a channel, as a multiple of today's spend (Caliper's defaults are 1.5 and 0.5, the limits its confident re-plan was checked with; other values are the brand's choice and the report says so).
   - Per channel, `fixed_budget: true` for spend that can't move (contracts, sponsorships, a minimum the business sets). Use the data's `channel_id` as the channel's `name`, or the report can't match it.
   - `notes`: seasonal targets, deadlines, who sets the targets.
8. Data: where media, the KPI and offline plans live (warehouse, exports, agency sheets, finance systems), what's missing. Ask "what do you have?" before planning.
9. The business questions to answer, in priority order.

## 4. Write the intake
Write `context/intake.yaml` matching `caliper.contracts.intake.Intake` (fields: brand, experience, business_model, kpis, channels, regions, seasonality, promotions, past_experiments, protected_regions, decision_cadence, approvers, data_sources, goals, open_questions). Don't record secrets or raw customer data. The schema is [`contracts/schemas/intake.schema.json`](../../../contracts/schemas/intake.schema.json); `caliper plan` warns `W_INTAKE_UNKNOWN_KEY` (with the path, e.g. `channels[2].budget`) for any key it doesn't define, because that answer is otherwise ignored. Fix the spelling or move it; don't leave warnings.

Create the workspace and grant roles. `workspace create` prints the first admin's token once; give it to that person, never keep it yourself. Granting a role needs an admin's token:
```bash
uv run caliper workspace create <workspace-id> --admin <admin-email> --name "<Brand>"
uv run caliper workspace grant <email> approver -w <workspace-id> --token <admin-token>
```
If a command rejects a document (`E_BAD_SPEC`, `E_BAD_PROPOSAL`, `E_INTAKE_INVALID`), each error names the field path and says what to change.

## 5. Prepare and load data
Caliper has no connectors: the data comes from the company's own systems. A brand moving from Sommmelier imports its CSV with `caliper data import-sommmelier` (`prepare-data`, section 9). Otherwise use `prepare-data` to write the contract tables (warehouse queries and agency spreadsheets alike), `validate-data` until there are no errors, then `first-load`.

## 6. Readiness and plan
```bash
uv run caliper readiness -w <workspace-id> --snapshot <snapshot_id> --json
uv run caliper plan -w <workspace-id> --intake context/intake.yaml --snapshot <snapshot_id> --write --json
```
Explain the plan in plain English: what can be modelled now, what needs a test or planned variation first, which channels the data can't separate (and that their combined effect may still be measurable), and what data to add. "We can't tell yet" is a real answer; say what would tell us and what it would cost.

## 7. Hand off
Summarise what was captured, what's missing, and the next step: usually `caliper report <data folder> -w <workspace-id> --intake context/intake.yaml` (one command: fit, trust grades, each channel against the targets, a budget shift within the limits, and test advice; skill `read-report` explains it), or `first-fit` and then `prepare-budget-proposal` step by step. New to Caliper? The `walkthrough` skill runs all of this on the demo brand first. Proposals are `ProposalIn` documents ([JSON Schema](../../../contracts/schemas/proposal_in.schema.json)); the `prepare-budget-proposal` skill covers the budget ledger, caps, dry runs and evidence.
