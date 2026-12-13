---
name: walkthrough
description: Guide someone new through Caliper end to end on the simulated demo brand, from an empty checkout to a report they understand, before they bring their own data. Use when someone asks for a tutorial, a demo, a first run, or "how does this work".
---

# Walkthrough on the demo brand

A guided first run. Go at the person's pace, explain each step before running it, and stop for questions. Everything here runs on this machine and costs nothing: no paid compute, no real ad accounts. The demo brand is simulated, so its numbers are not anyone's real results; say so.

## 1. Check the machine
```bash
docker compose up -d --wait
uv run caliper doctor --json
uv run caliper db migrate
```
Fix anything `doctor` reports with `ok: false` using its `hint`. If the Rust engine is missing, `make engine` builds it.

## 2. Make the demo data
```bash
uv run caliper-sim export --world us_dtc --out data/demo/us_dtc --end yesterday
```
Open `data/demo/us_dtc/dataset.yaml` and a few rows of each table with the person and explain the input data contract (skill `prepare-data` has the detail):
- `kpi_daily`: the outcome (here revenue) per region per day. A missing row means "not observed", never zero; the demo has a deliberate 7-day tracking gap in one region.
- `media_daily`: spend per channel per region per day. A missing row is zero spend.
- `controls_daily`: things that move sales but aren't ads (holidays, price).
- `geos`: the regions and their population.
- `experiments` (optional, not in the demo): finished geo tests. A test makes that channel's answer much more certain (D639).

Then check it, and read every warning out in plain words:
```bash
uv run caliper data validate data/demo/us_dtc --json
```

## 3. A workspace and a token
```bash
uv run caliper workspace create demo --admin <their email> --name "Demo"
```
It prints the admin token once. The person keeps it; don't store it anywhere. Explain that agents get their own tokens and can only propose changes, never apply them.

## 4. Goals (optional, shows the onboarding)
Write a short intake for the demo so the report has targets and limits to show. Tell the person these are made-up demo goals; for their own brand the `setup` skill interviews them.
```yaml
# data/demo/intake.yaml
brand: Demo DTC (simulated)
experience: beginner
business_model: DTC ecommerce
kpis: [{name: revenue, is_revenue: true, source: simulated shop}]
channels:
  - {name: google_search}
  - {name: meta}
  - {name: pinterest}
  - {name: tiktok}
regions: US states
goals:
  target_roi: 1.5
```
The report in step 5 reads it first and warns `W_INTAKE_UNKNOWN_KEY` for any key the intake doesn't define (a misspelling would otherwise be ignored); a broken intake stops it with `E_INTAKE_INVALID` before anything runs.

## 5. The report, in one command
```bash
uv run caliper report data/demo/us_dtc -w demo --token <token> --intake data/demo/intake.yaml --json
```
About 6 minutes on a 4-CPU machine, most of it the trust grades. While it runs, explain what it does, step by step: validate and load the data (frozen as a snapshot, so the report can be reproduced), check readiness, fit the model (Google Meridian's model, run here in Rust), grade how far to trust each channel, compare each channel with the target, work out a cautious budget shift, and rank what to test next (advice only: on simulated brands that ranking hasn't beaten picking a channel at random, D643).

## 6. Read it together
Open `caliper-report/demo/report.md` and the charts in `caliper-report/demo/charts/`. The `read-report` skill has the full guide; the main points for a first reading:
- Each channel's return comes with a 90% range. A wide range is an honest answer: the data can't pin that channel down yet.
- "Decision-ready" means the whole range is on one side of break-even. On the demo, expect most or all channels not to be, because their calibrated ranges span break-even. That is the honest state of a model without a geo test, not a fault.
- Trust grades (A to D) say how far to rely on each channel's number and why.
- The budget shift only moves channels the data has informed, and only when even its bad case beats today's plan; "no confident change" is a common, valid answer.
- What to test next is advice. A geo test (skill `design-geo-test`) is how a wide range gets narrow.
- Suggestions are the next steps, first things first, each with an id. Acting on one, recording it in `context/actions.yaml` and rerunning the report into the same folder shows whether it was resolved and how the numbers moved (skill `read-report`, steps 4 and 7).

## 7. What next
- Reproduce any number: `uv run caliper replay <run_id>` (run ids are in the report's last table).
- Try a what-if on the budget: skill `budget-scenarios`.
- Their own brand: skill `setup` (interview and intake), then `prepare-data`, `validate-data` and `caliper report` on their folder.
- Look-alike brands (optional, about 10-20 minutes more): `uv run caliper-sim twin data/demo/us_dtc --salt <a new salt> --n 4 --fit report --out twin` builds four simulated brands shaped like the data, fits them and writes `twin/twin_leans.json`; rerun the report with `--twin twin/twin_leans.json` and it says which channels the model tended to over- or under-rate on brands like this one (a direction only, D684, D685), with a caution on any budget move against it.
- What Caliper has proven and what failed: `docs/SCORECARD.md`.
