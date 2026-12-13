---
name: validate-data
description: Check a prepared dataset against Caliper's input contract with `caliper data validate`, read every finding and fix it at the source. Use after preparing or refreshing data, and before `caliper data load`.
---

# Validate the data

```bash
uv run caliper data validate data/brand --json
# or a Postgres schema
uv run caliper data validate "postgresql://user@host/db?schema=caliper_export" --manifest dataset.yaml --json
```

The envelope lists **every** problem at once: `errors` (codes `E_DATA_*`)
block loading, `warnings` (`W_DATA_*`) load but need a look. `data.findings`
has each one with its table, a count, up to three example rows and a hint.
`data.summary` has row counts, the complete range, the KPI's observed share
and each channel's spend and UNKNOWN share. Exit code 0 means loadable.

Fix problems **where they come from** (the export query, the crosswalk, the
FX join), not by editing the files, then validate again. Never "fix" a check
by deleting rows you don't understand: ask a person.

## What each code means

| code | fix |
|---|---|
| `E_DATA_SOURCE_MISSING`, `E_DATA_SOURCE_UNREADABLE` | Wrong path, or the Postgres URL/schema/permissions |
| `E_DATA_MANIFEST_MISSING`, `E_DATA_MANIFEST_INVALID` | Write or fix `dataset.yaml` (schema: `contracts/schemas/data_manifest.schema.json`) |
| `E_DATA_TABLE_MISSING`, `E_DATA_TABLE_AMBIGUOUS`, `E_DATA_TABLE_UNREADABLE` | One readable file per table: `<table>.parquet` or `<table>.csv` |
| `E_DATA_COLUMN_MISSING` | Add the required column; `W_DATA_COLUMN_UNKNOWN`: extra columns are ignored |
| `E_DATA_TYPE` | Dates `YYYY-MM-DD`, plain numbers (no symbols or thousands separators), booleans `true`/`false` |
| `E_DATA_NULL` | Required values are empty |
| `E_DATA_DUPLICATE_KEY` | Keep the latest restated row per key; sum platform keys that map to one geo; two KPI sources need summing on purpose or different names |
| `E_DATA_NON_FINITE` | NaN or infinity: usually a division by zero or a failed FX join upstream |
| `E_DATA_NEGATIVE` | Net refunds on their day; never a negative day |
| `E_DATA_CURRENCY` | Convert to the reporting currency at each transaction date's rate |
| `E_DATA_RESERVED_GEO` | Don't list `UNKNOWN` or `NATIONAL` in `geos` |
| `E_DATA_POPULATION` | Whole number above zero per geo |
| `E_DATA_CHANNEL_ID` | Lowercase letters, digits and `_` |
| `E_DATA_UNKNOWN_GEO`, `E_DATA_UNKNOWN_CHANNEL` | Extend `geos`/`channels`, or fix the crosswalk or campaign mapping |
| `W_DATA_NATIONAL_MISMATCH` | `NATIONAL` rows only for channels with `has_geo: false` |
| `W_DATA_CHANNEL_NO_SPEND` | A listed channel spent nothing in the range: dormant, or its rows are missing |
| `E_DATA_COMPLETE_IN_FUTURE`, `E_DATA_COMPLETE_BEYOND_DATA` | End `complete` at the last settled day the data actually has |
| `W_DATA_ROWS_OUTSIDE_COMPLETE` | Provisional days beyond `complete.end`; not loaded |
| `W_DATA_CHANNEL_ENDS_EARLY` | An always-on channel (spend on 90% of the 28 days before its last spend) stops 1 to 7 days before `complete.end`: most often its newest rows haven't arrived. Check the export; if they're late, end `complete` at its last spend day or wait. If it really was paused, set `channels.active_to` to its last day (and say why in `context/data-sources.md`): the check then measures to that date and stays quiet |
| `W_DATA_CHANNEL_WENT_DARK` | Any channel with no spend for more than 7 days at the end of the range. Ask whoever runs it: paused or stopped is fine (those days are zero spend, and its effect is measured from when it ran), so set `channels.active_to` to the last day it ran; still running means its rows are missing |
| `E_DATA_CHANNEL_ACTIVE_RANGE` | A channel's `active_from` is after its `active_to`. Fix the dates |
| `E_DATA_SPEND_OUTSIDE_ACTIVE` | A channel has spend outside its declared `active_from`..`active_to`. Either the declaration is wrong (widen it) or rows are mislabelled |
| `W_DATA_CHANNEL_GAP` | An always-on channel (spend on 90% of the 28 days either side) with no spend for 5+ days mid-range, then spending again. Ask whoever runs it: a pause is fine (zero-spend days help measure it; note it in `context/data-sources.md`); if it was running, the export dropped those days and the model reads them as zero spend: re-pull them (D650) |
| `W_DATA_CHANNEL_STARTS_LATE` | A channel's first spend is more than 28 days after `complete.start` (and it declares no `active_from`). Every day before reads as zero spend. Ask whoever runs it: if it launched then, set `channels.active_from` to that day and the warning goes away; if it ran earlier, the export starts late for it: re-pull its earlier rows. Flighted channels whose first flight comes late (TV, outdoor) get it too: about one channel in six on simulated brands (D652) |
| `W_DATA_SPEND_SCALE_JUMP` | A channel's spend 20x or more above (or below) its usual level: on a run of neighbouring spending days (`kind: spike`: flagged against the median of the channel's other spending days within 45 days either side, kept only if it is also far from the spending days just before it and just after it (one side when only one has 7+ such days, the window median when neither has 3), which `times_usual` is measured against; a run below needs 3+ days, as one or two low days are usually partial days) or from a day on (`kind: step`, dated where the spend splits best; a step can't tell whether the days after it or before it are the slip). `at_edge: true` means a spike touches the channel's first or last spending day, or a step has all of them on one side within 45 days: then the flagged days may be right and the rest the slip. Near 100x or 1/100 it is nearly always units: cents written as whole currency, or the reverse; near 1,000x, thousands; other factors, a second currency. Check those days against the platform and fix the export: the model reads them as real spend. A real change that big (a launch at test budget, then scaled) is rare; note it in `context/data-sources.md`. Smaller slips (a currency at 1.5x) are not caught (D652) |
| `W_DATA_MEDIA_DAY_EMPTY` | A day with no media at all: usually a failed export partition |
| `E_DATA_KPI_NOT_FOUND` | `kpi.name` in `dataset.yaml` must be a `kpi_name` in `kpi_daily` |
| `E_DATA_KPI_VALUE_MISSING` | Observed rows need a value; otherwise `observed: false` |
| `E_DATA_KPI_DAY_EMPTY` | A day with no KPI row in any geo: a failed export, or send `observed: false` rows |
| `E_DATA_KPI_COVERAGE` | Under half the KPI's geo-days observed: check the KPI's geo mapping or use a coarser geo unit |
| `W_DATA_KPI_UNOBSERVED` | Unobserved geo-days (absent or `observed: false`); masked, not zero. Fine for known gaps |
| `W_DATA_KPI_ZERO_RUN` | Observed zeros for days while other geos report: broken tracking? Send `observed: false` |
| `W_DATA_KPI_LEVEL_SHIFT` | The KPI steps 20%+ in every geo on one day and stays there, flat either side, while spend didn't move as much. Ask what changed: a tracking or definition change (restate one side, start `complete` after it, or add a 0/1 step control from that day); a real business change (add the step control). It catches big clean steps only; on simulated worlds it missed a 25% break inside a seasonal rise (D650), so ask about tracking changes anyway |
| `W_DATA_REGIONAL_TREND` | Some geos' share of the KPI grows or shrinks steadily against the rest (about 10%+ a year, a year or more of data, those geos holding 10%+ of the KPI) while their share of spend didn't follow. The model gives every geo one shared trend, so media running where sales grow takes the growth: on simulated brands built this way media credit came out about 1.8x too high (D704). Ask why those geos moved (a market ramping, distribution won or lost, a competitor, store counts); a cause measured by geo and day goes in as a control; otherwise tell the user the channel returns are likely too high. On fresh simulated brands it caught about 4 in 5 such brands, with 0-2% false alarms on ordinary simulated brands (3% where the KPI's recording changed everywhere, small B2B counts); weakest on small B2B lead counts. Silence isn't proof: it needs a year of 7-day blocks with every main geo observed, so scattered regional KPI gaps or a negative week stop it running (D707-D710) |
| `W_DATA_UNKNOWN_GEO_SPEND` | Spend you couldn't place: extend the crosswalk. Above 10% the channel's geo split isn't trustworthy |
| `W_DATA_SPEND_WITHOUT_EXPOSURE`, `W_DATA_EXPOSURE_PARTIAL`, `W_DATA_CLICKS_EXCEED_IMPRESSIONS` | Delivery joined at the wrong grain, or impressions only on some rows |
| `E_DATA_CONTROL_INCOMPLETE` | Every control needs every geo and day in the range |
| `W_DATA_CONTROL_OUTLIER` | Control values more than 10 robust deviations from the control's median (0/1 flags aren't checked). Usually a unit mix-up or typo: fix it at the source. Left in, a handful of such values stopped the fit converging in the messy-data dry run (D650) |
| `E_DATA_EXPERIMENT_DATES`, `E_DATA_EXPERIMENT_INTERVAL` | Dates in order; `ci_low <= estimate <= ci_high` |

Readiness uses the same rule for how a channel's spend ends (its
`recent_spend` check), so a channel flagged here is amber there too.

Report the warnings you accept to the person in plain words ("4% of Meta
spend couldn't be placed in a state; that's fine for now") and record them in
`context/data-sources.md`. Then `first-load`.

## Paused or missing?

A channel that stops spending looks the same as one whose rows didn't arrive.
The `channels` table can say which: `active_from` and `active_to` (optional
dates) declare when the channel was meant to run. With `active_to` set, the
end-of-data checks measure to that date, so a declared pause raises no
warning, and spend outside the range is an error. Leave both empty for an
always-on channel.
