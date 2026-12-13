---
name: prepare-data
description: Turn a company's warehouse, exports or spreadsheets (Snowflake, BigQuery, Postgres, agency sheets) into Caliper's input data contract - media_daily, kpi_daily, geos, channels, optional controls and experiments, plus dataset.yaml. Use when a brand is getting its data ready for Caliper, choosing its geo unit, or refreshing the data.
---

# Prepare the data

Caliper has no connectors. You (the company's agent, with access to its
systems) write a small set of tables in a fixed shape; Caliper validates them,
freezes them and models them. The pipeline work is yours: geo mapping, FX,
restatements, dedupe and spreading offline flights are all done **before**
the data reaches Caliper. The validator catches the symptoms when one goes
wrong, so run it often (`validate-data`).

Never invent data. If something is missing or ambiguous (a channel name, a
currency, a region), ask a person and write down the answer in
`context/data-sources.md`.

## The contract

A dataset is a directory (or a Postgres schema) containing `dataset.yaml` and
one file per table, Parquet or CSV with a header row. JSON Schemas for every
table and the manifest are in `contracts/schemas/data_*.schema.json`.

| table | one row per | columns (bold = required) |
|---|---|---|
| `media_daily` | date x geo x channel | **date**, **geo_id**, **channel_id**, **spend**, impressions, clicks, reach, currency |
| `kpi_daily` | date x geo x KPI | **date**, **geo_id**, **kpi_name**, value, **observed** |
| `geos` | geo | **geo_id**, **name**, **population**, country |
| `channels` | channel | **channel_id**, platform, **has_geo**, name, active_from, active_to |
| `controls_daily` (optional) | date x geo x control | **date**, **geo_id**, **control_name**, **value** |
| `experiments` (optional) | past test | **experiment_id**, **channel_id**, **kind**, **start_date**, **end_date**, geo_ids, **kpi_name**, **estimate**, ci_low, ci_high, ci_level, **unit**, notes |

`dataset.yaml`:

```yaml
contract_version: "1"
brand: Northwind Goods
reporting_currency: USD          # every money column is in this currency
timezone: America/New_York       # the day boundary every date uses
kpi:
  name: revenue                  # the kpi_daily.kpi_name to model
  is_revenue: true               # false for orders, signups...; then set revenue_per_kpi
  description: Shopify net sales after refunds, by shipping state
geo_unit: region                 # country | region | market | postcode
complete:                        # days you vouch for: every table complete and settled
  start: 2024-01-01
  end: 2025-12-28
notes: Meta account bills in AUD, converted at the daily RBA rate.
```

The rules that matter most:

- **Missing media means zero spend; missing KPI means unobserved.** Ad
  platforms drop zero-spend rows, so an absent `media_daily` row is zero.
  A KPI source that stops reporting a geo has usually broken tracking, so an
  absent `kpi_daily` row is treated as *not measured*, never as zero sales. If
  you know a day is wrong (a tag broke, a store was offline in the data but
  not in reality), send it with `observed: false`; you may keep the value it
  had. If a geo really sold nothing, send `value: 0, observed: true`.
- **One row per key.** Restatements replace rows, they don't add them. Two
  sources for one KPI name (two Shopify stores, Shopify and GA4) must either
  be summed on purpose or get different `kpi_name`s.
- **Money in the reporting currency**, converted at each transaction date's
  rate (see FX below). Spend and KPI values are finite and never negative.
- **`complete` is a promise.** Caliper models exactly those days. End it at the
  last day every table has settled, not today.

## 1. Choose the geo unit

Geo models and geo tests need regions that every ad platform can target and
report on, that have enough sales each day, and that don't leak much into
each other.

1. Start coarse. US: states or Comscore markets (Meta replaced Nielsen DMAs
   with Comscore markets in June 2026). Australia: the 8 states and
   territories, or capital city vs rest of state. Elsewhere: first-level
   regions.
2. Check each platform can report at that level: Meta `region` (or `dma` /
   `comscore_market`) breakdowns, Google Ads `geo_target_constant` via
   `user_location_view`, TikTok province ids in the AUDIENCE report. See
   `docs/research/data-ui-agents.md` for each platform's geo gotchas.
3. Check daily KPI per region: regions with many zero days should be merged
   with a neighbour.
4. Fewer than ~10 regions makes geo tests weak. Say so plainly; the design
   step reports power honestly.
5. Write `geos` with a population per geo (census, or the platform's audience
   size), and record the choice in `dataset.yaml` (`geo_unit`) and
   `context/intake.yaml` (`regions`).

`UNKNOWN` and `NATIONAL` are reserved: don't list them in `geos`.

## 2. Geo crosswalk

Platforms name regions their own way ("California", `US-CA`, Google criterion
`21137`, TikTok location ids). Build a crosswalk table once and reuse it:

```sql
-- crosswalk(platform, platform_geo_key, geo_id, valid_from, valid_to)
-- valid_from/valid_to handle changes such as Meta DMA -> Comscore (2026-06-22).
select m.date, coalesce(x.geo_id, 'UNKNOWN') as geo_id, m.channel_id,
       sum(m.spend_reporting) as spend, sum(m.impressions) as impressions,
       sum(m.clicks) as clicks
from media_by_platform_geo m
left join crosswalk x
  on x.platform = m.platform and x.platform_geo_key = m.region_key
 and m.date >= x.valid_from and (x.valid_to is null or m.date < x.valid_to)
group by 1, 2, 3
```

Match on codes first, then normalised names (case, punctuation, suffixes like
"State" or "DMA" stripped), then aliases a person confirms. Anything
unmatched goes to `UNKNOWN`, never dropped, so totals still match the
platform invoices; the validator reports each channel's UNKNOWN share
(`W_DATA_UNKNOWN_GEO_SPEND`) and readiness marks a channel amber below 95%
placed. Sum **after** mapping: several platform keys can map to one geo.

National-only media (TV, national radio, some podcasts) goes in with
`geo_id = 'NATIONAL'` and a channel with `has_geo: false`; Caliper spreads it
across geos by population. If the agency gives a regional split, use it
instead and set `has_geo: true`.

## 3. FX at the transaction date

Convert each row at **that day's** rate, never today's. Keep a daily rate
table (from finance, or a published central-bank series) with no gaps:

```sql
-- Snowflake / Postgres
select m.date, m.geo_id, m.channel_id,
       m.spend_local * fx.rate as spend      -- units of reporting currency per local unit
from media_local m
join fx_daily fx
  on fx.date = m.date and fx.from_currency = m.currency and fx.to_currency = 'USD'
```

Use an inner join and then check row counts: a missing rate must fail loudly,
not silently drop rows or convert at 0. Rates must be finite and above zero.
If you keep a `currency` column, it must equal `reporting_currency` on every
row (`E_DATA_CURRENCY`).

## 4. Restatements and provisional days

Platforms restate recent days: Meta for 28 days (attribution window), Google
Ads about 30 (conversions, invalid-click credits), TikTok up to 28, Shopify
refunds and edits for about 30, GA4 finishes processing within 72 hours.

- Re-pull each platform's restatement window on every refresh and keep only
  the **latest** version of each row:

  ```sql
  -- BigQuery
  select * except (rn) from (
    select *, row_number() over (
      partition by date, platform, account_id, campaign_id, region_key
      order by loaded_at desc) as rn
    from raw_meta_insights)
  where rn = 1
  ```

- If a key disappears from a later pull, the platform has zeroed it (deleted
  campaign): drop the old row too, don't keep its stale spend. For KPI rows
  the opposite applies: if a KPI geo-day disappears, send it as
  `observed: false` rather than silently zero.
- End `complete.end` three days before the day you pull the data
  (`complete.end = pull_date - 3`: pulled on 20 March, end on 17 March), so
  GA4 has finished processing and the newest platform numbers have settled.
  Keep the days after it in the export: they're provisional, aren't loaded
  (`W_DATA_ROWS_OUTSIDE_COMPLETE`), and the next refresh re-pulls them. Don't
  hold back the whole restatement window: re-pulling it on every refresh (above)
  is what keeps those days right. The demo export follows this rule.

## 5. Offline media and spreadsheets

Agency sheets come with merged headers, weekly flights, GRPs, mixed date
formats and notes rows. Put them in `data/offline/`, describe the structure
back to a person before mapping anything, and save the mapping (YAML next to
the sheet) so next month's sheet loads without asking again.

1. Map each row to: flight start and end, region (or national), channel,
   spend, currency, GRPs or impressions.
2. Spread flights evenly across their days unless the person says otherwise:

   ```sql
   -- Postgres: one row per day of each flight
   select d::date as date, f.geo_id, f.channel_id,
          f.spend / (f.end_date - f.start_date + 1) as spend
   from flights f, generate_series(f.start_date, f.end_date, interval '1 day') d
   ```
   (Snowflake: join to a calendar table; BigQuery:
   `unnest(generate_date_array(start_date, end_date))`.)
3. Ask about anything ambiguous: unknown channel names, missing currency,
   regions that don't match the geo unit, overlapping flights. Never guess.
4. Record the mapping decisions in `context/data-sources.md`.

## 6. The KPI

Use the number closest to money that's recorded reliably, daily and by
region (see `define-kpi`): orders by shipping region from the commerce
platform, not platform-reported conversions.

- Bucket orders to days in `dataset.yaml`'s timezone, net of refunds on the
  day they happened, never negative for a day.
- One row per geo and day the source measured, including real zeros.
- **KPI gaps.** When tracking breaks, a geo usually reports zero or nothing
  for days while the others carry on. Find them before export:

  ```sql
  -- geos at zero for 3+ days while most geos report
  with d as (
    select date, geo_id, value, avg((value > 0)::int) over (partition by date) as share_reporting
    from kpi_by_geo)
  select geo_id, min(date), max(date), count(*) from (
    select *, date - (row_number() over (partition by geo_id order by date))::int as grp
    from d where value = 0 and share_reporting >= 0.5) z
  group by geo_id, grp having count(*) >= 3
  ```
  Send those days with `observed: false`. The validator flags any it still
  sees (`W_DATA_KPI_ZERO_RUN`).
- **Tracking and definition changes.** Ask the person: did anything change
  how the KPI is counted during the range (a checkout tag, a consent banner,
  an attribution setting, what counts as an order or a signup)? A change
  like that moves every geo on the same day, and the model reads it as
  demand changing, crediting or blaming whatever media ran then. Restate one
  side so the series is on one basis if you can; otherwise add a step
  control (`controls_daily`, e.g. `tracking_v2`: 0 before the day, 1 from
  it) and note it in `context/data-sources.md`. The validator flags only
  big, clean steps (`W_DATA_KPI_LEVEL_SHIFT`, about 20% or more, flat either
  side); a change hidden in a seasonal rise gets past it (D650), so ask.

## 7. Controls and experiments (optional)

- `controls_daily`: drivers that aren't media (price index, promo flag,
  holidays, weather). Every control needs a value for every geo and day in
  the complete range; a promo flag is 0 when there's no promo. Send the
  promotion calendar if the brand has one: without it the model credits
  promotions to the channels whose spend follows demand (D382). Keep each
  control in one unit throughout: a price index sent as a percentage on a
  few days among fractions is enough to stop the fit converging (D650,
  `W_DATA_CONTROL_OUTLIER`).
- `experiments`: past geo tests and platform lift studies. `unit` is
  `incremental_kpi`, `roi` or `relative_lift`; give the interval and its level.
  Platform lift studies are the platform grading itself: say so in `notes`.

## 8. Write it out

```python
import pyarrow as pa
import pyarrow.parquet as pq

pq.write_table(pa.Table.from_pandas(media_df), "data/brand/media_daily.parquet")
```

Or point Caliper at a Postgres schema with the same table names:
`caliper data validate "postgresql://user@host/db?schema=caliper_export" --manifest dataset.yaml`.

Then run `validate-data`.

To see a finished example, export the demo brand:
`uv run caliper-sim export --world us_dtc --out data/demo/us_dtc` (add
`--end yesterday` for current dates, as if pulled today: the last two days
are provisional. It includes a KPI gap and some UNKNOWN spend on purpose).

The demo also has two deliberate channel endings, declared in its
`dataset.yaml` `notes.warts`: Pinterest stops a few days before the end
(`W_DATA_CHANNEL_ENDS_EARLY`) and TikTok goes dark for the last weeks
(`W_DATA_CHANNEL_WENT_DARK`). Both were paused, not missing rows. In your
own data, declare a pause with `channels.active_from` / `active_to` (dates
the channel was meant to run; leave empty for always-on). The validator
then measures to `active_to` and stays quiet, and errors if spend falls
outside the range. Without a declaration, treat the warning as possibly
missing rows and ask whoever runs the channel. The demo's Pinterest also
pauses for two weeks in the middle of the range (`W_DATA_CHANNEL_GAP`): a
real pause in the simulated world, not missing rows. There is no field to
declare a mid-range pause yet; note it in `context/data-sources.md`.
The demo's TikTok also launched about four months in, undeclared, so it gets
`W_DATA_CHANNEL_STARTS_LATE` too (D652).
A channel that launched inside the range is declared the same way, with
`active_from` (otherwise `W_DATA_CHANNEL_STARTS_LATE` asks whether its rows
are missing). Spend must be in one unit throughout: whole currency, never
cents on some days (`W_DATA_SPEND_SCALE_JUMP` catches a 20x jump or more,
not a 1.5x currency mix).

Ask whoever runs each channel whether the export holds **every ad account**
for it (a second market's account, an agency-run account, one added or
moved partway through), and compare each channel's monthly totals with the
platform's or the invoices. No check can tell a missing account from a real cut:
spend that falls while sales don't looks the same as a cut of a channel that
does little. On simulated brands, the main account missing for the later part of
the history made the channel's return about 1.5x too high (D704, D711).

`--messy` adds harder problems on purpose (`docs/messy-data-dry-run.md`).

## 9. Coming from Sommmelier

A brand that used Sommmelier (one wide weekly CSV: `date`, `geo`,
`population`, `conversions` or `revenue`, `<channel>_spend`,
`<channel>_impressions`, controls) can import it in one step:

```bash
uv run caliper data import-sommmelier data/raw/their_data.csv --out data/brand \
  --brand "Brand" --currency USD --timezone America/New_York --geo-unit country \
  [--calibration data/calibration.json] [--kpi revenue] --json
```

It writes the contract tables and `dataset.yaml`, then validates them. What
it does, each reported as a warning (D648):

- Each weekly row is spread evenly over its seven days (spend, impressions
  and KPI divided by 7, controls repeated). A row's date is taken as the
  week's first day; if the CSV dates weeks by their last day, pass
  `--week-label end`. The weekly model sums the days back into exactly the
  CSV's weeks. Daily tools can't use this data: seven equal days aren't
  daily variation, so geo-test design (`caliper design`), readouts and
  monitoring need real daily data from the platforms.
- `--overwrite` replaces the tables but keeps `experiments.csv`, which is
  dated by hand.
- A blank spend is zero; a blank KPI is unobserved, never zero.
- With `conversions` and revenue, one value per conversion goes into
  `dataset.yaml` (from `revenue_per_conversion` if present, as Sommmelier
  did, else total revenue over total conversions). If it moved a lot over
  time, import with `--kpi revenue` instead.
- `_organic` and `_treatment` columns become controls (no carryover or ROI);
  reach and frequency are dropped; unrecognised columns are listed.
- Brand, currency, timezone and geo unit aren't in Sommmelier's CSV: pass
  them, or they're assumed (`W_IMPORT_ASSUMED`). Ask a person; don't guess.
- Experiments in `calibration.json` come back in `data.experiment_drafts`,
  converted to ROI (revenue per unit of spend) the way Sommmelier did: lift
  x test_conversions / test_spend, times the value per conversion when the
  metric is `incremental_kpi_per_currency`. A `monetary_roi` test on a
  conversions KPI is ambiguous (Sommmelier labelled every test that way when
  the CSV had revenue), so its estimate is left blank with both readings in
  the warning: ask which it was. Caliper uses a test's interval as given;
  Sommmelier widened it a lot, so a test pulls harder here. They are **not
  written**: Sommmelier records have no dates. Ask
  whoever ran each test for its dates and treated geos, fill them in, save
  the rows as `experiments.csv` in the folder and validate again. Never
  invent the dates. Platform conversions and prior beliefs aren't imported;
  note them in `context/` if the team wants them remembered.

Then carry on with `validate-data` and `first-load`, or `caliper report`.
