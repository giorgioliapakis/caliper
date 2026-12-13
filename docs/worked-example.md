# Worked example: a report on a simulated shop

One real run of `caliper report`, read section by section. The brand is simulated, which
has one big advantage for an example: we know the true answer, so at the end we can check
the report against it. Everything quoted below comes from the run's `report.md`; the run
took 6 minutes on a 4-CPU server (2026-11-13 UTC, Caliper at D648).

## The brand

"Northwind Goods", a US direct-to-consumer shop simulated by `caliper-sim`
(`--world us_dtc`): 51 regions (states and DC), revenue as the KPI, one year of daily data
(2025-11-09 to 2026-11-08), about $31m of media a year over four channels:

| Channel | How the brand buys it |
|---|---|
| Meta | steady, the biggest budget |
| Google Search | follows demand: more spend when people are already searching |
| TikTok | launched about eight months before the end of the data, bought in on/off flights; paused for the last 22 days |
| Pinterest | small, on/off flights |

The data has problems put in on purpose: 4% of Meta's spend has no region and a few sales
days are missing in Alaska. Two channels also stop near the end (Pinterest for the last
two days, TikTok for 22), which the simulated brand really did; the data check flags both
in case the rows are late rather than the channel paused.

## The commands

```bash
uv run caliper-sim export --world us_dtc --out data/example/us_dtc --end 2026-11-10 --today 2026-11-11
cp docs/worked-example/intake.yaml data/example/intake.yaml
uv run caliper workspace create example --admin you@example.com     # prints a token once
CALIPER_TODAY=2026-11-11 uv run caliper report data/example/us_dtc -w example --token <token> \
  --intake data/example/intake.yaml --out data/example/report
```

The intake ([`worked-example/intake.yaml`](worked-example/intake.yaml)) is a made-up goal:
every channel should return at least $1.50 of revenue per dollar. For your own brand the
`setup` skill writes it with you. The fixed dates make the run repeatable: on the same machine and version of Caliper the
same commands give the same numbers (another platform may differ in the last digits).

## 1. In short

> - **google_search** returned about 3.14 USD of revenue per USD spent (90% range 0.06 to 5.27); trust grade C; not decision-ready.
> - **meta** returned about 2.13 USD of revenue per USD spent (90% range 0.04 to 3.55); trust grade C; not decision-ready.
> - **pinterest** returned about 1.16 USD of revenue per USD spent (90% range 0.02 to 1.94); trust grade B; not decision-ready.
> - **tiktok** returned about 1.60 USD of revenue per USD spent (90% range 0.03 to 2.64); trust grade B; not decision-ready.
> - Your return target: can't tell yet for google_search, meta, pinterest, tiktok (see Your goals).
> - Budget: Confident re-plan at 80%: keep today's plan. No change pays in the bad case the model finds plausible.

**How to read it.** The middle number ("about 3.14") is the model's best guess; the range
is what you should believe. Every range here runs from nearly zero to well above break-even
(1.0), so the honest answer for every channel is "probably profitable, but the data can't
rule out that it isn't". That is what **not decision-ready** means, and it is the usual
state of a model built from spend and sales alone (see the [scorecard](SCORECARD.md):
ranges are typically about 25x from bottom to top).

The best guesses still carry information: Google Search and Meta look stronger than TikTok
and Pinterest. But no budget move should rest on them yet, and the report doesn't make one.

## 2. What each channel returns

![Return per dollar by channel, with 90% ranges](worked-example/roi.svg)

![Revenue caused by channel, with 90% ranges](worked-example/contribution.svg)

| Channel | ROI | 90% range | Next dollar | 90% range | Revenue caused | Trust |
|---|---|---|---|---|---|---|
| google_search | 3.14 | 0.06 to 5.27 | 2.30 | 0.09 to 3.69 | $31.9m | C |
| meta | 2.13 | 0.04 to 3.55 | 1.41 | 0.05 to 2.26 | $31.2m | C |
| pinterest | 1.16 | 0.02 to 1.94 | 0.74 | 0.03 to 1.22 | $2.1m | B |
| tiktok | 1.60 | 0.03 to 2.64 | 1.19 | 0.04 to 1.89 | $6.4m | B |

- **ROI** is the average return over the year: revenue the channel caused divided by its
  spend.
- **Next dollar** (marginal ROI) is what one more dollar would return now. It is lower
  than the average because every channel saturates: the more you spend, the less each
  extra dollar does. Budget decisions should use this column.
- The ROI ranges are labelled *calibrated*: the model's own range, widened by how much
  Caliper's ranges missed the truth on simulated brands. The model's own ranges were
  narrower, and for three channels they cleared break-even; the report warns about that
  (`W_INTERVAL_OPTIMISTIC`) rather than presenting them as proof.
- The *revenue caused* ranges are the model's own (no calibration exists for them yet),
  marked "likely too narrow". The truth check below shows that warning is deserved.

## 3. How sure, and whether to trust it

The first fit missed a sampler check, so the report refitted once with the next seed and
used the refit, saying so. Then the trust report refitted the model several ways and graded
each channel:

> - google_search (C): its spend moves with demand (r = 0.97), which the model can mistake for its effect and 52% of weeks are too influential for the quick leave-one-out check.
> - meta (C): ... its estimate moves by up to 1.2x across other reasonable model specs.
> - pinterest (B), tiktok (B): ... moves by up to 1.3x / 1.2x across other reasonable model specs.

Google Search's C is the important one: the brand spends more on search when people are
already shopping, so search spend and sales rise together whether or not search causes
the sales. A model can't fully separate those from history alone; a geo test can.

## 4. Your goals

> - google_search: can't tell yet: its 90% range (0.06 to 5.27) spans the target.

Same for every channel: each range spans the $1.50 target. The budget shift was kept inside
the default limits (each channel between 0.5x and 1.5x of today, no more total spend).

## 5. Budget shift

> No change is confident enough to recommend: keep today's plan. No change pays in the bad case the model finds plausible.

The re-plan only moves money if the move still pays when the model's view is pessimistic
(the worst 20% of the scenarios it finds plausible). With ranges this wide, it doesn't, so
the answer is "keep today's plan". That is a safe answer, though not always the best one:
the truth check at the end shows what it left on the table here. Caliper never
changes budgets itself: an agent can write a proposal, and a person approves it.

## 6. What to test next (advice)

> Pausing meta for 4 weeks in 20% of regions has a 50% chance of changing your plan, worth about $593k; it costs about $283k ...
> Doubling google_search for 4 weeks in 30% of regions has a 35% chance of changing your plan ...

These dollar figures are the model's own estimate of what a test is worth, computed from
the same wide ranges. On simulated brands this ranking has not picked a better channel
to test than choosing at random, so the report labels it advice. The useful part is the
shape of the test (which channel, how long, what share of regions); the `design-geo-test`
skill sizes a real one with a power analysis.

## 7. Suggestions

Eight, each with a fixed id, for example `geo_test:meta` ("Run a geo test on meta, then
rerun the report with its readout in the experiments table") and `data:google_search`
("Record how budgets are set"). When you act on one, write it in `context/actions.yaml`
and rerun into the same folder: the next report says which suggestions were resolved and
how each channel's range moved.

## 8. Data notes and reproducing

The report lists every data warning (the missing Alaska days are treated as unknown, not
zero; Meta's unplaced 4% is noted; TikTok's dark weeks are flagged), and every run its
numbers come from. `caliper replay <run_id>` reruns any of them and checks the result is
identical.

## Checking the report against the truth

The simulator knows what each channel really did over the same dates. This is something
you can never do with a real brand, and it is why Caliper is tested on simulated ones.

| Channel | True ROI | Report's guess | Calibrated 90% range | Model's own range | True next dollar | Report's guess (calibrated range) |
|---|---|---|---|---|---|---|
| google_search | 2.60 | 3.14 | 0.06 to 5.27: holds it | 2.69 to 3.66: misses | 1.15 | 2.30 (0.09 to 3.69) |
| meta | 1.80 (1.88*) | 2.13 | 0.04 to 3.55: holds it | 1.85 to 2.44: misses (holds 1.88) | 1.08 | 1.41 (0.05 to 2.26) |
| pinterest | 0.70 | 1.16 | 0.02 to 1.94: holds it | 0.95 to 1.37: misses | 0.26 | 0.74 (0.03 to 1.22) |
| tiktok | 1.10 | 1.60 | 0.03 to 2.64: holds it | 1.46 to 1.75: misses | 0.55 | 1.19 (0.04 to 1.89) |

True values: the simulated world's revenue caused per dollar of spend over the data's
dates, and its next-dollar return for a 1% spend increase. *The model sees only the 96% of
Meta's spend that has a region; on that basis Meta's true ROI is 1.88.

What this shows:

- **The calibrated ranges were honest; the model's own were not.** All eight calibrated
  ranges hold the truth. The model's own ROI ranges, which are what most MMM tools show,
  miss it for three or four channels of four. Its own next-dollar ranges miss it for all
  four (Search 2.00 to 2.60 against a true 1.15; TikTok 1.07 to 1.30, wholly above
  break-even, against a true 0.55). This is why
  the report shows the calibrated ranges and warns (`W_INTERVAL_OPTIMISTIC`) when only the
  model's own range would clear break-even.
- **The best guesses ran high on this brand**, by 1.1x to 1.2x (Meta, depending on the
  basis) to 1.7x (Pinterest), and the next-dollar guesses by up to 2.9x (Pinterest). The
  order was right (Search above Meta above TikTok above Pinterest) but every channel looked
  better than it is. This is one brand, not a measured bias; the [scorecard](SCORECARD.md)
  has the results over hundreds of simulated brands (misses of 3x or more on about one
  channel in five).
- **The revenue-caused ranges, which the report marks as likely too narrow, were too
  narrow**: the true revenue caused (Search $26.6m, Meta $27.6m, TikTok $4.4m, Pinterest
  $1.3m) is below the range for Search, TikTok and Pinterest, and at the bottom edge for
  Meta.
- **Keeping today's plan was safe, not best.** By the truth, TikTok and Pinterest lose
  money on the next dollar (0.55 and 0.26) while Search and Meta about break even (1.15,
  1.08), so moving money out of TikTok and Pinterest, within the 0.5x limit, would have
  paid. The report couldn't see that: its ranges were too wide to say so with confidence,
  and its best guesses put TikTok's next dollar above break-even (1.19). This is the same
  cautious pattern the final exam measured (the re-plan captured about a tenth of the gain
  available, bar R2, failed). A geo test on TikTok or Pinterest is what would have found it.
