# Messy-data dry run

What happens when the one-command report (`caliper report`) gets the kind of data a growth
team's first export actually looks like. Autopilot queue item 4; decisions in D650.

## The messy dataset

`caliper-sim export --world us_dtc --messy` writes the simulated demo brand (Northwind
Goods, 51 US regions, a year of daily data, four channels) with five problems put in on
purpose. Every one is listed with its dates in `dataset.yaml`'s notes.

| Problem | What was done | What it really was |
|---|---|---|
| A channel turned off | Meta paused in every region for 5 weeks (2026-01-16 to 2026-02-19) | A real pause: sales lose Meta's effect for those weeks |
| A tracking break | Reported revenue 25% lower from 2026-06-26 | A checkout tag that stopped firing on some orders; real revenue unchanged |
| A spend export gap | Google Search's rows missing for 9 days (2026-04-14 to 04-22) | It ran; the rows never arrived, so the data says zero spend |
| KPI gaps | Six regions send no revenue for 10 days | Tracking gaps, correctly left out (the contract's rule) |
| Control outliers | `price_index` (about 1.0) sent as a percentage (about 100) on 8 region-days | Two pricing feeds stacked |

## What Caliper noticed

| Problem | Before this work | Now |
|---|---|---|
| Channel turned off | nothing | `W_DATA_CHANNEL_GAP`: "meta spends on almost every day but has no spend on 2026-01-16 to 2026-02-19 (35 days)": paused, or missing rows? |
| Spend export gap | nothing | `W_DATA_CHANNEL_GAP` for google_search, 9 days |
| Control outliers | nothing | `W_DATA_CONTROL_OUTLIER`: 8 values far from price_index's usual level, with examples |
| KPI gaps | `W_DATA_KPI_UNOBSERVED` | unchanged |
| Tracking break | nothing | **still nothing** (see below) |
| Spend in the wrong unit on some days (added later, D652) | nothing | `W_DATA_SPEND_SCALE_JUMP`: the days, and how many times the usual level (~100x for cents) |
| A channel whose spend starts weeks in (D652) | nothing | `W_DATA_CHANNEL_STARTS_LATE`: launched then (declare `active_from`), or rows missing? |
| The same day twice | `E_DATA_DUPLICATE_KEY` (an error) | unchanged |

A paused channel and missing rows look exactly the same in the data, so the gap warning
is a question for a person, not a verdict. On clean simulated brands it comes up for about
one channel in five, almost always a real pause the simulator made.

The tracking break gets past the new level-shift check (`W_DATA_KPI_LEVEL_SHIFT`). The
check looks for the whole KPI stepping 20% or more on one day and staying there, with
the level flat on both sides and no matching change in spend. Here the break lands
during a seasonal rise and a 19% rise in spend, so the data shows -18% rather than -25%,
and the level after the break keeps drifting. We did not lower the bar to catch our own
planted problem. On 64 fresh simulated brands
it raised a false alarm on 2 of 27 brands with no break and found the break in 9 of 14
brands with a break of 20% or more (both inside the bars set before the run, D650).
Counting brands whose only breaks are tiny (under 10%) as break-free too, it raised false
alarms on 5 of 39 (13%). The
data-preparation guide now asks directly: "did anything change how the KPI is counted?"
If something did, add a step control (0 before the day, 1 from it).

## What the report did, step by step

Every report used the same goal (a return of at least 1.50 per dollar). Truth is the
simulated world's revenue caused per dollar over the same dates. "As reported" counts
revenue after the tracking break at the 75% the data shows.

| Channel | True ROI (as reported) | Messy data | Outliers fixed | + step control | + spend rows re-pulled |
|---|---|---|---|---|---|
| google_search | 2.60 (2.33) | 3.82 (0.54 to 8.84) | 5.29 (0.11 to 8.83) | 1.21 (0.02 to **2.02**) | **2.66** (0.06 to 4.62) |
| meta | 1.79 (1.58) | 1.56 (0.03 to 2.61) | 1.63 (0.03 to 2.70) | 2.06 (0.04 to 3.39) | 2.08 (0.04 to 3.42) |
| pinterest | 0.70 (0.60) | 1.90 (0.04 to 3.15) | 1.80 (0.04 to 2.99) | 1.98 (0.04 to 3.29) | **1.10** (0.02 to 1.84) |
| tiktok | 1.10 (1.00) | 2.58 (0.05 to 4.26) | 2.68 (0.06 to 4.42) | 1.67 (0.03 to 2.76) | **1.46** (0.03 to 2.42) |
| Fit converged? | | **no** (R-hat 1.75, twice) | no, narrowly (one tail ESS 349 < 400) | yes | yes |
| Budget shift | | TikTok x1.5, Meta x0.84, Pinterest x0.71, flagged "don't act" | similar, flagged "don't act" | keep today's plan | keep today's plan |

Best guess, then the 90% calibrated range. One run per column: one brand, read as seen.

- **Control outliers stopped the fit converging.** With 8 bad values out of about 18,600,
  the sampler failed badly (R-hat 1.75), on price_index's own parameters first, and the
  report's automatic refit with the next seed failed too. The report's first suggestion was "refit
  with more draws", which can't fix bad data. It now says to fix the control first when
  the data has outliers and the fit didn't converge (`fix_data:W_DATA_CONTROL_OUTLIER:<control>`).
  With the outliers fixed, every R-hat passed. One tail check missed narrowly, the case
  where more draws is the right advice.
- **Missing spend rows bias that channel down, and the range can miss.** With the step
  control in place but Google Search's 9 missing days still read as zero spend, its best
  guess fell to 1.21 and its range topped out at 2.02, below the truth (2.60, or 2.33 as
  reported). Re-pulling the rows brought it back to 2.66. The range is calibrated on
  clean data and doesn't cover this. Only a person who answers the gap warning can.
- **With every fix, the best guesses moved toward the truth on all four channels.** As in
  the clean worked example, they still run high for the two money-losing channels
  (Pinterest 1.10 against 0.70; TikTok 1.46 against 1.10). Every range still crosses
  break-even, so the report keeps today's plan and points at geo tests.
- **The unconverged reports printed a budget shift**, under a "don't act" banner.
  It scaled TikTok up 1.5x, but TikTok's next dollar truly returns 0.55. The test
  advice also gave dollar values. Since D651 an unconverged report shows neither: the
  budget section says no shift is offered until the model converges, the test section
  gives no ranking, and the geo-test suggestions still name the channels from their
  ranges. Re-rendering this run's recorded report with the new code shows exactly that;
  the run itself still replays as recorded (report version 4).

## Reproduce

```bash
uv run caliper-sim export --world us_dtc --messy --out data/messy/us_dtc --end 2026-11-12 --today 2026-11-13
CALIPER_TODAY=2026-11-13 uv run caliper data validate data/messy/us_dtc --json
CALIPER_TODAY=2026-11-13 uv run caliper report data/messy/us_dtc -w <workspace> --token <token> \
  --intake docs/worked-example/intake.yaml --out data/messy/report
uv run python bench/messy/truth.py                       # the truth columns
uv run python bench/messy/false_alarms.py --first-seed 100 --seeds 8 --no-presets --out bench/messy/fresh.json
```

The fixed versions were made by hand from the messy folder: outliers divided by 100; a
`tracking_v2` control, 0 before 2026-06-26 and 1 from it, for every region and day; and
`media_daily` replaced with the same world's export before the rows were dropped. Fits
ran on the VPS (4 CPUs), about 10 minutes per report.
