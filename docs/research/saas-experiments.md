# Why geo tests made SaaS estimates worse

The first atlas found one business model where adding three clean, well-powered geo
tests to the MMM made channel ROI estimates worse: saas, by +40 points of median
channel error against business truth (long-run revenue) and +36 points against the
estimand (the model's own target). For every other model the tests helped or did
nothing. This note explains why, what changed (D234, D235, D240, D241, and the ratio readout,
D276-D280), and what is still open.

Everything below comes from `bench/saas-experiments/analyse.py`:

- `stored` reads the tests the atlas ran (`bench/atlas/tests.parquet`; eval set, clean
  tests, sampled worlds).
- `worlds` regenerates dev worlds and reruns each test's design, simulation and
  readout locally, with no MMM fit.
- `fits` adds small local fits (2 chains x 300 draws).

The fixes were chosen on dev worlds (seeds 0-11), not on the frozen eval set. The
numbers are in `bench/saas-experiments/results.json`. No Modal was used.

## The short answer

The hypothesis was that short tests miss the long-run value a SaaS customer brings
later (cohort revenue, and the signups each customer brings through the loop). That
is **true but small**. It is not why the tests did harm.

**The real cause is that the test readout was biased, and wrong-signed most of the
time.** In saas the formal test design almost never passes its checks (92% of tests
fell back to a simple volume-matched holdout). So the published TBR readout never
ran, and every test was read by classic TBR, a regression of the treated geos' KPI
on the control geos' KPI over the pre-test period.

In saas that regression is distorted by two things together:

1. **Noisy daily counts.** SaaS sells a few dozen subscriptions a day per region, so
   each day's count is mostly noise around its expected value.
2. **A growing business.** The pre-test was the whole history, 1-3 years of growth.

Regressing on a noisy predictor flattens the line, a textbook effect called
regression dilution, or errors in variables. On dev saas worlds, the fitted slope
was 0.45 of the true one (median). Fitted on the noisy reported counts of a
business that has grown, the flattened line then under-predicts the test weeks.
That made it look as if the treated geos gained KPI when their ads went dark.

That gap was about 6% of the treated geos' KPI. The true effect of a channel going
dark was about 2%. So most tests said "the ads hurt": the estimate was negative for
71% of the stored saas tests, against 6% for dtc.

Pooling those negative estimates into the MMM dragged good channels down.

## The evidence

### How much value the test window misses (the hypothesis)

The test window measures what the channel moved during the test. We compared that
with the channel's long-run ROI (business truth).

| | window iROAS / business ROI (median) |
|---|---|
| saas, stored atlas | 0.71 |
| saas, dev worlds | 0.83 |
| plg, dev worlds | 0.59 |
| dtc, stored atlas | 0.94 |
| other models, stored atlas | 0.90-0.98 |

The window does miss value in loop businesses. In saas and plg, it matches the
channel's long-run ROI with the loop turned off, its direct value (ratio 0.99 and
1.01). The gap is the loop.

The gap is 17-29% in saas, so it accounts for a test under-reading by 17-29%. It
cannot account for estimates that came out negative. The gap appears against both
truths, because the estimand counts loop signups that arrive within the history.

### What the readout did

From the stored atlas, clean tests:

| model | formal design passed | estimate / true window effect (median) | wrong sign | interval holds the truth |
|---|---|---|---|---|
| saas | 8% | -3.5 | 71% | 49% |
| b2b | 0% | 0.06 | 49% | 80% |
| dtc | 65% | 0.96 | 6% | 53% |
| marketplace | 70% | 0.99 | 9% | 49% |

b2b has the same problem but did no harm (+2 points). Its tests are so noisy (22%
significant) that pooling gives them almost no weight. Saas tests were noisy too,
but tight enough to move the model, so the bias reached the estimates.

### An A/A test proves it is the readout, not the channel

We read the untreated world, where nothing changed, as if a test had run. The
readout should find about zero.

- **saas.** Classic TBR on the full history found an "effect" of -3.8 times the real
  one (median over dev tests).
- **dtc.** It found -0.01.
- **The same regression on expected counts (no count noise).** The slope was 0.98
  of the true one and the bias 0.35% of KPI, against 6.2% on the reported counts.

Which part of the world causes it? `analyse.py ablations --n 8` reruns the same A/A
readouts (same treated geos and windows, 24 tests a model) on each dev world with
one part switched off. The results are in `results.json` under `ablations`. Median
A/A bias as a share of the treated geos' KPI, classic TBR on the whole history. A
positive bias means a go-dark test would read "the ads hurt".

| world, switched off | saas signed | saas size | plg signed | plg size | dtc size |
|---|---|---|---|---|---|
| nothing (as is) | +6.2% | 6.2% | +4.6% | 5.0% | 0.2% |
| growth (trend and budget growth) | -3.0% | 3.4% | -1.3% | 3.4% | 0.3% |
| word of mouth | +5.6% | 5.6% | +4.1% | 5.1% | 0.2% |
| all media | +6.3% | 6.3% | +4.6% | 5.6% | 0.2% |
| demand noise | +6.3% | 6.3% | +4.4% | 4.7% | 0.2% |
| as is, expected counts | | 0.35% | | 0.76% | 0.2% |

So the bias does not go away without growth. **Count noise sets its size**: on
expected counts it is 0.3-0.8% in every ablation, against 3-6% on the reported
counts. **Growth sets its sign**: with growth the flattened line under-predicts
the test weeks, so tests read "the ads hurt". Without growth the median bias is
smaller and of the other sign, and its size (3.4%) is still well above the 2%
effect a test is trying to see. Word of mouth, media and demand noise barely move
it. These are 8 worlds a model, so differences under about one point are noise.

## What changed

### D234: classic readouts learn from a recent pre-test

Classic TBR and trimmed match now learn from the last three test lengths before the
test (for example 84 days before a 28-day test), not the whole history. The
published TBR still uses its design's window. A shorter pre-test means less
extrapolation through growth.

The pre-test length was chosen on dev worlds. Median A/A bias as a share of treated
KPI:

| pre-test | saas | plg | dtc | b2b |
|---|---|---|---|---|
| 1x test | 3.4% | 3.6% | 1.6% | 7.7% |
| 2x | 2.6% | 4.3% | 0.7% | 7.1% |
| **3x (chosen)** | 3.4% | 4.9% | 0.5% | 8.1% |
| 6x | 3.9% | 5.8% | 0.3% | 7.3% |
| whole history | 6.2% | 5.0% | 0.2% | 10.3% |

On dev saas tests:

- the median readout went from -3.0 to -0.3 of the true effect;
- wrong signs fell from 79% to 54%;
- interval coverage rose from 33% to 54%.

This is a partial fix. Three test lengths is a compromise: dtc, with large counts,
would prefer the whole history, and saas a little less. The bias that remains (2-3%)
is still as large as the effect saas tests are trying to see (2%).

**Short go-dark TBR readouts are still not trustworthy in these worlds.** With the
3x pre-test, the readout's 90% interval holds the true window effect in 54% of dev
saas tests and 22% of dev plg tests (28% before; b2b 79%), against the 90% it
promises. More than half the saas and plg readouts still have the wrong sign (54%
and 56%). Treat a single short go-dark readout in a small-count business as a weak
hint, not a measurement.

### D235: tests are carried to the long run before pooling

To close the loop part of the gap, each test's iROAS is multiplied by a loop
multiplier before it is pooled with the MMM. A brand estimates the viral coefficient
k from its own referral data; the lab gives it k with a 25% error (an assumption,
`LOOP_K_CV`). This is the new `pooled_lr` arm, run on worlds with a loop.

**The multiplier is specific to the test window (D240).** 1 / (1 - k) is the right
factor only for a window that has seen none of the loop. But loop signups that
arrive during the test are already in its readout. With k = 0.7, a 20-day referral
lag and a 56-day test, the window already holds about 48% of the long-run total, and
1 / (1 - k) = 3.33 overstates it by about 60%. The factor used is the long-run total
over what the window already holds, for one day of spend at every day of a window of
the test's length:

    c(L) = L / ((1 - k) W(L)),   W(L) = sum over t < L of x_t,
    x_t = 1 + k sum_{s < t} g(t - s) x_s

where g is the loop's lag distribution: the activation lag up to the referral
stage, then the referral lag (`longrun.loop_kernel`). In that example c = 2.06.
Tests check c against simulator interventions (the long-run total over the
in-window total) within 1.5%, for k of 0.2, 0.5 and 0.7, lags of 20 and 60 days and
tests of 28 and 56 days (`test_longrun.py`).

**The tests share one k (D241).** Every test is carried by the same uncertain k, so
their errors are correlated, not independent. The pooling integrates k out once,
over 64 quantiles of the brand's log-normal estimate, for all tests together. The
Gaussian fallback keeps the shared term as a covariance, the outer product of the
carried readouts times the multiplier's relative SE. The scale-up's go-dark update
does the same.

The brief offered two options. The other one was to calibrate the short-run quantity
and let the model carry the long-run part, which here means scaling the pooled result
by the multiplier. The fits rejected it. The MMM is not a short-run model in these
worlds. Loop signups arrive while spend is running, so the regression already credits
most of them to the channels.

On dev worlds, the MMM's ROI was above business truth (median log ratio +0.22 in
saas, +0.05 in plg), not 1 / (1 - k) below it. Scaling it up again double-counts
the loop.

Median channel ROI error against business truth (lower is better), 12 dev worlds
each, three clean well-powered tests, mean ± Monte Carlo SE:

| arm | saas | plg | dtc |
|---|---|---|---|
| MMM alone | 0.55 ± 0.08 | 0.51 ± 0.05 | 1.07 ± 0.15 |
| pooled, old readout | 0.75 ± 0.12 | 0.55 ± 0.04 | 0.45 ± 0.13 |
| pooled, D234 readout | 0.65 ± 0.10 | 0.56 ± 0.05 | 0.52 ± 0.13 |
| **pooled_lr** (D234 + D235, D240, D241) | **0.57 ± 0.08** | **0.48 ± 0.03** | n/a (no loop) |
| first pooled_lr: 1 / (1 - k), independent tests | 0.61 ± 0.08 | 0.55 ± 0.06 | n/a |
| rejected: MMM x 1 / (1 - k) | 0.76 ± 0.13 | 0.98 ± 0.22 | n/a |
| rejected: pooled x 1 / (1 - k) | 0.76 ± 0.14 | 0.79 ± 0.11 | n/a |

90% interval coverage against business truth:

| model | MMM | old readout | D234 | first pooled_lr | pooled_lr |
|---|---|---|---|---|---|
| saas | 0.95 | 0.75 | 0.78 | 0.80 | 0.76 |
| plg | 0.76 | 0.58 | 0.60 | 0.67 | 0.70 |

On the true window effect of dev tests, times the brand's noisy factor, the median
recovered share of business ROI is:

| | window factor (D240) | 1 / (1 - k) |
|---|---|---|
| saas | 0.89 (p10-p90 0.79-1.05) | 0.91 (0.86-1.08) |
| plg | 0.88 (0.58-1.28) | 0.96 (0.62-1.64) |

On medians the naive factor looks as good or better. That is partly luck: both
sit below 1 on these tests, so overshooting moves the median towards 1. In the
high-k plg worlds the naive factor overshoots, as the intervention tests say it
must (its p90 is 1.64). The window factor is the one that is right by
construction, and it fits better (below). Its shortfall below 1 is not explained
yet. Candidates are the brand's noisy k and the cap on k.

In saas, the harm from tests falls from +20 to +2 points on dev worlds (0.57 against
0.55 for the MMM alone, well within Monte Carlo error). In plg, tests now help a
little (0.48 against 0.51, also within error). Neither is a clear gain. The tests
still see a 2% lift in noisy counts through a readout that is often wrong-signed
(above). Pooling now does little harm because the readouts' intervals are wide and
the shared k widens them further. All coverage stays below the MMM's own. On dev
worlds dtc's gain from tests is a little smaller (within Monte Carlo error) because
its fallback readouts now see less pre-test data.

The eval-set rerun will measure the effect on the frozen worlds. Until then the
atlas README's +40 points stands, as the record of the old readout.

## The ratio readout (D276-D280)

The fixes above stopped tests doing much harm on dev worlds, but the eval rerun (atlas
v2) still found tests made channel ROI worse: plg +18 ± 3 points with `pooled`, +12 ± 2
with `pooled_lr`; saas +5 ± 3 and +2 ± 3. The readouts were still wrong-signed more
often than not, with intervals far too narrow for that.

`caliper.geo` now has a fourth method, `ratio` (`engine/geo/src/ratio.rs`):

- **Counterfactual.** The treated geos' share of the control geos' total over the
  pre-test (the last 3 test lengths), times the control total during the test. There is
  no slope, so there is nothing for noisy counts to flatten.
- **Interval.** The same readout on every earlier window of the test's length, where
  nothing changed. Their relative errors, root mean square around zero, give the scale.
  The windows overlap, so the quantile is Student t with about as many degrees of freedom
  as there are windows that don't overlap. This measures whatever the history shows the
  ratio can't predict: count noise, geo shocks, groups drifting apart.
- **iROAS** divides by the spend change against the spend's own ratio counterfactual,
  not by the spend just before the test (which was 0.80-1.15 of the spend removed).

The lab now reads every test with it first (D277). The choices were made on dev worlds
only (`bench/plg-ratio/study.py`, seeds 0-23 of every business model; `fits.py`, seeds
0-11 for plg and saas and 0-7 for the others).

Interval coverage of the true window effect, all clean dev tests (`study.py`):

| model | old primary | ratio |
|---|---:|---:|
| plg | 0.59 | 0.90 |
| saas | 0.75 | 0.91 |
| b2b | 0.83 | 0.91 |
| qsr | 0.44 | 0.94 |
| mobile_app | 0.61 | 0.89 |
| omnichannel | 0.58 | 0.91 |
| dtc | 0.51 | 0.79 |
| marketplace | 0.56 | 0.83 |

(362-557 tests a model, every clean test of 24 worlds a cell, small and typical.)

Rejected on the same tests: a normal instead of a t quantile (0.86 and 0.88 in plg and
saas), the placebo errors' own 5% and 95% quantiles (0.83, 0.82), an analytic interval
from pre-test residuals (0.87, 0.92; 0.83, 0.88 with a Newey-West correction), a ratio
with a fitted drift (30% wider, no better covered), and other pre-test lengths. Read on
the untreated worlds, the ratio's 90% interval holds zero in 90-94% of tests in every
model. Against the truth it holds less in dtc and marketplace, where intervals are
narrow and the reported KPI is the true one times a tracking factor no readout can see.

With fits (`fits.py`, three clean well-powered tests, change in median channel error
against business truth from no tests):

| | plg `pooled` | plg `pooled_lr` | saas `pooled` | saas `pooled_lr` |
|---|---:|---:|---:|---:|
| dev, old readout | +10.2 ± 5.7 | -0.9 ± 3.8 | +16.6 ± 6.6 | +13.6 ± 5.8 |
| dev, ratio readout | -4.2 ± 4.0 | -3.3 ± 3.5 | +0.5 ± 2.7 | -0.7 ± 2.5 |
| eval, old readout (atlas v2) | +18.1 ± 2.5 | +12.1 ± 2.3 | +4.6 ± 3.2 | +1.6 ± 2.9 |
| eval, ratio readout | +3.9 ± 1.5 | +0.6 ± 1.4 | -1.5 ± 2.3 | -1.8 ± 2.0 |
| eval, paired, ratio - old | -14.2 ± 2.6 | -11.5 ± 2.2 | -6.0 ± 2.6 | -3.4 ± 2.3 |

(Eval: the frozen manifest v4 worlds, measured once, D280. 38 plg worlds, small and
typical; 59 saas worlds, small, typical, hard and large indices 0-9, as in atlas v2. The
no-test fits are identical in both runs, so the rows pair world by world.)

Coverage of well-powered clean tests went from 0.44 to 0.90 in plg and from 0.61 to
0.94 in saas on dev worlds. On the eval worlds, the same tests read both ways: plg 0.44 ±
0.05 to 0.92 ± 0.03 (177 tests, 38 worlds), saas 0.61 ± 0.04 to 0.95 ± 0.02 (336 tests,
59 worlds). Under-powered tests: plg 0.79 to 0.92, saas 0.86 to 0.93. Wrong signs on
well-powered tests: plg 72% to 41%, saas 57% to 33%.

So tests no longer make these brands' channel ROI much worse. One thing remains: in plg,
`pooled` with three clean tests is still +3.9 ± 1.5 points worse than no tests on eval
worlds (it was +18). `pooled_lr`, which credits the long-run value a test window misses,
is at +0.6 ± 1.4. The tests don't make ROI much better either. A big channel going dark moves the treated geos' signups by 1-7%, and
the honest interval is many times wider than that, so pooling gives the tests little
weight. That is the right answer for a short go-dark test in a small-count business.

In the other business models, the ratio readout changed ROI error by amounts within
noise (D277), and held the truth more often everywhere. Those models were measured on dev worlds
only; the eval run covered plg and saas.

## What is still open

**Saas and plg tests are too weak to matter.** Even read without bias, a four- to
eight-week go-dark in a quarter of the regions is mostly noise in these worlds. Longer
tests, bigger holdouts or weekly aggregation would help more than any estimator.

**k is given, not estimated.** The lab hands the brand a noisy k. A real brand
estimates it from referral tracking, which may be biased, not just noisy.

**The scale-up's go-dark approach** now reads its tests with the ratio readout too
(it uses the lab's primary readout). It has not been remeasured.
