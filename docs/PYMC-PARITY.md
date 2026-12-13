# Caliper and PyMC-Marketing: a feature-by-feature review

Queue item 5b (D677). Written 2026-11-17 against PyMC-Marketing **1.4.0** (GitHub
`pymc-labs/pymc-marketing`, commit `ba84f2a2`, 2026-11-16), read from source and the
example notebooks under `docs/source/notebooks/mmm/`, and against Caliper's `master` at
merge `85829fe6`. Nothing here was run. Paths starting with `pymc_marketing/` are in
PyMC-Marketing's repository; all other paths are in this one. "NB" means
`docs/source/notebooks/mmm/` in PyMC-Marketing's repository.

This is a review, not a plan. It builds nothing. The proposals at the end go to the owner
through the inbox.

**In short.** PyMC-Marketing has the larger menu of model features: time-varying effects,
a DAG that picks controls, lift-test and cost-per-target likelihoods, a mediation
framework, a brand-metric VAR, many curve shapes, and an optimiser with risk-adjusted
objectives and arbitrary constraints. Caliper has one model, Meridian's, ported to Rust and
much faster than PyMC-Marketing on our comparison worlds (median 7 s on a laptop
against 245 s on 4 cloud CPUs). Around that model it has a
product layer PyMC-Marketing doesn't have: a data contract, trust grades, ranges calibrated
on simulated brands, geo-test design and readout, and a report. On simulated brands its
channel returns were clearly more accurate than PyMC-Marketing's documented quickstart:
exam H3, Caliper's log error minus PyMC-Marketing's, -0.74 (D664), with the caveat in section 3. Few of PyMC-Marketing's
features would help the north star yet. The ones that would are named in section 4.

## 1. Feature by feature

Each row gives what PyMC-Marketing has, what Caliper has (with evidence), and whether
adopting it is worth it for the north star: "forecast, act, check", and climbing the
evidence ladder.

### 1.1 Time-varying intercept and media effects

- **PyMC-Marketing.** `MMM(time_varying_intercept=..., time_varying_media=...)`
  (`pymc_marketing/mmm/mmm.py:699-716`).
  - The latent process is a Hilbert-space GP passed through a softplus and divided by its
    mean, so it is positive with mean 1 (`pymc_marketing/mmm/hsgp.py:1356-1360`). Defaults:
    Matern 5/2, m=200 (`pymc_marketing/mmm/tvp.py:156-192`).
  - The media effect is the adstocked, saturated media times this multiplier
    (`mmm.py:3115-3140`). With the boolean flag, every channel shares **one** multiplier
    (`mmm.py:3130-3134`). A per-channel one needs a hand-built `HSGPBase` with a channel
    dimension.
  - Notebooks: NB `mmm_tvp_example`, `mmm_time_varying_media_example`.
- **Caliper.**
  - Time-varying baseline: Meridian's knots, a piecewise-linear `mu_t`
    (`engine/core/src/model.rs:494-497`). The product uses one knot per 4 weeks
    (`service/src/caliper/brand_report/spec.py:47`). Denser knots were tried and rejected
    (D383). A knot every 2 weeks failed its dev bar: error 0.487 to 0.521 (D659).
  - Media effects are constant over time: no GP, no splines.
- **Worth adopting?** Partly, as a research arm only.
  - A channel whose return drifts is real: creative wear-out, platform algorithm changes.
    Caliper's answer today is "the average over the window".
  - D640's window-scope calibration assumes a geo test's return held for the whole history.
    The inbox already parks that as unvalidated (2026-11-13).
  - A per-channel multiplier would test that assumption. It would also make "refits a
    month later don't flip" (rung 5) checkable against real drift rather than noise.
  - The cost is identifiability: a shared multiplier mostly re-labels baseline movement.
    Prototype in PyMC first (the standing rule); not before items 7-10.

### 1.2 DAG-based control selection

- **PyMC-Marketing.** `MMM(dag=<DOT>, treatment_nodes, outcome_node)` rewrites the model
  when it is built (`mmm.py:887-918`).
  - It keeps only the user's controls that lie on a back-door path and warns about those it
    drops. It removes yearly seasonality if the DAG doesn't put it on one.
  - The set is the union of back-door-path nodes, not a minimal one
    (`pymc_marketing/mmm/causal.py:1328-1361`), and needs `dowhy`.
  - `causal.py:542` adds an experimental causal-discovery algorithm (TBFPC, which warns that
    it is experimental at `:695`).
  - Notebooks: NB `mmm_causal_identification`, `mmm_causal_reasoning_and_discovery`.
- **Caliper.**
  - Controls are listed by the user. There is no DAG.
  - Confounding is handled by the converge configuration: KPI-scaled regions (D380, D381)
    and the promotion calendar as a control (D382).
  - Demand-following capture channels are a measured, partly fixed bias: brand search
    premium +0.64 at default, about +0.25 with converge (D523, D529). A demand control was
    never built (D676).
- **Worth adopting?** Not as a model rewrite. Possibly as a data check.
  - What the DAG does is drop controls. The common real mistake is the opposite one:
    putting a **mediator** in as a control (branded search clicks, site visits). That
    absorbs the media's effect and biases creation channels down.
  - A plain check would catch it. The intake would ask which controls media can move, and
    validate would warn when a control moves with spend. That is cheaper and fits Caliper's
    "data checks" pillar better than a dowhy dependency.
  - The DAG does nothing for the bias Caliper actually has (capture spend following unseen
    demand). That needs a demand control, not a different adjustment set.

### 1.3 Cost-per-target calibration

- **PyMC-Marketing.** `add_cost_per_target_calibration` (`mmm.py:4935`; implementation
  `pymc_marketing/mmm/lift_test.py:1167-1489`).
  - It is a likelihood on mean spend over mean contribution for the **whole** fitted window
    (`mmm.py:5039-5077`): Normal, Student-t or log-normal.
  - Notebook: NB `mmm_roas_calibration`.
- **Caliper.**
  - None as a model input.
  - The intake's `target_cost_per_kpi` is a goal the report compares each channel's range
    against (meets, misses or spans; D646; `service/src/caliper/brand_report/render.py:251`).
- **Worth adopting?** No.
  - The only cost-per-target a team has for most channels is the ad platform's. Caliper's
    headline is that platforms over-report: the north star's "branded search at $4.10,
    Caliper $1.30".
  - Calibrating to platform CPA would put that bias back into the model. A CPA measured by
    an experiment is already covered by lift-test calibration (1.4), in ROI units.

### 1.4 Lift-test calibration

- **PyMC-Marketing.** `add_lift_test_measurements` (`mmm.py:4684`).
  - Each test row is a likelihood on `saturation(x + Δx) - saturation(x)`: Normal by
    default, Student-t or Gamma optional (`lift_test.py:742-770`).
  - That is the saturation curve at one spend level, without adstock.
  - The test is not tied to its own weeks, unless time-varying media is on (then the
    test's date picks the multiplier, `lift_test.py:940-967`).
  - Log link: `NotImplementedError` (`mmm.py:4815-4820`).
  - Notebooks: NB `mmm_lift_test`, `mmm_geolift_calibration`.
- **Caliper.** A geo test enters as an ROI prior times the test's Gaussian likelihood
  (D258, the product rule; Meridian's replace-the-prior rule is D202).
  - It covers either the test's own days (default) or the whole window (D640,
    `--calibrate-scope window`).
  - The tested channel then gets its own interval correction (D639).
  - Fresh 200-world holdout `hold2`: tested-channel coverage 0.93, interval 0.40x as wide
    as without the test, all five registered criteria passed (D639, `docs/SCORECARD.md`).
  - Caliper also designs and reads the tests itself: TBR, trimmed match, GeoLift ports
    (D90-D99, D430-D439).
- **Worth adopting?** No change. One idea worth parking.
  - Caliper's version is validated end to end on fresh worlds. PyMC-Marketing's is a
    likelihood; no coverage check was found in the source and notebooks read.
  - PyMC-Marketing's form does one thing Caliper's doesn't: a test of a spend **change**
    (Δx at x) informs the curve's slope at that level, which is the marginal return (mROI).
    Caliper's ROI-prior form informs the average return.
  - For "where does the next dollar go", a slope-at-a-level likelihood could help. It
    would need its own pre-registered study. Parked in the inbox, not a queue item.

### 1.5 Funnel and mediation

- **PyMC-Marketing.** A framework rather than a model.
  - `MuEffect` subclasses add terms to the mean (`pymc_marketing/mmm/additive_effect.py:653`).
  - Effects declare a role, `IncrementalitySpec(role="mediator"|"direct")` (`:399`, `:502`;
    `MediatorSpec` marked provisional).
  - `pymc_marketing/mmm/mediation.py` turns the roles into direct and mediated paths for
    `Incrementality` (`pymc_marketing/mmm/incrementality.py:1494`).
  - The funnel models themselves are custom classes in the notebooks (NB
    `mmm_funnel_mueffect`, `_advanced`, `mmm_funnel_from_yml`, `mmm_halo`).
- **Caliper.** Item 5a, research arm only (`bench/funnel/`, D669-D676).
  - A separate spend equation per capture channel, spike-and-slab halos, through-capture
    effects valued with the KPI fit's curve.
  - Holdout: creation-channel error fell (pooled -0.11, 90% interval -0.17 to -0.06) with
    no harm on no-funnel worlds. Capture over-credit is unchanged, so 5a is not passed
    (D676).
  - The owner's decision on a port is pending (inbox 2026-11-17).
- **Worth adopting?** Already taken: the ideas, not the code (D669, D670).
  - The one piece still worth borrowing is the bookkeeping. PyMC-Marketing's `Incrementality`
    reports total, direct and mediated paths explicitly. That answers D676's caveat
    ("contributions no longer add up") if a port happens: report the paths, don't sum
    totals.

### 1.6 Brand-metric VARX

- **PyMC-Marketing.** `VARBaselineEffect` (`pymc_marketing/mmm/var_baseline.py:227`).
  - A Bayesian VAR over the sales baseline and brand metrics, with brand spend as an input,
    fitted jointly with the MMM. Long-run brand ROI comes from its dynamic multiplier.
  - It needs the `impulso` package.
  - Restrictions: no region dimension; no time-varying intercept; identity link only; no
    prediction on new dates; no time-slice CV; can't be an optimiser objective
    (`var_baseline.py:378-457`).
  - Notebooks: NB `mmm_brand_metrics_long_term`, `mmm_var_budget_optimization`.
- **Caliper.** None. One KPI per dataset, and no brand-metric tables in the data contract.
- **Worth adopting?** Not now.
  - Long-term brand effects are a real gap. "How long effects last" is a north-star
    question, and Caliper's answer is adstock up to 8 weeks.
  - But PyMC-Marketing's version is national-only and can't forecast, so it can't do
    "forecast, act, check".
  - The simulator has no brand-equity mechanism to validate against, and validating it on
    real data needs years of brand tracking.
  - Revisit when a real brand with tracking data arrives. Parked in the inbox.

### 1.7 Budget optimisation with constraints

- **PyMC-Marketing.** `BudgetOptimizer` (`pymc_marketing/mmm/budget_optimizer.py:1378`)
  maximises a utility over posterior samples by SLSQP on the model's own graph.
  - Utilities: the mean by default (`:1616`), or risk-adjusted ones: VaR, CVaR, Sharpe,
    RAROC, tail distance and others (`pymc_marketing/mmm/utility.py:99-551`).
  - Constraints: box bounds, the total budget, and **any** custom equality or inequality
    constraint (`pymc_marketing/mmm/constraints.py:26-71`).
  - Multi-period, but with a fixed split of the budget over the periods.
  - No library API for Pareto or multi-objective plans (notebooks only).
- **Caliper.** The confident re-plan (D624; `service/src/caliper/voi/gate.py`).
  - It chooses the plan with the best gain at the posterior's 20th percentile, a
    risk-adjusted objective of the VaR family.
  - It moves only channels the data has informed (posterior log sd at most 0.8 of the
    prior's). Others are held and named in the report.
  - Constraints: total cap, per-channel growth and cut limits, fixed channels (the intake,
    D646).
  - An unconverged fit withholds the plan (D651).
  - Exam attempt 5 (D664): R3 off-simulator passed. R1 and R1g failed on one small brand
    (the gated plan lost 105% of planned spend). R2 failed: the plan captured 0.13 of the
    available gain, lower bound 0.077.
- **Worth adopting?** One small piece.
  - Caliper's objective is already risk-adjusted, and its gate is the part PyMC-Marketing
    lacks. What it lacks is **group constraints**, which real budgets have: "search plus
    affiliate at most X", "brand media at least Y".
  - That is a planner change with no model risk. It belongs after item 5c (the budget
    advice guard), which touches the same code.
  - Gradient optimisation is not needed: Caliper's grid and steepest ascent work on a few
    channels, and a local optimum is not what failed R1 and R2.

### 1.8 Time-slice cross-validation

- **PyMC-Marketing.** `TimeSliceCrossValidator`
  (`pymc_marketing/mmm/time_slice_cross_validation.py:128`).
  - An expanding window with any number of folds, refitting each one.
  - Summaries: CRPS and parameter stability across folds
    (`pymc_marketing/mmm/summary/cv.py:300`, `:376`).
  - Posterior R-squared, RMSE, NRMSE, MAE and MAPE (`pymc_marketing/mmm/evaluation.py:32-151`).
  - Notebooks: NB `mmm_time_slice_cross_validation`, `mmm_evaluation`.
- **Caliper.**
  - Fit metrics in- and out-of-sample (D665).
  - Two 13-week backtest origins in the trust report (D502, D665).
  - Refit stability: the last 8 weeks dropped (D666).
  - Prior sensitivity (D667).
  - The warnings these raise failed 4 of 5 checks on brands built to break them (D668).
    They are being recalibrated as item 5e.
- **Worth adopting?** Yes, as an input to item 5e, which is in the queue anyway.
  - **CRPS** scores the whole predictive range, not just its middle. That makes it a
    better line for "the model's held-out forecast is off" than MAPE on the mean, and it
    matches "forecast, act, check".
  - Parameter stability across several origins is a better refit check than one 8-week
    drop, but each origin is a refit, so it must fit 5e's budget (about 2 sessions, no
    Modal).
  - Both are candidates for 5e's pre-registration. Neither needs anything from
    PyMC-Marketing.

### 1.9 Events

- **PyMC-Marketing.** `MMM.add_events` (`mmm.py:1262`; `pymc_marketing/mmm/events.py:181-215`).
  - Each event window gets a smooth bump: Gaussian, half-Gaussian or asymmetric, with a
    learned width.
- **Caliper.**
  - Holidays and events are ordinary controls (`service/src/caliper/contracts/data.py:125`).
    The Sommmelier import maps `is_holiday` (`service/src/caliper/data/sommmelier.py:61`).
  - Seasonality comes from knots, plus a regional Fourier term from 78 weeks of history
    (D626, D627).
- **Worth adopting?** Low priority.
  - An indicator control does the same job for a weekly model when the event's shape is
    known. A learned width matters mainly for daily models, which Caliper doesn't fit.
  - The north star's "under-forecast the Christmas peak" is a seasonality and forecast
    question for items 8 and 10, not an event-basis one.

### 1.10 Multidimensional models

- **PyMC-Marketing.** `MMM(dims=("geo", ...))` takes any number of dimensions.
  - The default priors are **independent per cell, with no pooling** (`link.py:1020`, e.g.
    the intercept `Normal(0, 2)` per cell), though the class docstring says "partial
    pooling" (`mmm.py:592`).
  - Pooling is built by nesting priors.
  - Panels must be rectangular.
- **Caliper.**
  - Meridian's geo hierarchy: region intercepts, channel effects log-normal around a
    shared mean, pooled control coefficients (`engine/core/src/model.rs:6-16`).
  - Options: centred geo effects (D206), Helmert contrasts (D205).
  - Regions only: no product or brand dimension.
- **Worth adopting?** No.
  - For regional data, Caliper's default pooling is the safer one. With PyMC-Marketing's
    defaults, small regions get their own unpooled channel effects.
  - Other dimensions (product lines, several brands) are real but not asked for by any
    queue item. Parked in the inbox.

### 1.11 Samplers

- **PyMC-Marketing.**
  - MCMC with NUTS from pymc, nutpie, numpyro or blackjax; also MAP, DEMetropolisZ, ADVI
    and full-rank ADVI (`pymc_marketing/model_builder.py:592-1005`). No Pathfinder.
- **Caliper.**
  - NUTS from nuts-rs in Rust, deterministic across thread counts (D122).
  - Product settings: a low-rank mass matrix, target accept 0.9 (D623).
  - Convergence gate: R-hat < 1.01, ESS ≥ 400 and no divergences (D22). One refit on a new
    seed if a fit misses it (D644).
  - Speed: median 7 s against PyMC-Marketing's 245 s on 4 CPUs on the head-to-head worlds
    (`bench/pymc-head-to-head/README.md`); 15 s against Meridian's 461 s on a typical brand
    (`docs/SCORECARD.md`).
  - Convergence failed exam U4: 602 of 760 fits converged (D664).
- **Worth adopting?** No.
  - Approximate fits (ADVI, MAP) would trade calibrated ranges for speed Caliper doesn't
    need.
  - Convergence (U4) is a geometry problem in the model, not a missing sampler.

### 1.12 Curves, priors, likelihoods, scaling

- **PyMC-Marketing.**
  - Adstock: geometric, delayed, binomial, two Weibulls, none
    (`pymc_marketing/mmm/components/adstock.py:426-799`).
  - Saturation: about ten families (`saturation.py:225-769`).
  - Priors: R2D2 (`pymc_marketing/r2d2.py`, not wired into the MMM defaults), plus
    log-normal, Laplace and masked priors (`pymc_marketing/special_priors.py`).
  - Likelihoods: any `Prior` family on the identity link. The log link (multiplicative) is
    marked experimental (`mmm.py:780-786`).
- **Caliper.**
  - Geometric adstock up to 8 lags and Hill saturation with slope 1. Other shapes are
    refused by the Rust engine (`service/src/caliper/engines/caliper_rust.py:107-110`).
  - Meridian ROI priors (default LogNormal(0.2, 0.9)), settable per channel. A low-tail
    prior was not adopted (D625); a media-share prior was harmful (D659).
  - Likelihoods: normal, Poisson and negative binomial (D204).
- **Worth adopting?** One candidate.
  - **Delayed (peaked) adstock** for slow channels (TV, OOH, podcast), whose effect peaks
    after the spend week rather than in it.
  - Geometric decay forces the peak into week 0. That could distort "how long effects
    last" and mROI for exactly the channels with the widest ranges.
  - It is a new effect structure, so the standing rule applies: prototype in PyMC, test on
    dev worlds with planted delays (item 10's "delayed effects" family), then port.
  - The other curve families add choice without evidence. Caliper's ROI-prior
    parameterisation is a large part of why it beat the quickstart (D480, D635).

### 1.13 Other MMM-relevant pieces

- `Incrementality` (`incrementality.py:1494`) and `CounterfactualEvaluator`
  (`pymc_marketing/mmm/counterfactual.py:780`): windowed counterfactuals with carry-in and
  carry-out.
  - Caliper computes the same counterfactuals inside the engine and the re-plan (26-week
    horizon plus an 8-week tail, `service/src/caliper/voi/decision.py`).
  - PyMC-Marketing's `EstimandLabel` (`pymc_marketing/mmm/estimand_label.py:227`) names
    which estimand every number is. That is good practice Caliper's report partly follows:
    ROI, mROI and contribution are labelled, and calibrated ranges say so.
- `SensitivityAnalysis` (`pymc_marketing/mmm/sensitivity_analysis.py:189`): sweeps an
  input. Caliper's budget scenarios (`.agents/skills/budget-scenarios`) do this for spend.
- YAML builders (`pymc_marketing/mmm/builders/`) and MLflow logging
  (`pymc_marketing/mlflow.py`).
  - Caliper's equivalent is the JSON `ModelSpec`, plus a `RunManifest` and replay for every
    run. Replay is stronger than logging: it reruns and compares hashes.
- `PIEModel` (`pymc_marketing/pie/model.py:90`): BART from campaign features to measured
  incrementality. Interesting for a team with many lift tests. Not for Caliper now.
- Fivetran connectors (`pymc_marketing/data/fivetran.py`): Caliper deliberately has none
  (D110).
- An endogenous-spend simulator (`pymc_marketing/mmm/synthetic_data/endogenous_spend.py:144`)
  and `BudgetModelEffect`, a control-function correction for spend that follows demand
  (`pymc_marketing/mmm/budget_model.py:426`).
  - These are the most relevant pieces for Caliper's biggest known bias (D520-D529, D676).
  - The simulator is a candidate outside world generator (rung 1: "worlds from outside
    generators").
  - The control function is a candidate design for the demand control the owner may fund
    (inbox option (b), 2026-11-17).

### 1.14 Modules outside MMM

- **CLV** (BG/NBD, Pareto/NBD, Gamma-Gamma and others): customer lifetime value. It
  doesn't belong in Caliper. It could inform `revenue_per_kpi` for a count KPI, but a team
  can supply that number.
- **Customer choice** (multinomial, nested and mixed logit, BLP, MaxDiff, multivariate
  interrupted time series): product and pricing research. It doesn't belong.
- **Bass diffusion**: forecasting the adoption of a new product. It doesn't belong; at most
  a launch-period control.

## 2. Could Caliper's product layer run on PyMC-Marketing?

**Today, no.** Only `caliper fit --engine pymc-marketing` (on Modal), `runs show
--estimates`, the API's ROI answers and replay work with another engine. Everything else
refuses:

- **The re-plan and test ranking** refuse non-Caliper fits (`E_VOI_ENGINE`,
  `service/src/caliper/voi/service.py:153-159`).
  - They need Meridian-parameterised draws: `roi_m`, `beta_gm`, `alpha_m`, `ec_m`,
    `incremental_outcome` (`service/src/caliper/voi/model.py:93-125`).
  - PyMC-Marketing's parameters are different curves: logistic saturation and a
    channel-scaled beta.
- **The trust report** refuses (`E_TRUST_ENGINE`, `service/src/caliper/trust/service.py:210-216`).
  Its ensemble, backtests and influence checks are refits with the Caliper engine.
- **Calibrated intervals** give any other engine the widest widening
  (`service/src/caliper/interval_calibration.py:433`). Every table was fitted on the Caliper
  engine's intervals.
- **`caliper report`** always fits with Caliper
  (`service/src/caliper/brand_report/pipeline.py:391-405`).
- **The adapter** refuses ROI priors and calibration, count likelihoods, `geo_scale` and
  knots (`adapters/src/caliper_adapters/pymc/__init__.py:31-53`,
  `adapters/src/caliper_adapters/pymc/convert.py:87`, `:124-126`). It runs PyMC-Marketing
  1.2. The bench comparisons ran 1.3.0 through their own wrapper.

**What it would cost** (an estimate from reading the code, not measured):

1. **An engine-neutral response interface** (about 2-3 sessions).
   - Every fit would expose, per posterior draw, a function from a spend plan (per channel,
     region and week) to incremental KPI, carryover included.
   - The planner, scenarios and test advice would call that instead of rebuilding
     Meridian's curves from named parameters.
   - On the PyMC side it is `sample_posterior_predictive` on counterfactual spend, or its
     `Incrementality`. It must run on Modal, and is slower per call than Caliper's
     closed-form curves.
2. **Trust refits through the engine interface** (about 1-2 sessions of code).
   - The trust report runs dozens of refits. A PyMC-Marketing fit took a median 245 s on
     4 Modal CPUs on the head-to-head worlds (Caliper's: 7 s on a laptop, different
     hardware), so a PyMC-backed trust report would be hours of compute per brand
     (an estimate; refits are independent, so run in parallel the wait could be shorter)
     and paid Modal time.
   - That is a real product cost, not a one-off.
3. **Recalibrating intervals per engine** (about 2-3 sessions plus Modal).
   - cover-5 and the tested-channel table were each fitted and then confirmed on fresh
     holdouts (D632, D639). A PyMC engine needs its own dev fit and its own pre-registered
     holdout, or must carry the widest widening and say so.
   - PyMC-Marketing fits were measured at $0.013-0.017 each on Modal (D483, D635), so a
     200-world, three-arm holdout's fits are roughly $10, plus trust refits if the holdout
     includes them.
4. **The exam.** H1-H3 compare engines; a second product engine would need its own exam
   bars (the owner's call).

So, roughly 5-8 sessions of code and studies, plus the exam bars (size unknown) and a
Modal budget the owner would set. All of these are estimates from reading the code.

**What it would gain:**

- Any of section 1's model features would become reachable from the report without a Rust
  port: time-varying media, other curves, events, custom priors.
- Teams already on PyMC-Marketing would be met where they are. That fits "a world-class MMM
  anyone can run and tweak".
- The PyMC prototypes the standing rule asks for (the funnel arm, D670) would get a product
  path for free.

**What it would not gain:** accuracy. On simulated brands, PyMC-Marketing's quickstart was
clearly less accurate (H3 -0.74; ROI about 2.7x high, D635). Most of the difference is likely
model choices (ROI priors, pooling, scaling) rather than the library, but a tuned PyMC
setup was never compared (section 3).

- A PyMC engine that matched Caliper would mostly be Meridian's model rewritten in PyMC.
- Its default configuration would carry no validation until it had its own holdouts.

**Assessment.** Not as a second full product engine now. The cost is real: slower trust
reports, a second set of interval tables, and a second exam. The accuracy evidence favours
the current engine.

The part worth doing is step 1 alone, the engine-neutral response interface:

- It removes the planner's hard dependency on Meridian's parameter names.
- It lets a PyMC prototype (or a future Rust model change) feed the planner and scenarios
  for research.
- Any non-Caliper fit would be labelled "uncalibrated, no trust grade" rather than refused.

The owner decides; it is in the inbox.

## 3. Caveats on the comparison

- The head-to-heads used PyMC-Marketing's **quickstart** configuration on 1.3.0 (D480,
  D635, D664 H3), not a tuned one, and only simulated brands.
  - A practitioner who sets ROI-style priors and geo pooling in PyMC-Marketing would likely
    close much of the gap. That has not been tested.
  - H3 says Caliper beats the documented default, not the library.
- Version 1.4.0 changed defaults since 1.3.0 in places this review didn't diff. The H3
  numbers are 1.3.0's.
- PyMC-Marketing features are described from source and notebooks, not run. Claims about
  what a feature does are as its code reads, not measured.

## 4. Proposals (to the owner, via the inbox; none are queue items)

These are ordered by how much each would help the north star for its cost.

1. **For item 5e (already queued, no new work):** pre-register CRPS on held-out weeks, and
   estimate stability over several origins, as candidate lines (1.8).
2. **Engine-neutral response interface** (section 2, step 1; about 2-3 sessions).
3. **Group budget constraints** in the planner, after 5c (1.7).
4. **Mediator-as-control data check** (1.2): warn when a listed control moves with media
   spend.
5. **Delayed adstock** for slow channels, through the standing rule's PyMC prototype (1.12).
6. **Time-varying media effects** research arm (1.1).
7. **PyMC-Marketing's endogenous-spend simulator** as an outside world generator, and its
   control-function idea for the demand-control arm, if the owner funds that arm (1.13).
8. Parked: slope-at-a-level lift likelihood (1.4), brand VARX (1.6), more dimensions
   (1.10).

Not recommended: cost-per-target calibration (it brings platform bias back in), DAG
rewriting of controls, approximate samplers, more saturation families.
