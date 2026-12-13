# Open-source measurement building blocks, and what to port to Rust

Researched 2026-10-13. Purpose: map the OSS pieces of a self-hostable
measurement stack (MMM, geo-experiments, forecasting, causal inference,
simulators), check the Rust ecosystem, and decide what Caliper should port.

**How to read this.** Repo stats (stars, last push, licence, language) come from
the GitHub API and PyPI/crates.io on 2026-10-13. "Last push" is any push, bot
commits included. Where I checked the actual last human commit I say so.
**[unverified]** means I could not confirm against a primary source.
**[inferred]** means my own reasoning.

Verdicts:
- **use as-is**: call it (Python sidecar, API, or crate). Don't rewrite.
- **port**: rewrite in Rust, because the thesis needs it inside a loop that
  runs 100–10,000 times per refresh.
- **reference**: read it for method and defaults, and use it as a test oracle.
- **skip**: not needed.

The test for "port" is not "is it slow?". It is "will Caliper call this thousands
of times per refresh (spec ensembles, SBC, backtests, design search, VOI), and
does a Python round-trip or GPU dependency block that?"

---

## 0. TL;DR

- **New since PLAN.md was written:** Google released **Meridian GeoX**
  (`google/meridian-geox`, Apache-2.0, v1.0.0 on 2026-09-01). It is a JAX
  library for TBR analysis, MDE calculation, and stratified-sampling geo design
  with multi-cell support, and it plugs into Meridian 2.x calibration. It
  replaces `matched_markets` as the Google geo-design reference. Port its
  design search, not matched_markets'.
- **Meridian 2.0 (2026-09-02) made JAX the default backend** and added
  calibration from incrementality experiments. 2.1.0 is the current release
  (2026-09-17/25). It is the parity target.
- **LightweightMMM is archived** (read-only on GitHub). Skip it.
- **TimesFM 3.0 weights are non-commercial** (code is still Apache-2.0; weights
  up to 2.5 are Apache-2.0). Amazon **Chronos** (Apache-2.0, 2.3.2, Sep 2026) is
  the commercially safe zero-shot baseline. PyMC-Marketing already has an
  `mmm_chronos` notebook.
- **Rust is ready for the core.** nuts-rs 0.19 (2026-10-02) now has low-rank
  mass matrix adaptation, WALNUTS, MCLMC, wasm32 support and Arrow/Zarr trace
  storage. faer, arrow-rs, PyO3/maturin and wasm-bindgen are mature.
- **Gaps we fill ourselves:** MCMC diagnostics (R-hat, ESS, MCSE), PSIS-LOO and
  stacking, log-density gradients for our distributions, DE/CMA-ES-quality
  optimisers for a Robyn-style search, and all the measurement logic (TBR,
  trimmed match, synthetic control, simulators).
- **Autodiff:** `std::autodiff` (Enzyme) installs with
  `rustup +nightly component add enzyme`, but it is nightly-only, experimental
  and needs `lto = "fat"`. Fine for exploring new model features. Not for the
  shipped engine yet.
- **Biggest prototyping shortcut:** the **BridgeStan** Rust crate (BSD-3) gives
  log density and gradient for any Stan model from Rust. Write the Meridian
  model in Stan once, sample it with nuts-rs through BridgeStan as an exact
  log-density oracle, then replace it with hand-written gradients and check
  them point by point.
- **Simulators are the weak point.** Every OSS MMM simulator is circular to some
  degree (it generates data with the same adstock and saturation forms the model
  fits), and none of them generate spend that follows demand, apart from
  Google's archived AMSS. Caliper needs its own world generator. Build it new in
  Rust rather than porting one (section A7).

---

## Part A: measurement OSS

### A1. Google

| Project | What / method | Lang | Licence | Health (2026-10-13) | Verdict |
|---|---|---|---|---|---|
| **Meridian** (`google/meridian`) | Bayesian geo-hierarchical MMM. Adstock (geometric; binomial/Weibull-style decays exist **[unverified which]**), Hill saturation, ROI/mROI/contribution priors, reach and frequency, organic and non-media treatments, AKS knot selection, budget optimiser. Scenario Planner UI added 2026-02-19 | Python (JAX default since 2.0; TF still supported) | Apache-2.0 | Very active. 1,565★, pushed today, v2.1.0 | **Port the core model** (Phase 0). Parity oracle for ROI, mROI, adstock and posteriors |
| **Meridian GeoX** (`google/meridian-geox`) | Geo-experiment design and analysis. TBR regression, MDE from placebo simulations (`jax.vmap`), A/A filters, R² and slope-similarity filters, stratified sampling with Sobol sequences and greedy per-cell assignment, multi-cell (several treatments, one control), holdback/go-dark/heavy-up | Python (JAX) | Apache-2.0 | New. Created 2026-04-02, v1.0.1 on 2026-09-02, pushed 2026-10-08, 38★ | **Port design search + TBR + MDE.** It replaces matched_markets as the spec. It is already vectorised, so our gain comes from putting it inside VOI loops, not from raw speed |
| **matched_markets** | TBR analysis plus TBR matched-markets design (exhaustive or greedy search) | Python | Apache-2.0 | Maintenance only. Last real commits 2025-03/08 (NumPy alias fixes, Bazel rename). Not on PyPI | **Reference.** Secondary oracle for TBR. Superseded by GeoX **[inferred]** |
| **trimmed_match** | Trimmed-match estimator for paired randomised geo experiments (Chen & Au), plus pair-design utilities | C++ core with Python bindings | Apache-2.0 | Dormant. Last commit 2023-06-01 | **Port** (small, cheap maths). Oracle: its own example data |
| GeoexperimentsResearch | Original R GBR/TBR code | R | Apache-2.0 | Archived (2019) | Skip. Historical reference |
| **CausalImpact** (R) | Bayesian structural time series with spike-and-slab regression on control series | R (depends on `bsts`) | Apache-2.0. **Gotcha:** `bsts` is `LGPL-2.1 \| MIT` (dual) | Light maintenance, pushed 2026-03 | **Reference.** A trust-report cross-check for single-unit interventions |
| tfp-causalimpact | Google's official Python port on TensorFlow Probability | Python | Apache-2.0 | Repo pushed 2026-10, last PyPI 0.2.0 in 2023-05 | Reference |
| tfcausalimpact (WillianFuks) | Community TFP port | Python | Apache-2.0 | Active, 0.0.19 (2026-09) | Use as-is if a Python CausalImpact is needed |
| causal_impact (tcassou), pycausalimpact | Older ports | Python | none / MIT | Dead (2020) | Skip |
| **TimesFM** | Zero-shot decoder-only forecasting foundation model. 3.0 adds native multivariate and covariates (past and future) | Python | Code Apache-2.0. **Weights ≤2.5 Apache-2.0; 3.0 weights `timesfm-non-commercial-license-v1.0`** | Very active, 34k★, v3.0.0 (2026-08-28), PyPI 3.0.2 | **Use as-is (2.5 weights only)**, or Chronos. Never port. Trust-report baseline only |
| LightweightMMM | NumPyro Bayesian MMM | Python | Apache-2.0 | **Archived**. Last PyPI release 2023-05 | Skip. Its adstock/carryover/Hill priors are a useful reference for one more spec family |
| AMSS (`google/amss`) | Aggregate Marketing System Simulator. See A7 | R | Apache-2.0 | Archived (2018) | **Reference** for the simulator design |

### A2. Meta

| Project | What / method | Lang | Licence | Health | Verdict |
|---|---|---|---|---|---|
| **Robyn** | Ridge regression (glmnet) on adstocked, saturated media (geometric or Weibull adstock, Hill), Prophet decomposition for trend/season/holiday. Nevergrad (default `TwoPointsDE`) searches hyperparameters against NRMSE and DECOMP.RSSD (plus MAPE vs lift tests when calibrating). Pareto clustering, budget allocator. Thousands of fits per run | R. A `python/` dir in-repo (`robynpy` 0.3.6, 2025-04) and `meta-robyn-py` 0.1.0 (2026-01) | MIT | Slowing. Last main-branch commit 2025-06-27. Last tagged release v3.12.0 (2024-12). Feature branches still pushed (2026-01) | **Port as a screening stage.** It is the clearest case of "many cheap fits", and ridge is trivially fast in Rust |
| **GeoLift** | Augmented synthetic control (via augsynth) with conformal inference. Market selection runs power simulations over many candidate treatment sets, which is the expensive part | R | MIT | Slow. Last release v2.6.06 (2023-05). 2026 pushes are dependabot | **Port market-selection power simulation + ASCM.** Agreement with TBR is a trust signal |
| **Prophet** | Additive trend + seasonality + holidays, Stan MAP or MCMC | Python/R (Stan) | MIT | Active, 1.5.0 (2026-10-05) | **Use as-is**, or use `augurs-prophet` from Rust (B8) |
| **Kats** | Time-series toolkit: change points (CUSUM, BOCPD), anomalies, forecasting ensembles, feature extraction | Python | MIT | Repo receives syncs (2026-10) but **PyPI last released 0.2.0 in 2022-03**. Hard to install on modern stacks **[unverified, community reports]** | **Reference.** For `what_changed`, use `augurs-changepoint` (Rust) or `changepoint` crate. Don't take a Kats dependency |
| **Ax / BoTorch** | Bayesian optimisation and adaptive experiments | Python (PyTorch) | MIT | Very active (Ax 1.3.1, BoTorch 0.18.1, 2026-06) | **Use as-is** for slow outer loops (budget BO over the posterior, adaptive test sequencing). Rust alternative: `egobox` |
| **Nevergrad** | Gradient-free optimisation portfolio (DE variants, CMA-ES, PSO…) | Python | MIT | Active repo; last PyPI 1.0.12 (2025-04) | **Reference.** Port only the 1–2 algorithms Robyn needs (TwoPointsDE, maybe CMA) |
| **balance** | Survey reweighting (IPW, CBPS, raking, post-stratification) with diagnostics | Python | MIT | Active, 0.23.0 (2026-08) | **Use as-is.** Runs once per survey wave, so no loop pressure |
| siMMMulator | MMM data simulator. See A7 | R | MIT | Last real commit 2023-07 (2026-02 push is not a code change **[inferred]**) | Reference (A7) |
| fbpcf / fbpcs | Private computation (MPC) for private lift / attribution | C++ | MIT | fbpcf active (2025-10); fbpcs archived (2024-11) | Skip. Relevant only if we do clean-room lift |
| ReAgent | RL / contextual bandits platform | Python | BSD **[unverified]** | Pushed 2026-09 | Skip |

Org scan: facebookexperimental has only Robyn and siMMMulator in measurement.
facebookincubator adds GeoLift (CP4M and a Marketing API catalogue are not
measurement). facebookresearch has Kats, Ax, balance, Nevergrad, fbpcf and
research code (CausalRec, CausalMotifs). None of it is a measurement tool we're
missing. The google / google-research org scan was cut short by GitHub
search rate limits. Coverage there comes from targeted lookups, not a full scan.

### A3. Bayesian MMM and samplers (non-Big-Tech)

| Project | What | Lang | Licence | Health | Verdict |
|---|---|---|---|---|---|
| **PyMC-Marketing** | Bayesian MMM (multidimensional/geo, many adstock and saturation families, TVP via HSGP, lift-test calibration via `lift_test.py`, budget optimiser, time-slice CV, sensitivity). Also CLV and choice models | Python (PyMC) | Apache-2.0 | Very active. 1.0.0 (2026-08-07), 1.2.0 (2026-09-29) | **Reference + benchmark** (with nutpie). Its component library sets the spec families for ensembles |
| **nutpie** | Python wrapper of nuts-rs for PyMC and Stan (via BridgeStan). Normalising-flow adaptation **[unverified in current docs]** | Rust + Python | MIT | Active, 0.16.11 | **Benchmark baseline** (PLAN already requires it) |
| **Stan / CmdStan / BridgeStan** | Reference HMC implementation; BridgeStan exposes logp + gradient from C, Python, Julia, R and **Rust** | C++ | BSD-3 | Very active | **Oracle.** Write the Caliper model in Stan once and check logp and gradients against it |
| **ArviZ** (1.x: arviz-base, arviz-stats, arviz-plots) | Diagnostics: rank-normalised R-hat, bulk/tail ESS, MCSE, PSIS-LOO, model comparison/stacking | Python | Apache-2.0 | Very active (arviz 1.3.0, arviz-stats 1.3.3 Sep 2026) | **Port the stats** (R-hat/ESS/LOO), use arviz-stats as the oracle |
| **BlackJAX / NumPyro** | JAX samplers: NUTS, ChEES/MEADS (many-chain adaptation), Pathfinder, SMC, MCLMC | Python (JAX) | Apache-2.0 | Active | **Reference** for algorithms (Pathfinder init, many-short-chains for SBC). Don't port |
| **Uber Orbit** | Bayesian time series (DLT/ETS/LGT, KTR kernel time-varying regression usable as MMM) | Python (CmdStan, Pyro) | Apache-2.0 (GitHub shows NOASSERTION; LICENSE file is Apache-2.0) | Slowing. Last push 2026-05, 1.1.5.1 | **Reference** for time-varying coefficients |
| rustmc (`tbosier/rustmc`) | "Bayesian models in Python, inference in Rust", aimed at small models fitted repeatedly | Rust + Python | MIT | Alpha. 14★, 0.13.0 (2026-09) | Watch. Closest in spirit; not MMM-specific |
| **NextStat** (`NextStat/nextstat.io`) | Rust stats engine: HistFactory, GLM, survival, econometrics (TWFE/staggered DiD, IV, AIPW), NUTS/WALNUTS/MAMS, optional CUDA, WASM playground | Rust (+Py, R) | **AGPL-3.0-or-later or commercial** | 12★, pushed 2026-05, PyPI 0.10.1 (2026-03) | **Don't read the code** (AGPL). Its CmdStan ESS/s benchmarks are a useful pattern. I did not confirm the ads/adstock primitives PLAN.md mentions in the README **[unverified]** |
| Unified-M (`jagguvarma15/Unified-M`) | Python/TypeScript measurement platform; small Rust crate (PyO3) for adstock, saturation and budget optimisation helpers | Python, TS, Rust | MIT | 1★, pushed 2026-09 | Reference only. The Rust part is helpers, not inference |

### A4. Synthetic control, DiD and geo-panel estimators

| Project | Method | Lang | Licence | Health | Verdict |
|---|---|---|---|---|---|
| **augsynth** | Augmented SCM (Ben-Michael, Feller, Rothstein), ridge augmentation, staggered adoption, conformal inference. GeoLift's engine | R | MIT | Active (pushed 2026-09) | **Oracle** for our ASCM port |
| **pysyncon** | Abadie SC, robust SC, augmented SC, penalised SC, placebo tests | Python | MIT | Active, 1.7.0 (2026-09) | **Oracle** (Python side) |
| SparseSC (Microsoft) | Sparse synthetic controls (feature + unit weights) | Python | MIT | Stale (2024-03) | Reference only |
| gsynth | Generalised SC / interactive fixed effects | R | MIT | Active | Reference (factor-model alternative) |
| scpi | SC prediction intervals (Cattaneo et al.) | R/Python/Stata | Custom "SCPI License" **[unverified terms; check before use]** | Active | Reference only until licence is read |
| **CausalPy** (PyMC Labs) | Bayesian quasi-experiments: SC, DiD, ITS, RD, IV | Python (PyMC) | Apache-2.0 | Active, 0.9.0 (2026-07) | **Reference**: the Bayesian SC is a third geo-test reader |
| **panelkit** (`cacoleman16/panelkit`) | Rust from scratch: SC, ASC, SDID, MC-NNM, conformal-pooled SC, Callaway-Sant'Anna, Sun-Abraham, Goodman-Bacon. Deterministic parallel placebo. Claims ~45–70× NumPy single-fit and ~1,400× on full placebo tests | Rust + Python | Apache-2.0 | New (2026-06), 4★ | **Evaluate as a dependency** before writing our own SC. Bus factor of one, so vendor-or-fork risk |
| OpenLift (openlift.cloud) | Bayesian synthetic control geo-lift | ? | MIT per its site | Repo not located **[unverified]** | Watch |

### A5. General causal-ML libraries

| Project | What | Licence | Health | Verdict |
|---|---|---|---|---|
| DoWhy | Identify, estimate, refute; graphical causal models | MIT | Active (0.14, 2025-11; pushed today) | **Reference** for refutation-test ideas (placebo treatment, random common cause), which map onto trust-report checks. Skip as a dependency |
| EconML | DML, DR learners, orthogonal forests (heterogeneous effects) | MIT | Active, 0.17.0 | Skip for now. User-level data, not aggregate MMM |
| CausalML (Uber) | Uplift modelling, meta-learners | Apache-2.0 (NOASSERTION on GitHub; LICENSE is Apache) | Active, 0.18.0 | Skip. Needs user-level randomised data we don't have |

### A6. Other 2025–2026 items worth knowing

- **mmm-eval** (Mutinex, Apache-2.0, 2025-06, pushed 2026-07, 29★):
  evaluation harness for PyMC-Marketing and Meridian. Holdout accuracy, CV,
  refresh stability, perturbation and placebo tests. It is a good external
  definition of a trust report. **Reference.** Consider making Caliper pass its
  tests as a credibility move **[inferred]**.
- **Meridian Scenario Planner** (2026-02-19): no-code budget UI over a fitted
  Meridian model. It doesn't change the model. It shows what a buyer expects
  from the output layer.
- **MSI working paper**, Runge & Pauwels, "Open-Source Media and Marketing Mix
  Modeling: overview, challenges, opportunities" (2026-03-05). A practice
  review of Robyn, Meridian and PyMC-Marketing. Worth reading for the
  positioning section **[not read in full]**.
- **Chronos** (Amazon, Apache-2.0): commercially safe zero-shot forecaster;
  use it where PLAN says TimesFM 3.0.
- Many small 2026 "geo-lift/incrementality" repos (case studies, student
  projects). None are libraries worth depending on.

### A7. MMM synthetic-data simulators (truth-recovery oracles)

These generate data with known ROI, so they are what Caliper's truth-recovery
and SBC checks are scored against. Two things matter: which data-generating
features each supports, and **circularity**. A simulator built on the same
functional forms and priors as the model makes that model look better than it
is. Recovering parameters from data the model itself generated is a software
test, not a validity test.

Feature support (source read for siMMMulator, dammmdatagen, the Meridian notebook and
the PyMC-Marketing notebook; AMSS from its paper and README):

| Feature | siMMMulator | dammmdatagen | Meridian RF sim notebook + `data/test_utils.py` | PyMC-Marketing `mmm_data_generator` | Google AMSS |
|---|---|---|---|---|---|
| Licence / lang / health | MIT, R, dormant since 2023-07 | MIT, R, stale since 2021-12 | Apache-2.0, Python, active | Apache-2.0, Python, active | Apache-2.0, R, archived 2018 |
| Granularity | Daily, national | Daily, national | Weekly, **geo × time**, population | Weekly; geo via multidimensional MMM | Weekly, national **[unverified granularity]** |
| Adstock | Geometric only | Geometric (recursive filter) | Meridian's (geometric) | Any PyMC-Marketing adstock (example: geometric) | Emerges from consumer-state dynamics, not a formula |
| Saturation | Hill, **Robyn's γ-as-quantile-of-range parametrisation** | **tanh** (not Hill) | Meridian's Hill | Any PyMC-Marketing saturation (example: logistic) | Emerges from audience reach and frequency |
| Seasonality / trend | Linear trend + one sinusoid ("temperature") | Weather, events, macro | Time-varying intercept (knots) | Fourier + trend | Seasonal demand |
| Controls | None explicit | **Price, distribution, CPI/CCI/GDP, competitor spend, weather, events** | Controls simulated first and fed into media and sales ("confounders" per notebook) | Optional control columns | Competitors, pricing **[unverified]** |
| Collinear channels | No (independent uniform shares per campaign) | Partial (campaign calendar) **[unverified]** | Shared time component `u_t,m` gives some correlation | **Yes**: LKJ-correlated channel spends with per-channel trends | Yes, through shared targeting |
| Spend follows demand (confounding) | **No** | No **[unverified]** | Only through controls | No | **Yes**: search spend follows query volume, which follows demand |
| Structural breaks | No | Random on/off of effects (`rbinom`) gives null channels, not breaks | No | No (time-varying params possible via TVP) | Possible via scenario changes **[unverified]** |
| Lift-test outputs | No (true ROI table only) | No | No (calibration priors set by hand) | Lift measurements can be added from the true curve via `lift_test` tooling **[unverified as a generator]** | Yes in principle: rerun with media off for ground-truth counterfactuals |
| Reach & frequency | No (impressions/clicks with CPM/CPC noise) | Net spend + impressions | **Yes** (Poisson reach model) | No | Yes |
| **Circularity risk** | **High for Robyn-style models** (same Hill parametrisation, geometric only). Medium for Meridian | **Low–medium**. tanh ≠ Hill, so a good misspecification test for Hill models | **High for Meridian** (same forms, priors-like draws) | **Highest**. Forward-simulates the fitted model itself via `pm.do` | **Lowest**. Mechanistic, not built on the MMM's functional forms |

Takeaways:
- **No OSS simulator covers the features that break MMMs in practice:** spend
  that follows demand (paid search, auto-bidding), collinear always-on channels,
  structural breaks, and lift-test outputs from the same world. Only AMSS
  models demand-following spend, and it is archived R from 2018.
- **Use all of them as an oracle panel, not one.** A Caliper Hill/geometric model
  should look good on Meridian- and PyMC-generated worlds, which only proves the
  code is correct. The interesting score is on dammmdatagen (tanh) and
  AMSS-style worlds, which measure robustness to misspecification.
- **Rust port: build new, don't port.** Generation speed is not the bottleneck.
  1,000 worlds of 3 years × 50 geos × 10 channels take seconds in NumPy
  **[inferred]**. The reasons to build it in Rust are (a) SBC and VOI loops then
  run in one process with no Python boundary, (b) worlds can be shaped from a
  client's own data (their spend calendar, geo sizes, collinearity), and (c) the
  generator and the model share no code, which breaks circularity by
  construction. Design it as composable DGP blocks:
  adstock families {geometric, Weibull CDF/PDF, delayed, none} ×
  saturation {Hill, tanh, logistic, Michaelis–Menten, piecewise-linear} ×
  spend policy {random flights, client's real calendar, demand-following,
  budget-capped auto-bidder} × breaks {level shift, effect decay, channel
  launch} × lift-test generator (run the true counterfactual for a chosen
  design and add noise from the estimator's own sampling distribution).
  Port the siMMMulator and Meridian-notebook generators as *presets*, so
  results can be compared with published examples.
- Guardrail (fits PLAN's self-improvement rules): the frozen eval suite must
  include DGP families **not** in the model's spec space, or the engine loop
  will learn the simulator.

---

## Part B: Rust ecosystem readiness

Stats from crates.io on 2026-10-13 (version, last update, total downloads).

### B1. NUTS / MCMC

| Crate | Version / updated | Licence | Maturity | Notes |
|---|---|---|---|---|
| **nuts-rs** | 0.19.0 / 2026-10-02, 64k dl | MIT | **Production-grade** (it is nutpie's engine). Breaking API changes in most minors | Diagonal and **low-rank** mass matrix adaptation, transformed (external) adaptation hooks, **WALNUTS**, **MCLMC**, soft gradient clipping, sequential and threaded sampling (std threads since 0.19), **wasm32 support**, trace storage to Arrow/Zarr/CSV/ndarray/hashmap. Uses faer and pulp (SIMD). **No R-hat/ESS.** Effectively one core maintainer (Adrian Seyboldt) |
| bridgestan | 2.9.0 / 2026-07 | BSD-3 | Mature | Load a compiled Stan model and get logp + gradient. Needs a C++ toolchain and Stan at build time. **Oracle and prototyping path**, not the shipped engine |
| general-mcmc / mini-mcmc | 0.10 / 0.9 (2026-07/08) | Apache-2.0 | Young (68k / 9k dl) | Burn-based, GPU support, claims some diagnostics **[unverified]**. Reference for many-chain GPU ideas |
| rustmc | (PyPI 0.13) | MIT | Alpha | See A3 |
| owalnuts, bayes-rs, fugue-ppl, ferric, tpt-sci-ppl, stanwasm | ≤0.3 | various | Toy / very new (<2k dl) | Ignore. `stanwasm` (Stan compiled and sampled in browser, 2026-08) is worth a look for the wasm story |
| NextStat | n/a | AGPL | | Don't touch |

### B2. Autodiff

| Option | Status | Fit for Caliper |
|---|---|---|
| **`std::autodiff` (Enzyme)** | Nightly only. `rustup +nightly component add enzyme` on Linux/macOS/Windows (x86_64, aarch64). Needs `-Zautodiff=Enable` and `lto = "fat"`. Still experimental; Rust CI now runs autodiff benchmarks | **Use for exploration builds** (new likelihoods, multi-resolution model). Gate behind a cargo feature. Keep hand-written gradients for release builds until it reaches stable |
| **num-dual** | 0.15.1 / 2026-10, MIT/Apache, 331k dl | Forward mode (dual and hyper-dual numbers), mature (FeOs). Cost is O(params) per gradient, so too slow for a 200–2,000-parameter geo model. **Good for checking gradients and Hessians on small blocks** (adstock, Hill) |
| ad_trait | 0.3.1, MIT/Apache | Forward and reverse mode, generic over f64. Young. Evaluate for reverse mode |
| burn (0.22, MIT/Apache) / candle (0.11, MIT/Apache) | Mature tensor frameworks with autodiff | Per-op graph overhead hurts small scalar-heavy models. Could pay off for large vectorised (hourly, many-geo) likelihoods on GPU. Adds heavy deps and complicates wasm |
| tch (libtorch) / xla | Bindings | Defeats the "single static binary" goal. Skip |
| reverse, autodiff, dfdx, gad | Stale (2021–2023) | Skip |
| finitediff | 0.2.0, 2025-09 | **Use in tests** (gradient checks, as PLAN says) |

**Gap:** there is no mature stable-Rust reverse-mode AD for scalar code.
Plan: hand-written gradients for the core blocks, each checked against
finite differences, num-dual and the BridgeStan Stan twin; Enzyme for
experiments.

### B3. Linear algebra

| Crate | Status | Use |
|---|---|---|
| **faer** 0.24.4 (MIT, 5M dl) | Fast, pure Rust, active. Cholesky, LDLT, QR, SVD, eigen, sparse. Already a nuts-rs dependency | **Primary** for decompositions (ridge solves, Cholesky of mass/cov matrices, SC weight QPs) |
| nalgebra 0.35 (Apache-2.0, 95M dl) | Very mature, best for small fixed-size | Optional |
| ndarray 0.17 (MIT/Apache, 131M dl) | N-d arrays, NumPy interop via `numpy` crate | Data containers at the Python boundary. `faer-ext` bridges to faer |
| ndarray-linalg | LAPACK-backed | Avoid (system BLAS breaks wasm and static builds) |

### B4. Dataframes / Arrow / warehouse

| Crate | Status | Use |
|---|---|---|
| **arrow** 60.0 (Apache-2.0) | Very mature; a new major every few weeks | **Interchange format** (posterior draws, results tables). nuts-rs already writes Arrow |
| polars 0.55 (MIT) | Mature engine, but the Rust API is pre-1.0 with frequent breaks | CSV/Parquet ingestion and reshaping. Pin versions |
| datafusion 55 (Apache-2.0) | Mature SQL engine on Arrow | Only if we need SQL over stored posteriors inside the service |
| duckdb 1.x, adbc_core 0.24, object_store, arrow-flight | Mature | Warehouse-native reads/writes. ADBC drivers cover Snowflake and BigQuery from Arrow **[driver maturity per warehouse unverified]**. `gcp-bigquery-client`, `snowflake-api` are community crates |
| zarrs 0.23 | Active | Chunked posterior storage (nuts-rs supports it) |

### B5. Optimisation (Robyn / Nevergrad port, budget allocation)

| Crate | Status | Gap |
|---|---|---|
| argmin 0.11 (MIT/Apache, 5M dl) | Mature framework: L-BFGS, BFGS, Newton, CG, Nelder–Mead, PSO, simulated annealing, line searches | **No DE, no CMA-ES** |
| cmaes 0.2.2 (MIT/Apache) | Small, last update 2024-12 | Usable; check correctness against `pycma` |
| egobox-ego / egobox-gp (Apache-2.0) | Active (2026-10). Efficient global optimisation (GP-based BO), mixed-integer | **Rust stand-in for Ax/BoTorch** in tight loops |
| differential-evolution | Stale (2016) | Write our own. Nevergrad's `TwoPointsDE` is ~200 lines |
| clarabel 0.11 / osqp 1.0 | Mature conic/QP solvers | Budget allocation with constraints; SC simplex-constrained weights |
| good_lp | Mature | Integer geo-assignment constraints in design search |
| many 2026 "heuropt/fcmaes-core/genoxide" | <2k dl | Don't depend |

**Gap:** a Nevergrad-equivalent DE + CMA-ES with ask/tell, plus
multi-objective Pareto (non-dominated sort, crowding) for Robyn's
NRMSE × DECOMP.RSSD front. All small, but ours to write and validate.

### B6. Statistics / distributions

| Crate | Status | Notes |
|---|---|---|
| statrs 0.19.1 (MIT, 42M dl) | Mature | pdf/cdf/quantiles, ln_gamma, digamma, beta functions |
| rand_distr 0.6 (MIT/Apache) | Mature | Sampling (simulators, SBC) |
| rv 0.20 (MIT, 1.6M dl) | Mature | logpdf + sampling + conjugate updates; handy for priors |
| special, puruspe | Mature | Special functions (incomplete gamma/beta for truncated priors) |
| rustfft 6.4 | Mature | FFT autocorrelation for ESS |

**Gap:** none of these give gradients of log-densities with respect to
parameters. We write them for our ~10 distributions (Normal, HalfNormal,
LogNormal, Beta, Gamma, StudentT, TruncatedNormal, NegBinomial, Poisson) and
test them against num-dual.

### B7. Diagnostics

**Gap: no maintained crate.** `mcmc` 0.1.3 (2020, Gelman–Rubin and ESS) is
stale. We need rank-normalised split R-hat, bulk/tail ESS, MCSE, divergence
and energy (E-BFMI) summaries, **PSIS-LOO (Pareto-k), LOO stacking weights**
and SBC rank statistics. All of these are well specified (Vehtari et al. 2021;
Vehtari, Gelman & Gabry 2017; Yao et al. 2018; Talts et al. 2018). Oracles:
arviz-stats 1.3 and R `posterior` / `loo` / `SBC`.

### B8. Bindings, wasm, time series, serving

| Crate | Status | Notes |
|---|---|---|
| **pyo3** 0.29 + **maturin** 1.15 + `numpy` 0.29 + `pyo3-arrow` 0.19 | Very mature | Python package `caliper`; zero-copy Arrow out |
| extendr / savvy | Mature-ish | R bindings (Robyn/GeoLift users live in R) |
| **wasm-bindgen** 0.2.129, serde-wasm-bindgen | Very mature | nuts-rs supports wasm32 since 0.19. Multi-chain in the browser needs Web Workers or `wasm-bindgen-rayon` (needs COOP/COEP headers). nuts-rs's switch to std threads may need a wasm-specific path **[inferred]** |
| augurs 0.10 (Grafana, MIT/Apache) | Active | **augurs-prophet** (Prophet in Rust, MAP only via wasm-compiled Stan or cmdstan), MSTL, ETS, **augurs-changepoint** (BOCPD), outlier detection. Covers Robyn's Prophet step and Kats-style `what_changed` without Python |
| changepoint 0.15 (MIT) | Active | BOCPD, alternative |
| rmcp 3.5 | Official Rust MCP SDK | The MCP server in PLAN's agent interface |
| rayon 1.12 | Very mature | Spec ensembles and SBC fan-out |

### B9. Existing Rust measurement / causal projects

- **NextStat** (AGPL-3.0 / commercial): broad Rust stats engine with NUTS,
  DiD, IV and WASM. Do not read or copy code. Licence-incompatible with an
  Apache/MIT Caliper.
- **panelkit** (Apache-2.0): Rust SC/ASC/SDID/MC-NNM + staggered DiD with fast
  deterministic placebo inference. The closest thing to our geo-test reader.
  Evaluate first.
- **rustmc** (MIT): small-model Bayesian inference in Rust with Python API.
- **why_rs**, **causal-inference-rs**, **antecedent** (2026, low downloads): DAG
  and identification toolkits. Not relevant to aggregate MMM.
- **Unified-M** (`jagguvarma15/Unified-M`, MIT): Rust helper functions only (adstock, saturation, optimiser) behind a Python platform.
- **`giorgioliapakis/caliper`** is already the only GitHub hit for
  "marketing mix" in Rust.

---

## Part C: recommended port list (ordered)

Order follows dependency and the Phase 0 go/no-go, then whatever unlocks the
"100–10,000 fits" thesis soonest. Effort assumes one experienced Rust dev
**[inferred]**.

| # | Port | Why (thesis link) | Difficulty | Validation oracle |
|---|---|---|---|---|
| 1 | **Diagnostics core**: rank-normalised R-hat, bulk/tail ESS, MCSE, divergences, E-BFMI | Every fit in every loop needs a pass/fail gate. Doing this in Python would defeat the point | **Easy** (1–2 wk) | arviz-stats 1.3 and R `posterior` on the same stored draws (match to ~1e-10). Include adversarial draws (stuck chains, heavy tails) |
| 2 | **Meridian core model**: log density + hand-written gradient (geo hierarchy, geometric adstock as O(T) recursion, Hill, ROI parametrisation, Normal likelihood) on nuts-rs | Phase 0 | **Hard** (4–8 wk) | (a) **Stan twin via BridgeStan**: logp and gradient equal at 10k random points (up to a constant); (b) finite differences + num-dual per block; (c) Meridian 2.1 (JAX) posterior parity for ROI, mROI, decay; (d) truth recovery on worlds from #3 |
| 3 | **World generator** (new, not a port; presets reproduce siMMMulator and the Meridian RF notebook) | SBC, identifiability, VOI and the frozen eval set all need thousands of worlds per client | **Medium** (2–4 wk) | Presets match siMMMulator / Meridian-notebook output distributions with matching seeds or moments; true ROI computed two ways (analytic vs counterfactual rerun) must agree |
| 4 | **PSIS-LOO + stacking weights** | Spec ensembles (50–200 specs) need stacking, not one hand-picked spec | **Medium** (2–3 wk) | arviz-stats `loo`/`compare` and R `loo::loo`, `loo::stacking_weights`. Pareto-k values match |
| 5 | **Meridian GeoX: TBR analysis, MDE, stratified-sampling design search** | VOI-ranked test design calls design scoring thousands of times. Calibration priors feed back into #2 | **Medium** (3–4 wk) | meridian-geox 1.0.1 test fixtures and e2e test (same candidate set gives the same MDE and ranking). matched_markets TBR as a second oracle |
| 6 | **Robyn-style screening**: transforms (geometric + Weibull adstock, Hill), ridge with λ path, DE / CMA-ES search, NRMSE × DECOMP.RSSD Pareto, lift-MAPE calibration | Cheap 10k-fit spec exploration feeding the Bayesian shortlist | **Medium-hard** (4–6 wk) | Robyn 3.12 R on `dt_simulated_weekly`: **for fixed hyperparameters, coefficients/NRMSE/DECOMP.RSSD match exactly** (deterministic). For the search, compare the Pareto front distribution with Nevergrad TwoPointsDE across seeds (statistical, not exact). glmnet for ridge |
| 7 | **Trimmed match estimator** (+ pair design) | Second geo-test reader; cheap | **Easy-medium** (1–2 wk) | google/trimmed_match example data: point estimate, trim rate, CI match |
| 8 | **ASCM + conformal inference + GeoLift market-selection power simulation** (or adopt panelkit) | Independent geo reader whose agreement with TBR is a trust signal. Market selection is the heaviest simulation in the OSS stack | **Hard** (4–6 wk; ~1 wk if panelkit passes the oracle) | augsynth and GeoLift R on `GeoLift_PreTest` / `GeoLift_Test` example data; pysyncon; panelkit cross-check |
| 9 | **SBC + VOI harness** (glue over 2–8) | The thesis itself: trust report and test-by-VOI | **Medium** (3–4 wk) | No external oracle. Score on worlds from #3, including off-model DGPs: SBC rank uniformity, interval coverage, decision regret |

Not on the port list:
- **Use as-is:** Prophet (or augurs-prophet in Rust), Ax/BoTorch (slow
  outer loops; egobox in Rust), balance, Chronos / TimesFM ≤2.5, tfcausalimpact.
- **Reference only:** PyMC-Marketing (spec families, benchmark), nutpie
  (benchmark), Stan (oracle), BlackJAX/NumPyro (Pathfinder, many-chain
  adaptation), Orbit KTR (time-varying effects), CausalPy (Bayesian SC), DoWhy
  (refuters as trust-report checks), mmm-eval (test definitions), AMSS
  (demand-following DGP).
- **Skip:** LightweightMMM (archived), Kats (stale packaging; use augurs),
  EconML/CausalML (user-level data), SparseSC, fbpcs, NextStat (AGPL).

Licence gotchas, all in one place:
- TimesFM 3.0 weights: non-commercial, non-production. Use ≤2.5 or Chronos.
- NextStat: AGPL-3.0 (or commercial). Clean-room only.
- R CausalImpact pulls in `bsts` (LGPL-2.1 | MIT dual). Fine if we take MIT.
- scpi: custom licence, read it before using.
- Several repos show `NOASSERTION` on GitHub (Orbit, CausalML: Apache-2.0;
  EconML: MIT; augsynth, siMMMulator, dammmdatagen, gsynth: "MIT + file
  LICENSE"). The licence files themselves are permissive.
- Everything we plan to port (Meridian, GeoX, matched_markets,
  trimmed_match, Robyn, GeoLift, augsynth) is Apache-2.0 or MIT, so
  derivative Rust code can be Apache-2.0/MIT with attribution and NOTICE files.

---

## Sources

GitHub repos (API metadata, READMEs, source files read on 2026-10-13):
- [google/meridian](https://github.com/google/meridian) · [CHANGELOG](https://github.com/google/meridian/blob/main/CHANGELOG.md) · [RF data simulation notebook](https://github.com/google/meridian/blob/main/demo/RF_Data_Simulation_for_Meridian.ipynb) · [data/test_utils.py](https://github.com/google/meridian/blob/main/meridian/data/test_utils.py)
- [google/meridian-geox](https://github.com/google/meridian-geox) · [Meridian GeoX docs](https://developers.google.com/meridian/geox)
- [google/lightweight_mmm](https://github.com/google/lightweight_mmm) · [google/matched_markets](https://github.com/google/matched_markets) · [google/trimmed_match](https://github.com/google/trimmed_match) · [google/CausalImpact](https://github.com/google/CausalImpact) · [google/tfp-causalimpact](https://github.com/google/tfp-causalimpact) · [WillianFuks/tfcausalimpact](https://github.com/WillianFuks/tfcausalimpact) · [google-research/timesfm](https://github.com/google-research/timesfm) · [google/amss](https://github.com/google/amss) · [google/GeoexperimentsResearch](https://github.com/google/GeoexperimentsResearch)
- [facebookexperimental/Robyn](https://github.com/facebookexperimental/Robyn) · [facebookincubator/GeoLift](https://github.com/facebookincubator/GeoLift) · [facebook/prophet](https://github.com/facebook/prophet) · [facebookresearch/Kats](https://github.com/facebookresearch/Kats) · [facebook/Ax](https://github.com/facebook/Ax) · [meta-pytorch/botorch](https://github.com/meta-pytorch/botorch) · [facebookresearch/balance](https://github.com/facebookresearch/balance) · [facebookresearch/nevergrad](https://github.com/facebookresearch/nevergrad) · [facebookexperimental/siMMMulator](https://github.com/facebookexperimental/siMMMulator) · [facebookresearch/fbpcf](https://github.com/facebookresearch/fbpcf)
- [pymc-labs/pymc-marketing](https://github.com/pymc-labs/pymc-marketing) · [mmm_data_generator notebook](https://github.com/pymc-labs/pymc-marketing/blob/main/docs/source/notebooks/mmm/mmm_data_generator.ipynb) · [pymc-labs/CausalPy](https://github.com/pymc-labs/CausalPy) · [pymc-devs/nutpie](https://github.com/pymc-devs/nutpie) · [pymc-devs/nuts-rs](https://github.com/pymc-devs/nuts-rs) · [nuts-rs CHANGELOG](https://github.com/pymc-devs/nuts-rs/blob/main/CHANGELOG.md)
- [uber/orbit](https://github.com/uber/orbit) · [uber/causalml](https://github.com/uber/causalml) · [py-why/dowhy](https://github.com/py-why/dowhy) · [py-why/EconML](https://github.com/py-why/EconML)
- [sdfordham/pysyncon](https://github.com/sdfordham/pysyncon) · [microsoft/SparseSC](https://github.com/microsoft/SparseSC) · [ebenmichael/augsynth](https://github.com/ebenmichael/augsynth) · [xuyiqing/gsynth](https://github.com/xuyiqing/gsynth) · [nppackages/scpi](https://github.com/nppackages/scpi) · [cacoleman16/panelkit](https://github.com/cacoleman16/panelkit)
- [stan-dev/stan](https://github.com/stan-dev/stan) · [stan-dev/cmdstan](https://github.com/stan-dev/cmdstan) · [roualdes/bridgestan](https://github.com/roualdes/bridgestan) · [arviz-devs/arviz](https://github.com/arviz-devs/arviz) · [blackjax-devs/blackjax](https://github.com/blackjax-devs/blackjax) · [pyro-ppl/numpyro](https://github.com/pyro-ppl/numpyro) · [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
- [DoktorMike/dammmdatagen](https://github.com/DoktorMike/dammmdatagen) · [mutinex/mmm-eval](https://github.com/mutinex/mmm-eval)
- [NextStat/nextstat.io](https://github.com/NextStat/nextstat.io) · [tbosier/rustmc](https://github.com/tbosier/rustmc) · [grafana/augurs](https://github.com/grafana/augurs) (augurs-prophet README)

Package registries: [crates.io API](https://crates.io/) for all crate versions,
licences and download counts in Part B; [PyPI JSON API](https://pypi.org/) for
Python package versions and release dates (google-meridian, pymc-marketing,
timesfm, kats, nextstat, meta-robyn-py, robynpy, etc.).

Web:
- [TimesFM 3.0 non-commercial weights (Pillitteri)](https://pasqualepillitteri.it/en/news/13739/google-timesfm-3-forecasting-model-non-commercial); TimesFM PyPI/README licence notice
- [rustc-dev-guide: autodiff installation](https://rust.googlesource.com/rustc-dev-guide/+show/refs/heads/main/src/autodiff/installation.md)
- [Google Scenario Planner launch (PPC Land)](https://ppc.land/googles-meridian-gets-a-scenario-planner-to-close-the-mmm-usability-gap/) · [MediaPost](https://www.mediapost.com/publications/article/412918/google-adds-no-code-tool-to-its-marketing-mix-mode.html)
- [bsts on CRAN (licence)](https://cran.r-project.org/web/packages/bsts/index.html)
- [NextStat on PyPI](https://pypistats.org/packages/nextstat) · [rustmc on PyPI](https://pypi.org/project/rustmc/)
- [MSI working paper: Open-Source Media and Marketing Mix Modeling (Runge & Pauwels, 2026)](https://www.msi.org/working-paper/open-source-media-and-marketing-mix-modeling-overview-challenges-opportunities/)
- [OpenLift](https://openlift.cloud/) · [SlateGitOrg/geolift](https://github.com/SlateGitOrg/geolift)
- Zhang & Vaver (2017), [Introduction to the Aggregate Marketing System Simulator](https://research.google.com/pubs/pub45996.html)
