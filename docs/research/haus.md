# Haus (haus.io): research brief

Researched 2026-10-13. Purpose: decide whether an open-source, self-hostable,
agent-first alternative to Haus is buildable, and where Caliper would fit.

**How to read this.** Facts carry a date and a source. Statements tagged
**[unverified]** come from aggregators, competitors or AI-written review sites,
or I could not confirm them against a primary source. **[inferred]** means my own
reasoning, not something anyone published. Haus publishes almost no technical
documentation. Most of the methodology section is pieced together from blog
posts, so it describes what Haus says it does, not what its code does.

---

## 0. TL;DR

- Haus sells **geo-experiments as a managed service with software attached**.
  A geo-experiment means switching ads off (or up) in some regions and comparing
  sales against regions where nothing changed. Since 2024 it has added a daily
  attribution layer, an MMM built around experiment results (Oct 2025), and an
  AI agent called Architect (Sep 2026).
- The statistics are mostly **known, published methods**: synthetic control,
  placebo tests, power analysis, Bayesian MMM with experiment calibration. The
  proprietary parts are the *engineering around them*: automated model selection
  across thousands of placebo runs, commuting-zone geo units, "posterior
  matching" to pin the MMM to experiments, and time-varying effectiveness.
- The real moat is **not the maths**. It is (a) a library of roughly 4,000
  experiments a year across hundreds of brands, used for benchmarks and to
  estimate untested channels; (b) the people: PhD economists, measurement
  strategists, and Susan Athey as scientific advisor, which gives finance teams
  a reason to trust the results; (c) API plumbing that launches geo holdouts
  directly in Meta, Google and other ad platforms; (d) a brand that has become
  close to the default name for "incrementality" in US DTC.
- Price: about **$130k–$170k/year** median contract (Vendr, small sample),
  quote-only, annual. A large share of that pays for people.

---

## 1. Company

### Founding and leadership
| Item | Detail | Source / date |
|---|---|---|
| Founded | 2021, San Francisco. Offices in NYC and Seattle | Haus press page (2026) |
| Founder & CEO | **Zach Epstein**. 7 years at Google as data scientist and product manager, leading "advanced analytics, experimentation, and marketing science use cases." TechCrunch (Aug 2023) says he led marketing measurement initiatives for large Google advertisers. A CommerceNext speaker bio says he helped Netflix build causal measurement infrastructure and "facilitated $3B+ in marketing experiments" at Google | haus.io/people/zach-epstein; TechCrunch 2023-08-03; CommerceNext |
| Other founders | None named publicly. Epstein appears as sole founder | haus.io/about |
| Chief Marketing & Strategy Officer | **Olivia Kory**. Previously at Netflix (helped run global marketing experiments), Quibi, Sonos and AppsFlyer; earlier at Starcom and TubeMogul. Hosts the *Open Haus* podcast | yespress.io profile; haus.io/about |
| Chief Scientist | **Joe Wyer**, PhD (Oregon), ex-Amazon (regional testing, Prime Video decision science) | haus.io/science |
| Science team (selected) | Philip Erickson (Principal Economist, PhD Iowa, ex-Amazon); Vanja Dukic (Prof. of Applied Math, CU Boulder); Omri Perez (ex-Amazon MTA); Ittai Shacham (Staff Applied Scientist, econometrics PhD Tilburg, ex-Meta causal tooling); Chuan Goh (Economist) | haus.io/science; blog bylines |
| Scientific advisor | **Susan Athey** (Stanford GSB, Clark Medal winner, former Microsoft consulting chief economist). Joined **2025-10-06**. She co-authored *Synthetic Difference-in-Differences*, one of the main methods in this field | Haus blog 2025-10-06 |
| CTO | **Shiva Nagabushanaswamy**, appointed 2026. 20+ years at Microsoft, Netflix, Uber and The Trade Desk | Haus press page; haus.io/people |
| Other execs | Gillian Heltai (COO), Josh Brown (CFO), Greg Dale (VP Product) | haus.io/about; Open Haus ep. 21 |

Much of the team comes from **Amazon's and Google's internal measurement
groups**. That shapes the method: geo-experiments first, observational models
second.

### Funding
| Round | Date | Amount | Investors | Source |
|---|---|---|---|---|
| Seed / pre-A | before Aug 2023 | ~$7M implied | TechCrunch said "$24M total" at the Series A | TechCrunch 2023-08-03 |
| Series A | 2023-08-03 | $17M | Lead Insight Partners; Baseline Ventures, Haystack, Upside Partnership, Octave, Mantis VC | Haus blog; TechCrunch |
| Series B ("additional financing") | 2024-07-30 | $20M | Lead **01 Advisors** (David Fischer, ex-Facebook CRO; Dick Costolo and Adam Bain, ex-Twitter); Rahul Mehta (DST Global), Gokul Rajaram, Insight Partners, Baseline, Haystack, Octave, Mantis | Haus blog; PR Newswire; MoFo |
| Possible extension | 2025-04-07 | **[unverified]** Tracxn lists a $9.7M "Series B" tranche. Another aggregator reports an $18.3M Series B in April 2025 | Tracxn; search snippets |

- **Confirmed public total: about $44M** ($7M + $17M + $20M). Aggregators give
  **$55.3M** (Tracxn) and **$62.3M** (fastaijobs) **[unverified]**, which
  suggests an undisclosed 2025 tranche. No valuation is public.
- No Series C announced as of 2026-10-13.

### Headcount
- 24 employees in Aug 2023, with plans for ~35 by end of 2023 (TechCrunch).
- "51–200 employees" and **16 open roles** as of 2026-10-09 (fastaijobs). One
  aggregator says 180 in 2026 **[unverified]**. Revelio and GetLatka profiles
  describe a different company (wrong CEO, wrong HQ). Ignore them, including
  GetLatka's "$36.6M ARR" estimate.
- Open roles skew to Staff ML Engineers, MMM Specialists and Measurement
  Strategy Managers. The service-delivery headcount is still growing.

### Customers and segment
- **Logos on haus.io (2026):** Intuit, Oura, AG1, FanDuel, Fox One,
  SharkNinja, Mejuri, Whoop, Dyson, Wayfair, Ruggable, Dr. Squatch, Sonos, Buck
  Mason, BetMGM, Caraway, Grüns, Grubhub. Case studies also cover StockX, OluKai,
  Jones Road Beauty, Newton Baby, Pernod Ricard, ThredUp, TextNow, Ritual,
  HexClad, Javy, Ridge, Skylight and others. Meta appears on the partners-page
  logo wall.
- ~25 brands in Aug 2023 (TechCrunch). Now "hundreds of brands": the July 2025
  Meta report covers "hundreds of brands".
- **Scale claims (2026):** 4,000+ experiments a year; $30B+ annual ad spend
  "optimized/analyzed"; $1T+ combined customer revenue.
- **Segment:** started with US DTC and Shopify brands with meaningful paid
  social and search budgets. It is now pushing upmarket into omnichannel
  enterprise (retail, CPG, betting, streaming, film studios). It runs an agency
  partner program (Tinuiti named; certification launched Oct 2025) and appears
  in Forrester's Marketing Measurement & Optimization landscape (Sep 2026).

---

## 2. Product surface, feature by feature

Four products as of Oct 2026: **Incrementality Experiments**, **Causal
Attribution**, **Causal MMM**, **Architect**. Plus ColdStart, Incrementality
Index and Haus MCP.

### 2.1 Incrementality Experiments (the core)
**What it is in plain terms.** Pick some regions and turn ads off (or up)
there. Build a "fake twin" of those regions out of a weighted blend of the
other regions. Compare real sales with the twin's sales. The gap is the lift
the ads caused.

Test types (haus.io/experiments; blog):
- **GeoLift** (Haus's name for its main test; it is *not* Meta's open-source
  GeoLift package). Haus assigns regions to test and control by **random
  stratified sampling**: shuffle, but make sure each group gets a fair mix of
  big and small regions. It uses the whole country (all 210 US DMAs), not a
  few hand-picked markets. Example splits in its docs: 80/20, 50/50, and small
  5–10% holdouts for demand-capture channels.
- **Fixed Geo Tests**: you choose the regions (billboards, OOH, retail
  activations, radio, direct mail, events), and Haus builds a synthetic control
  from lookalike regions. Launched as a named product (blog: "Haus launches
  Fixed Geo Tests").
- **Time Tests**: for things you can't split by region (sponsorships, national
  linear TV, Super Bowl ads, influencer drops, product launches). Haus builds a
  "high-precision daily forecast" of what would have happened, then compares.
- **Holdout / go-dark tests**: does this channel work at all?
- **Scale / spend-level tests**: run a channel at different spend levels (e.g.
  Jones Road tested Demand Gen at $7k/day and $10k/day) to trace the
  diminishing-returns curve. These feed Causal MMM.
- **Multi-cell tests**: more than one treatment arm, e.g. top-of-funnel vs
  bottom-of-funnel creative (the Javy case). Stated in use cases. How many cells
  are supported is not documented.
- **ColdStart** (2026; blog 2026-08-07): a normal GeoLift needs **at least 9
  months of history** for the KPI. ColdStart borrows history from a
  "comparable KPI" (e.g. a previous product launch, or another market) that
  moves like the new one, runs placebo tests on it to size the test, then
  measures the real KPI once live. Built originally for film studios, where
  every movie is a new KPI.
- **Geo units:** DMAs, postal codes, NUTS2 (EU regions), and proprietary
  **Haus Commuting Zones**. These are built from open GPS mobility data so
  people don't commute between test and control zones and see ads they were
  "held out" from. Supported in MX, CA, GB, AU, FR, DE, BR, IT. Haus claims
  **up to 50% smaller standard errors** with them (blog, July 2025). Geofences
  are also offered.
- **Test design and power analysis**: before onboarding, Haus runs a
  **feasibility study**: can this brand's data detect a lift of the size that
  matters? It targets ≥80% power ("80 out of 100 tests will detect a real
  effect"). Typical durations from its own data: branded search 2–3 weeks;
  Meta conversion 3–4 weeks (avg 18.6 active days + 8.8-day post-treatment
  window); upper-funnel Meta ~34 days; YouTube 5–6 weeks; CTV 4–6+ weeks.
- **Post-treatment window (PTW)**: the test keeps measuring after ads switch
  back on, to catch delayed sales. Haus reports that about **25% of
  upper-funnel lift arrives after the campaign ends** (+26% on Meta, +68% on
  TikTok).
- **Launch mechanics**: Haus can launch and manage geo holdouts **directly in
  ad platforms via API** (Meta, Google, TikTok, YouTube, CTV partners such as
  MNTN), so teams don't set up geo-targeting by hand. Architect later reuses
  this write-access to push budget changes.
- **KPIs measured**: Shopify DTC sales, Amazon (including **zip-level Amazon
  Vendor Central** data), retail/offline sales (CPG via Crisp), app
  installs/activations, custom business metrics, secondary metrics such as
  predicted LTV and new customers. Omnichannel "halo" (e.g. 32% of Meta's
  impact for omnichannel brands showed up outside DTC) is a headline selling
  point.
- **Channels**: anything you can switch on or off by geography. Meta, Google
  (Search, PMax, Demand Gen, YouTube), TikTok, AppLovin, Pinterest, Snap, CTV/OTT,
  linear TV, OOH, direct mail, podcasts, influencers, affiliates.
- **Readouts**: lift %, incremental ROAS (iROAS), cost per incremental
  acquisition (CPIA), an "incrementality factor" (incremental conversions ÷
  platform-reported conversions), and **credible intervals**, a Bayesian-style
  range for where the true effect probably sits. Haus argues against
  significant/not-significant verdicts and wants decisions made on how much of
  the interval clears your target ROAS ("statistical significance is costing
  you money").
- **AI summaries / conversational AI for experiments**: Sellforte's
  comparison scored Haus top for experiment recommendations, including
  "AI-generated summaries and conversational AI for experiments" (2026).

### 2.2 Causal Attribution (announced July 2024; relaunched July 2026)
- A **daily, ad-level** performance view. It takes platform or pixel
  attribution, which is biased because platforms "grade their own homework",
  and multiplies it by **incrementality factors** from your experiments. The
  factors are adjusted for seasonality and spend-level changes.
- Uses a **Haus pixel** for raw click/view data (blog 2026-07-29).
- For channels you haven't tested, it uses the **Incrementality Index**: a
  "privacy-safe" collection of thousands of experiments across Haus customers
  that gives a prior estimate. This is where the data network effect shows up.
- Outputs: incrementality-calibrated ROAS, CPA, AOV, orders, revenue by
  channel, campaign and ad, alongside first-click, last-click and linear views.
- **Included by default with Haus experiments** as of 2026.

### 2.3 Causal MMM (open beta 2025-10-16)
- Closed beta from Feb 2025 with design partners. Open beta **2025-10-16**.
- **Weekly refresh.** Covers omnichannel down to product line. Factors in
  pricing, promotions, launches, holidays and organic activity.
- Experiments **anchor** the response curves (see §3.3). The model **suggests
  the next experiment to run** and flags when a result has gone stale.
- Scenario planning and budget recommendations; Architect sits on top.
- "Direct access to your model": Haus pitches transparency against black-box
  MMM vendors.
- Onboarding described as "weeks not months" **[unverified; review aggregator]**.
- Gated to the **Plus and Enterprise** tiers, with a named MMM Specialist.
- Cited results: OluKai "20% CAC reduction" after a channel reallocation;
  StockX "228% above iROAS profitability benchmark"; Jones Road Beauty found
  branded search ($3k/day) wasn't incremental (AdExchanger 2026-04-01).

### 2.4 Architect (debuted May 2026 at Growth Lab NY; GA in Causal MMM 2026-09-21)
- "The causal marketing agent." It recommends **a single next best action**,
  e.g. move X from search to awareness, broken down to the campaigns and ad
  sets where the move makes most sense. It shows the evidence behind each
  recommendation, sizes it by confidence, and lets you set how aggressive to be.
- **Human approves, then Architect pushes changes to ad platforms via API.**
  It then measures the outcome, so "the more it acts, the more it learns."
  Haus mentions audit trails, spending limits and validation rules as guardrails.
- Framed as **Signal** (experiments + MMM + attribution + surveys) →
  **Context** (goals, promos, seasonality, management preferences) →
  **Action**. Haus describes planning, execution and reporting agents.
- Covers predictive planning, promotional strategy and seasonality.
- Pilot claim: **10.5% pooled lift** across budget recommendations (PR
  Newswire 2026-09-21). How this was measured is not described.
- Free to existing Causal MMM customers. SharkNinja quoted.
- Haus's pitch: an LLM given raw attribution "wanted to pour budget into PMax
  because it showed 19x ROAS". The causal data is what makes the agent safe to
  use.
- LLM vendor, architecture and evaluation method are **not disclosed**.

### 2.5 Haus MCP (announced 2026, Open Haus ep. 21)
- Haus says an MCP server can "make experiment, MMM, Causal Attribution, KPI,
  and spend data available to a brand's preferred LLM tools" (haus.io article
  "What is agentic media buying"). No public docs, tool list or availability
  details found. Competitor **Measured launched an MCP server on 2026-05-28**
  with ~20 task-focused tools backed by 30k+ tests.

### 2.6 Data in, data out
- **Ingestion** (from job posts, 2026): "ingestion from dozens of ad-network
  APIs, customer warehouses, and partner tools; normalization and validation
  layers; orchestration… feeding BigQuery." Sources named: Shopify, Amazon
  Seller/Vendor Central, Snowflake, S3, BigQuery, with Fivetran/Airbyte
  experience. Data warehouse support is a **Core-tier** feature, so the entry
  tier is Shopify/Amazon-native.
- **Stack** (job posts): Python, SQL, dbt, BigQuery, Databricks,
  Dagster/Airflow/Temporal, GCP + AWS, Terraform, React.
- **Security**: SOC 2 Type 2, ISO 27001:2022. Google Cloud listed as
  subprocessor (trust.haus.io).
- **Public API / developer docs**: none found. The help centre is behind the
  login. Outputs are delivered through the web app plus strategist readouts.

### 2.7 Packaging (haus.io/pricing, 2026)
| Tier | For | Adds |
|---|---|---|
| **Basics** | Self-starter DTC on Shopify/Amazon | Self-serve experiments, US-only geo tests on major platforms, onboarding, support |
| **Core** | Mid-size, multi-platform | Custom metrics, international, **dedicated Measurement Strategist**, Data Science team access, warehouse support, Partner Benefits |
| **Plus** | Cross-channel | Hard channels (TV, OOH, podcasts, influencers), frequent readouts, **Causal MMM + scenario planning, MMM Specialist** |
| **Enterprise** | Multi-brand/region | Portfolio testing, advanced design, **embedded strategist, dedicated data scientist**, R&D access |

---

## 3. Methodology

### 3.1 Geo-experiment analysis: synthetic control, chosen automatically
- **Synthetic control** (Abadie et al.): build a fake twin of the test regions
  out of a weighted mix of control regions ("Seattle ≈ 60% San Francisco + 30%
  Denver + 10% San Diego"). Haus contrasts this with **matched-market tests**
  (pick one similar city as the control) and claims **4× more precision** in
  internal simulations (blog 2025-01-28, Chuan Goh). Example: same +5% lift,
  matched-market interval −3% to +13% vs Haus +3% to +7%.
- **An ensemble of models, picked by placebo tests.** Haus fits many candidate
  models with different assumptions. It tests each on a **placebo period**
  (historical data where nothing changed, so true lift is zero) and weights or
  selects the models that predict best there. Internal names (blog
  2026-02-24): **"Stone Turner"** runs a grid of configurations on each
  dataset, scores each with a **Model Reliability Index (MRI)**, and picks the
  winner. **"The Gauntlet"** is a registry of real, anonymised customer
  datasets that every model upgrade must beat, with plain
  difference-in-differences as the baseline. The stated principle: judge a
  model "by how well it predicts the unknown", not by how well it fits history.
- They run **hundreds to thousands of pre-launch placebo tests** per KPI to
  measure natural noise, then size the test (blog 2026-01-08).
- **Outliers**: automated anomaly handling, reporting both winsorised (extreme
  values capped) and non-winsorised results.
- **Inference**: they report **credible intervals** (80% example), which
  suggests a Bayesian or bootstrap-style posterior. Job posts mention
  "bootstrapping, statistical tests" in their statistical libraries. The exact
  estimator (classic SC, augmented SC, synthetic DiD, Bayesian structural time
  series, or a mix) is **not published**. With Athey advising and the
  ensemble-plus-placebo framing, **[inferred]** it is likely a family of
  SC/SDID/regression-style estimators chosen per dataset.
- **Small geo counts**: handled by (1) using every available region rather
  than a sample; (2) synthetic control weighting; (3) finer units such as
  postal codes and commuting zones outside the US, where countries have few
  big regions; (4) stratified randomisation; (5) feasibility/power checks that
  can say "don't run this test". Haus criticises vendors who get tight
  intervals by **cherry-picking a few markets with unusually good statistical
  twins**, because those results don't generalise (blog 2026-07-23). That is
  aimed at Measured-style "small cell" designs. Measured in turn says it needs
  under 10% of the country vs Haus's ~33% **[competitor claim]**.
- **Published research**: no peer-reviewed papers or whitepapers found from
  Haus. Methodology is shown through blog posts, simulations (e.g. the 36M-run
  "Fast, Confident, and Wrong" study) and gated reports (Causal MMM Experiment
  Anchoring Report).

### 3.2 Causal Attribution
Plain version: platform-reported conversions × experiment-derived
incrementality factor, adjusted for seasonality and spend level, filled from an
industry benchmark (Incrementality Index) where you haven't tested. The idea
is well established. The value is in having enough experiments for the
benchmark, and keeping the factors current.

### 3.3 Causal MMM: experiments as anchors, not suggestions
Background for non-specialists: an MMM looks at years of weekly spend and sales
and tries to work out how much each channel contributed. The problem is that
channels tend to rise and fall together (Black Friday lifts everything), so
the model can't tell which one did the work. This is "multicollinearity" or an
"identification" problem. Several different splits of credit explain the same
sales equally well.

What Haus says it does differently (blogs by Phil Erickson 2025-11-11 and Ittai
Shacham 2026-10-01):
1. **Standard approach** (Google Meridian, PyMC-Marketing, Robyn calibration):
   turn an experiment into a *prior*, a starting belief, then let historical
   data update it. Haus's critique: if the history pulls hard enough, the final
   answer can **drift away from the experiment**.
2. **Haus "posterior matching"**: fit the model, then **check the fitted
   response curves against each experiment at the spend level where it was
   run**. If they disagree, update and refit. Agreement with experiments is an
   explicit fitting objective. Experiments are **weighted by precision**:
   noisy tests count less. The model is not forced through every point
   estimate. Described as "a proprietary algorithm that extends the standard
   Bayesian approach."
3. **Spend level matters**: two tests at $20k and $60k trace the *shape* of the
   diminishing-returns curve, not just an average ROI.
4. **Time-varying effectiveness**: a test in a quiet month and one in peak
   season can both be right. Haus rescales experiments to a common timing
   basis. Worked example: a $35k test measured 0.91 iROAS when effectiveness
   was 65% of reference, which implies 1.40 iROAS on the common basis.
5. **Validation by leave-one-experiment-out**: hide one experiment, fit, and
   check whether the model predicts its lift. In their simulation (3 channels,
   9 experiments, 520 days), experiments slightly *worsened* fit to total sales
   but substantially improved prediction of unseen experiments. Haus says
   holding out a few weeks of sales is not a causal test; holding out an
   experiment is.
6. Illustrative gain in their report: on a $25M/quarter, 3-channel plan,
   +$2.3M (3%) incremental sales from experiment-informed curves, +$3.8M (5%)
   with timing (simulated, not a customer result).
7. The model recommends **which experiment to run next**, where uncertainty is
   highest. This closes the loop with the experiments product.

**[inferred]** Technically, this is close to a Bayesian MMM with a likelihood
term on experiment lift at the tested spend and date (as Meridian, PyMC-Marketing
"lift test calibration" and Recast already allow), plus time-varying
effectiveness and leave-one-out validation. The difference is mostly about
weighting and fitting objective, not a new kind of model. It is a real and
sensible improvement, but it is replicable in open source.

### 3.4 Incrementality Index and Architect
- Index: pooled estimates across customers' experiments, used as priors for
  untested channels. Stanford's Brett Gordon (an Open Haus guest) has published
  research on predicting incrementality from past experiments. That is the
  academic basis for this kind of pooling.
- Architect: an optimiser over Causal MMM response curves, plus an LLM layer
  for context and explanation, plus write-access to ad platforms. Haus doesn't
  say which LLM it uses.

---

## 4. Pricing, contracts, onboarding, services

- **Public pricing: none.** Four tiers, all "Get a demo" (haus.io/pricing,
  2026).
- **Reported contract values** (Vendr, small sample of ~3 purchases):
  **median ~$132k–$150k/year, range ~$132k–$170k**. Annual, Net 30, custom
  order form, upgrades only (no downgrades). Vendr's "redline threshold
  estimate": ~$100k. **[treat as indicative only]**. Enterprise deals with
  embedded data scientists are likely well above this **[inferred]**.
- **Hidden cost**: the **holdout itself**. Pausing ads in 20–50% of the country
  for 3–6 weeks loses sales. Haus calls this the price of learning. Smaller
  brands can find it decisive. One third-party guide says adoption is in single
  digits below $5M revenue, where the holdout costs more than the decision is
  worth **[unverified]**.
- **Onboarding**: data connection plus a feasibility study before the first
  test. WorkMagic (competitor) claims "onboarding + lift testing + first
  insight can take up to two months" **[competitor claim]**. Reasonable given 3–6
  week tests. Haus customer quotes: Caraway "first-month insights paid for the
  annual contract"; Newton Baby ">10x ROI within two months".
- **Services share**: large. From Core upward every tier includes named people
  (Measurement Strategist, Data Science access, MMM Specialist, embedded
  strategist, dedicated data scientist). Haus hires these roles continually
  (Measurement Strategy Manager, MMM Specialist ×3 in Oct 2026). **[inferred]**
  For mid-market and enterprise accounts, much of the value comes from a person
  who designs the testing roadmap, sanity-checks results and presents them to
  the CFO. The software does the analysis, but trust is built in meetings.
  Haus's science-team posts stress the reverse trend: "hundreds of causal
  models a week, almost entirely without human intervention." The analysis is
  automated; the advice is not.

---

## 5. The moat: what is hard to copy vs. what is open-source maths

### Commodity (open source or textbook, a strong team can rebuild it)
| Component | Open-source equivalents |
|---|---|
| Synthetic control / SDID / augmented SC | `pysyncon`, `synthdid` (R), `augsynth` (R), `mlsynth`, CausalPy, `CausalImpact` / BSTS |
| Geo test design, power analysis, MDE | Meta **GeoLift** (R), Google `matched_markets` / TBR, Trimmed Match, `GeoLift` market selection |
| Placebo-based model selection | Standard practice: rolling-origin backtests over pre-period |
| Bayesian MMM with adstock + saturation | Google **Meridian**, **PyMC-Marketing**, Meta **Robyn**, Uber Orbit, **Caliper** (this repo) |
| Experiment calibration of MMM | Meridian ROI priors from experiments; PyMC-Marketing lift-test likelihood; Robyn calibration |
| "Anchor" not "prior" | A lift-test likelihood term with precision weighting and time-varying effectiveness. Novel as a product feature, not as maths |
| Budget optimiser over response curves | In Meridian, PyMC-Marketing, Robyn |
| Incrementality-factor attribution | Arithmetic once you have the factors |
| Commuting zones | Built from open mobility data (Haus says so). Census commuting zones exist in the US |

### Hard to copy (the real moat)
1. **Cross-customer experiment library (data network effect).** ~4,000
   experiments a year since 2024, across hundreds of brands and every major
   channel. It powers the Incrementality Index (priors for untested channels),
   benchmark reports (Meta: 640 tests; YouTube: 190; TikTok, Cyber Week),
   ColdStart's comparable-KPI library, Architect's "library of real-world
   global data", and The Gauntlet (real datasets to regression-test model
   changes). **A self-hosted single-tenant tool starts with zero of this.**
   This is the strongest moat and the one an open-source project most needs a
   plan for (opt-in anonymised result sharing, or seeded public benchmarks).
2. **Trust and brand.** Finance teams accept a Haus result because it is
   *Haus's* result: third-party, PhD-backed, Athey-advised, with logos like
   Intuit and Dyson. This is the main reason to buy a "third-party
   incrementality partner" at all, which Haus itself says in its blog.
   Self-hosted tools face a "who checks the checker" problem when the marketer
   who wants budget is the one running the test.
3. **People in the loop.** Strategists who build the test roadmap, stop bad
   tests, interpret messy results and present to executives. At $130k+/yr this
   is a large part of what customers pay for.
4. **Ad-platform write integrations.** Launching geo holdouts and pushing budget
   changes via Meta, Google, TikTok, Amazon and CTV APIs, kept working as those
   APIs change. Laborious, unglamorous plumbing that is now reused for
   Architect's actions.
5. **Data onboarding.** Dozens of connectors normalised into geo-by-day KPI
   tables (Shopify orders to DMA/zip, Amazon Vendor Central zip data, retail
   POS via Crisp). Unexciting work, but a large part of time-to-value.
6. **Accumulated statistical tuning.** The Stone Turner grid, MRI scoring and
   Gauntlet regression suite took years of real data to tune. The methods are
   public; the tuned defaults and failure-mode knowledge are not.
7. **Distribution.** Podcast, Growth Labs, agency certification, Forrester
   placement, "Laws of Incrementality" content. A content engine built over years.

### Where an open-source, agent-first alternative could compete **[inferred]**
- **Price and segment**: brands under ~$150k/yr budgets for measurement, which
  Haus's sales-led model under-serves, and agencies running many clients.
- **Transparency**: open code and reproducible readouts answer "who checks the
  checker" differently: anyone can audit the method. Haus's model is opaque
  ("proprietary algorithm").
- **Agent-first**: Haus bolted MCP and Architect onto a SaaS and services
  business. An open tool built around an agent from day one (design test →
  check feasibility → schedule holdout → read → update MMM → propose next test)
  could replace some of the strategist's routine work. It cannot replace the
  executive trust.
- **Speed of MMM refits**: Haus refreshes weekly. Caliper's thesis (much faster
  fits) makes leave-one-experiment-out validation, refitting with experiment
  anchors, and "which test next" searches cheap. These are exactly the loops
  Haus markets as differentiators.
- **Gaps an alternative must fill**: benchmark priors (no network effect on day
  one), ad-platform write integrations, geo-level sales data plumbing, and some
  form of trusted review (e.g. certified partner analysts, or pre-registered
  test plans).

---

## 6. Criticisms and limitations

From reviews, competitors and Haus's own disclosures:
- **Opaque, high pricing.** Quote-only, feature-gated tiers, ~$130k+/yr
  (Vendr; rfp.wiki; airframe.ai). Pricing and total-cost-of-ownership are the
  lowest-scored areas on aggregated review sites **[aggregator, low confidence]**.
- **Thin verified reviews.** Gartner Peer Insights 4.3/5 on only ~6 reviews. No
  meaningful G2/Capterra presence (rfp.wiki, airframe.ai, 2026).
- **Slow by design.** Each causal read needs a 2–6+ week test plus
  post-treatment window. "Up to two months" to first insight (WorkMagic claim).
  Buyers compare this unfavourably with always-on dashboards.
- **Holdout opportunity cost.** Pausing ads in large portions of the country.
  Measured claims Haus needs ~33% of the country vs Measured's <10%
  **[competitor claim]**. Haus counters that small cells give false precision.
- **Coverage gaps**: only channels you've tested are measured causally.
  Everything inside a tested channel gets the same incrementality factor; no
  creative-level measurement; weak cross-channel interaction effects. No native
  MTA (it relies on platform attribution); no P&L or profit view (WorkMagic
  claims, pre-2026; partly answered by the Causal Attribution pixel and
  Incrementality Index).
- **Not every test detects a lift.** WorkMagic says 70% of Haus tests reach
  significant lift vs its claimed 98% **[competitor claim; Haus argues
  significance is the wrong bar]**. Haus's own data: 65% "win rate" for 7-week
  tests vs 44% under 4 weeks.
- **Self-graded evidence.** Precision claims (4×, 50% smaller SEs, 10.5% pooled
  lift, MMM gains) come from internal simulations or pilots. Nothing is
  peer-reviewed. Methodology is proprietary.
- **Breadth vs depth**: reviewers call it stronger for strategic alignment than
  for hands-on daily execution. Governance and permission controls also score
  lower **[aggregator]**.
- **Small-market limits**: geo tests struggle in countries with few regions;
  Haus Commuting Zones are its answer outside the US. International testing is
  Core tier and above only.

---

## 7. Open questions worth a sales call or customer interview
- Real price bands by tier, and whether Basics is a true self-serve price.
- Exact geo estimator(s) and how credible intervals are computed.
- Haus MCP: tools exposed, read-only vs write, GA status.
- How the Incrementality Index pools data across customers, and the opt-out terms.
- What share of contract value customers attribute to strategists vs software.

---

## Sources

Haus primary
- https://www.haus.io/
- https://www.haus.io/about
- https://www.haus.io/press
- https://www.haus.io/pricing
- https://www.haus.io/science
- https://www.haus.io/faqs
- https://www.haus.io/partners
- https://www.haus.io/agencies
- https://www.haus.io/support
- https://trust.haus.io/
- https://haus.io/experiments
- https://haus.io/causal-attribution
- https://haus.io/causal-mmm
- https://www.haus.io/people/zach-epstein
- https://haus.io/people/shiva-nagabushanaswamy
- https://www.haus.io/blog/17m-series-a-led-by-insight-partners
- https://www.haus.io/blog/haus-announces-20m-raise-led-by-01-advisors
- https://haus.io/blog/introducing-causal-mmm
- https://www.haus.io/blog/a-first-look-at-causal-mmm
- https://www.haus.io/blog/getting-started-with-causal-mmm
- https://www.haus.io/blog/matched-market-tests-dont-cut-it-why-haus-uses-synthetic-control-in-incrementality-experiments
- https://www.haus.io/blog/causal-intelligence-explained-how-ai-powers-incrementality-testing-at-haus
- https://www.haus.io/blog/how-haus-scales-causal-marketing-measurement-without-human-bias
- https://www.haus.io/blog/run-cleaner-more-accurate-holdout-tests-with-haus-commuting-zones
- https://www.haus.io/blog/fast-confident-and-wrong-the-risk-of-noisy-incrementality-tests
- https://www.haus.io/article/fast-confident-wrong-how-the-model-works
- https://www.haus.io/blog/statistical-significance-is-costing-you-money
- https://www.haus.io/article/statistical-significance-is-bad-actually
- https://www.haus.io/blog/geo-experiments-the-fundamentals
- https://www.haus.io/blog/how-long-should-you-run-an-incrementality-test-for
- https://www.haus.io/article/how-to-plan-an-incrementality-test
- https://www.haus.io/blog/beyond-the-buzzwords-why-transparency-matters-in-incrementality-testing
- https://haus.io/blog/measuring-impact-from-day-one-how-to-measure-incrementality-without-historical-data
- https://www.haus.io/blog/geo-level-data-now-available-for-amazon-vendor-central-brands
- https://www.haus.io/blog/introducing-causal-attribution-your-new-daily-incrementality-solution
- https://www.haus.io/blog/why-identification-matters-changing-how-we-think-about-mmm
- https://www.haus.io/blog/marketing-mix-modeling-why-experiments-must-anchor-mmm
- https://haus.io/blog/trust-in-trust-out-why-an-mmm-built-on-experiments-yields-more-accurate-results
- https://haus.io/blog/whats-the-difference-between-test-calibrated-mmm-and-causal-mmm
- https://www.haus.io/blog/should-i-build-my-own-mmm-software
- https://www.haus.io/blog/the-meta-report-lessons-from-640-haus-incrementality-experiments
- https://www.haus.io/blog/world-renowned-economist-susan-athey-joins-haus-as-scientific-advisor
- https://www.haus.io/blog/can-an-ai-agent-make-budget-decisions-youd-bet-your-business-on
- https://www.haus.io/blog/no-more-fighting-complexity-with-complexity-why-haus-built-architect
- https://haus.io/article/what-is-agentic-incrementality-testing
- https://www.haus.io/article/what-is-agentic-media-buying
- https://haus.io/article/what-should-you-expect-from-agentic-marketing
- https://haus.io/article/what-incrementality-benchmarks-exist
- https://haus.io/open-haus/the-modern-marketing-os-live-with-zach-olivia-and-greg

Press and funding
- https://techcrunch.com/2023/08/03/haus-which-helps-companies-measure-marketing-roi-raises-17m/
- https://www.prnewswire.com/news-releases/haus-announces-20m-in-additional-financing-from-01-advisors-and-unveils-breakthrough-causal-attribution-measurement-offering-302207917.html
- https://www.insightpartners.com/ideas/haus-announces-20m-in-additional-financing-from-01-advisors-and-unveils-breakthrough-causal-attribution-measurement-offering/
- https://www.mofo.com/resources/news/241024-mofo-advises-haus-on-20-million-in-additional-financing
- https://www.mrweb.com/drno/news37041.htm
- https://www.prnewswire.com/news-releases/haus-architect-turns-causal-mmm-into-an-agentic-marketing-decision-system-302883817.html
- https://www.morningstar.com/news/pr-newswire/20260921ny52003/haus-architect-turns-causal-mmm-into-an-agentic-marketing-decision-system
- https://adexchanger.com/measurement/jones-road-beauty-is-using-a-new-type-of-mmm-to-reset-its-media-measurement/
- https://tracxn.com/d/companies/haus/__YF_skRM_MPhVbKF_FNR8_DyrI_zBe5ctYxvkA2Jqp6Q/funding-and-investors
- https://www.fastaijobs.com/companies/haus
- https://commercenext.com/speaker/zach-epstein-2/
- https://yespress.io/olivia-kory.md

Jobs (stack, team)
- https://www.dreamworkhq.com/job/583126b8-8250-4611-996b-52c9b1bc4152
- https://jobs.lever.co/haus/f478e80a-3b20-431f-9e4d-8cc27d57034e
- https://jobs.insightpartners.com/companies/haus-2/jobs/42293480-customer-success-onboarding-manager

Pricing, reviews, competitors
- https://vendr.com/marketplace/haus-analytics
- https://www.rfp.wiki/vendors/haus
- https://www.gartner.com/reviews/product/haus-1288760597
- https://www.airframe.ai/product/haus-io/compare
- https://www.workmagic.io/blog/workmagic-vs-haus
- https://www.workmagic.io/comparison/workmagic-vs-haus
- https://sellforte.com/blog/haus-vs-sellforte-incrementality-testing
- https://info.measured.com/upgrade-to-measured/haus (404 at time of research; claim via search snippet)
- https://www.businesswire.com/news/home/20260528546895/en/Measured-Launches-MCP-Server-Bringing-Marketing-Performance-Data-into-ChatGPT-Claude-and-Other-AI-Platforms
- https://mountain.com/integration/haus/

Open-source and academic reference points
- https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration
- https://arxiv.org/abs/1811.04170 (Augmented Synthetic Control)
- https://arxiv.org/abs/1812.09970 (Synthetic Difference-in-Differences, Arkhangelsky, Athey et al.)
- https://arxiv.org/abs/2506.20499 (Optimized Supergeo Design; not Haus)
