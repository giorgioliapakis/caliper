# Competitor landscape: incrementality, MMM and unified measurement

*Research snapshot as of 2026-10-13. Time-sensitive facts carry a date. Prices change often and most vendors hide them, so treat every price here as a starting point to check, not a quote.*

**Question this answers:** if we build an open-source, self-hostable, agent-first measurement stack (an open "Haus + Recast"), who are we up against, what do they charge, what do customers complain about, and which parts already exist as free code?

**How to read the confidence markers**
- No marker: stated on the vendor's own site or docs, in a press release, or in a primary source (GitHub, SEC filing).
- **[3P]**: comes from a third party (review site, pricing aggregator, competitor blog). Plausible, but not confirmed by the vendor.
- **[Unverified]**: I couldn't confirm it, or the sources disagree.
- **[Inferred]**: my own reading of the evidence, not a stated fact.

Many comparison articles are written by competitors (SegmentStream, Sellforte, Triple Whale, WorkMagic, LiftLab, Attribuly). I used them for leads and flagged them where they're the only source.

---

## 0. Plain-language glossary

- **MMM (marketing mix modelling):** a statistical model fit to weekly or daily totals (spend per channel, sales, plus things like seasonality and promos). It estimates how much each channel adds. It needs no user tracking. It can't prove causation by itself: it finds patterns, and you have to trust its assumptions.
- **Bayesian MMM:** an MMM that reports ranges ("Meta ROI is probably 1.8–2.6x") rather than single numbers, and lets you feed in prior knowledge, such as experiment results. Recast, Meridian and PyMC-Marketing are Bayesian. Robyn isn't (it uses ridge regression plus a search over settings).
- **Geo test / geo lift:** switch ads off, or turn them up, in some regions and compare those regions with similar regions left alone. This is real causal evidence and needs no tracking.
- **Synthetic control:** the usual maths for analysing a geo test. It builds a "fake twin" of the test regions out of a weighted mix of the untouched regions.
- **Conversion Lift (platform lift):** Meta or Google randomly withholds ads from some *users* and measures the difference. Only the platform can do this, because only the platform controls who sees which ad.
- **Calibration:** using experiment results to pull the MMM toward the truth. This is the core of "unified measurement".
- **MTA (multi-touch attribution):** tracks individual clicks and views with a pixel and splits credit across them. It's granular and fast but not causal, and privacy changes keep eroding it.
- **Triangulation / unified measurement:** MMM + experiments + (sometimes) MTA, reconciled into one view.
- **MCP:** Model Context Protocol, the standard way to plug a tool into Claude, ChatGPT and similar assistants. In 2026 nearly every vendor shipped one.

---

## 1. Vendor profiles

### Recast
- **Positioning:** a premium Bayesian MMM for growth-stage and enterprise brands that sells transparency ("glass box"), plus a cheap self-serve geo-lift tool.
- **Methods:** a proprietary Bayesian MMM with time-varying ROI, channel interactions, promo modelling and upper-to-lower-funnel effects. GeoLift by Recast uses augmented synthetic control. Experiment results feed back into the MMM.
- **Automated vs service:** a software platform with weekly model refreshes and accuracy scorecards. More than 20% of staff hold PhDs, which suggests strong onboarding and modelling support. **[Inferred]** that MMM onboarding is partly done for the customer.
- **Data ingestion:** not clearly documented publicly. **[Unverified]** whether it uses its own connectors or reads from your warehouse.
- **AI/agent:** versioned public APIs (Forecaster, Optimizer, Plans, Reporter), a hosted MCP server at `mcp.getrecast.com/mcp`, and a Claude plugin (MCP plus skill files that help Claude write code against the APIs). The docs warn that data sent through MCP falls under the LLM provider's terms.
- **Pricing:** the MMM is quote-only. **[3P]** CostBench (verified July 2026) puts it at $5K–$50K/month, typically around $15K/month. GeoLift by Recast is public: **$100/month or $1,000/year per seat after a 6-month free trial** (launched September 2025).
- **Segment:** mid-market to enterprise. Named customers include Block/Square/Cash App, Canva, PODS and Harry's.
- **Funding:** **[3P]** a $3.4M round at a $25M post-money valuation (Data Tech Fund, Vibe Capital). Small for its reputation.

### Mutinex (Australia)
- **Positioning:** "commercial mix modelling" for enterprise CMOs and revenue leaders, pitched as consultant-grade MMM "in a day, not a quarter".
- **Products:** GrowthOS (the modelling and decision layer, "raw data to production-grade model in under 24 hours"), DataOS (pulls messy data into an MMM-ready structure) and MAITE (an AI decisions assistant).
- **Methods:** MMM. Whether it's Bayesian isn't stated publicly **[Unverified]**. I found no in-house geo-testing product.
- **Data ingestion:** its own data layer (DataOS).
- **AI/agent:** MAITE chat/analysis. No public MCP found as of 2026-10-13.
- **Pricing:** not public.
- **Segment:** enterprise and blue-chip brands (Domino's, Optus, Samsung, Asahi, One NZ). It claims 100+ brands.
- **Funding:** $17.5M (October 2024, led by Marbruck, with EVP and Archangel) at a $132.5M valuation. Currency not stated, probably AUD **[Unverified]**. Earlier rounds: $9.5M (November 2023) and a $5M seed extension (February 2023).

### Measured
- **Positioning:** enterprise "marketing effectiveness": test-calibrated MMM plus incrementality experiments. It openly rejects MTA (its blog post: "R.I.P. Multi Touch Attribution").
- **Methods:** geo and audience-split experiments, causal test-calibrated MMM, and a Media Plan Optimizer. **[3P]** It claims more than 30,000 experiments across 200+ brands, a benchmark database that's hard to copy.
- **Automated vs service:** self-serve testing plus a significant managed-services and consulting layer.
- **Data ingestion:** its own connectors ("300+ fully-managed integrations") plus warehouse connections.
- **AI/agent:** MCP server launched **2026-05-29** (named customer: Otter.ai), with data available inside ChatGPT and Claude.
- **Pricing:** **[3P]** Vendr reports $39.3K–$137.7K/year, median $88.5K/year.
- **Segment:** enterprise omnichannel retail, CPG, tech, financial services and auto.
- **Funding:** $21M Series A (May 2022, Telescope Partners), about $23M total.
- **Complaints [3P, competitor source]:** analyst dependency, slow turnaround, backward-looking quarterly cadence, and no campaign-level attribution for weekly decisions.

### Paramark
- **Positioning:** incrementality + MMM + forecasting, sold *with a human growth advisor in your Slack*. A software-plus-service hybrid.
- **Methods:** incrementality tests, MMM (hierarchical models on higher tiers), and base/best/worst-case scenario forecasting.
- **Automated vs service:** strongly service-led (white-glove onboarding, bi-weekly expert reviews, a dedicated advisor).
- **AI/agent:** "early-stage AI agents" for experiment design. API and MCP are listed as **"coming soon"** on the pricing page (checked 2026-10-13).
- **Pricing (public, checked 2026-10-13):** Essentials **$100K/year** (1 MMM, unlimited tests); Advanced **$150K/year** (2 MMMs, hierarchical models, API/MCP coming, *data export*); Enterprise **$220K+/year**. Startup pricing on request. Data export appears only on the two upper tiers, which is a lock-in signal.
- **Segment:** B2C and B2B brands with $10M+ multichannel spend (Square, ClickUp, Speak, Chime).
- **Funding:** $8M total, including a $6M seed led by Greylock (emerged from stealth May 2025).

### Prescient AI
- **Positioning:** "#1 rated MMM" for DTC, ecommerce and omnichannel brands, with a focus on daily retraining and halo effects (for example, how Meta spend lifts Amazon and branded search).
- **Methods:** a proprietary MMM retrained daily, with halo/cross-channel modelling, saturation curves, scenario modelling and budget recommendations. It doesn't advertise a geo-testing product.
- **Automated vs service:** mostly automated SaaS with 48-hour onboarding and dedicated customer success.
- **Data ingestion:** its own connectors (112+ integrations).
- **AI/agent:** REST API (OpenAPI, read-only JSON), plus a product MCP server and a docs MCP server.
- **Pricing:** quote-only, annual contracts, three tiers (SMB, Growth, Enterprise) scaled by business size and sales channels. **Minimum $100K+/month ad spend.**
- **Funding:** $10M Series A (March 2024, Headline and CEAS), about $18M total.

### Lifesight (Singapore origin)
- **Positioning:** a unified measurement platform covering causal MMM, geo incrementality and incrementality-adjusted attribution, with an agent layer on top.
- **Methods:** MMM calibrated by geo tests, geo and time-based tests, attribution, and scenario planning. Its "always-on AI campaign optimization" can **[3P]** push budget changes to ad platforms.
- **Automated vs service:** self-serve plus an optional "dedicated measurement strategist and managed measurement team".
- **AI/agent:** **Mia** conversational agent (March 2026). **Lifesight MCP** (announced June 2026) is read-only by design, uses OAuth (no API tokens), and ships six pre-built "skills": Board Briefing, P&L Translator, Scenario Planner, Q4 Reallocation Stress Test, Channel Deep-Dive and Anomaly Triage. Claims SOC 2, ISO 27001, HIPAA and GDPR.
- **Pricing:** tiers (Performance, Precision, Enterprise) with no public prices.
- **Scale:** claims 500+ brands and $4B+ spend.
- **Funding:** **[3P, likely stale]** CB Insights lists only a $1.5M seed (2018).

### Sellforte (Finland)
- **Positioning:** MMM + incrementality for retail and ecommerce, now pitched as "agentic MMM".
- **Methods:** geo lift experiments, Conversion Lift import, A/B tests for owned media, incremental attribution at campaign and ad-set level ("miROAS"), full-funnel MMM including offline media, scenario planning, and promotion dashboards.
- **AI/agent:** every plan includes an "agentic user interface", **MCP connection to Claude and ChatGPT**, and AI summaries. It announced Media Planner, Media Buyer and Experiments agents in Q4 2025 (per its own blog).
- **Data ingestion:** its own connectors (Shopify, Magento, Google, Meta, TikTok, 40+ more) plus Snowflake and BigQuery.
- **Pricing (public, checked 2026-10-13; shown at a $300K/month media-spend baseline and scaling with spend and sales channels):** Incrementality Testing **$1,900/month**; Incremental Attribution **$2,500/month**; Full-Funnel MMM **$4,500/month**; Enterprise **$8,500/month**. An older 2023 blog said €490 to €250K/month.
- **Segment:** its own comparison names retail and ecommerce enterprises; the pricing suggests it also sells to mid-market.

### INCRMNTAL (Israel)
- **Positioning:** "from attribution to contribution": always-on incrementality *without* holdouts or user data.
- **Methods:** causal inference and anomaly detection on the "natural experiments" in your own spend changes, plus Geolift and MMM modules. **[3P]** Critics call it a black box.
- **Automated vs service:** no-code, no SDK, mostly automated.
- **Data ingestion:** its own ad-platform connectors (Meta, Google, TikTok, Apple Ads, Roku, and others).
- **AI/agent:** "actionable insights" suggestions. No MCP found as of 2026-10-13.
- **Pricing:** tiers (SMB, Pro, Enterprise, Agencies) with no public prices. They're limited by KPIs, channels, countries and users, and pricing is "not related to your ad spend". **[3P]** GetLatka: about $3.1M revenue in 2024, ~$84.8K average contract, 36 customers.
- **Segment:** mobile apps and gaming, fintech, travel, ecommerce (Funko, Hopper, AutoScout24).
- **Funding:** **[Unverified]** sources disagree ($2.2M vs $6M).

### WorkMagic
- **Positioning:** a Shopify-native triangulation stack (geo incrementality + MTA + test-calibrated MMM) pitched as a cheaper Haus.
- **Methods:** automated geo experiments ("results in as little as three weeks"), incrementality-based MTA, MMM calibrated with tests, halo and net-profit analysis.
- **Automated vs service:** self-serve plans plus a "Managed" incrementality tier.
- **Data ingestion:** its own connectors (Shopify, Amazon, TikTok Shop, ad platforms) plus Snowflake and BigQuery.
- **AI/agent:** describes itself as "generative-AI multi-agent marketing SaaS" **[3P]**. No MCP found.
- **Pricing:** the Shopify app is "free to install", and the pricing page lists tiers (Plan, MTA, Managed, Triangulation, Enterprise) without prices. **[3P, unverified]** SegmentStream lists a free tier plus $29 and $99/month plans. That may describe only the attribution entry tier. Shopify reviewers mention "competitive pricing than Haus".
- **Funding:** **[3P]** $2M seed (October 2023; Sinovation, Broadway).

### Cassandra (Europe)
- **Positioning:** "AI marketing brain": MMM plus always-on incrementality, with growing ad-management and creative automation.
- **Methods:** MMM checked against live tests, geo tests, and always-on incrementality. **[3P]** It reportedly builds on Google Meridian; it's an official Meta MMM partner, with Meridian partnership "in progress".
- **Automated vs service:** a self-serve tier, with managed strategists on higher tiers. Users approve AI-recommended changes before they run.
- **Data ingestion:** its own connectors (Meta, Google Ads, TikTok, Shopify, GA, Klaviyo, HubSpot, Amazon), read daily.
- **AI/agent:** recommends budget moves, pauses ads, generates creative and builds workflows, all behind human approval.
- **Pricing (public, checked 2026-10-13):** Essentials **from €2,500/month** (3 MMMs, 5 experiments/year); Complete **from €3,150/month** (6 MMMs, 10 experiments/year, always-on incrementality, 6-month minimum); Scale **€4,500/month** (fully managed, 25 experiments/year); Enterprise custom.

### Keen Decision Systems (US)
- **Positioning:** "Marketing Investment Decision Engine", centred on planning for CPG and food and beverage.
- **Methods:** proprietary "AI Cortex" response curves and interactions, **cross-brand benchmarks** (compare your mix with peers), continuous adaptive modelling and weekly scenario planning. **[Unverified]** Keen has historically described a Bayesian approach that seeds models with priors from its benchmark database.
- **Modules:** Measure, Intelligence (benchmarks), Plan, Buy (connects to execution platforms, including The Trade Desk).
- **Data ingestion:** its own connectors plus warehouses (Snowflake named), 15+ platforms.
- **AI/agent:** no MCP found.
- **Pricing:** quote-only. **[3P]** 14-day trial.
- **Segment:** CPG (J.M. Smucker, Perfect Snacks, Twinings). Claims 450+ brands.
- **Funding:** $11M Series B (Ballast Point), about $20M total. No 2025–26 rounds found.

### Northbeam (MTA-first, now adding MMM and incrementality)
- **Positioning:** first-party MTA for DTC and ecommerce, which in 2026 added the "third leg" (incrementality) to MTA and MMM+.
- **Methods:** pixel-based MTA (clicks plus deterministic views) and MMM+ as an add-on. **Northbeam Incrementality** launched **2026-04-07**: fully automated, using Northbeam's own first-party MTA data to design the tests. It started with Meta channel-level tests in the US; by AdExchanger's report it covers Meta and six Google properties, with more promised through 2026.
- **AI/agent:** an MCP server that respects each user's existing permissions; tools return bounded data (metrics, attribution, orders).
- **Pricing (public, checked 2026-10-13):** Starter **$1,500/month** (MTA only, <$1.5M annual spend); Professional **$3,500/month** (up to $500K/month spend; MMM+ and Incrementality optional); Growth and Enterprise custom. MMM+ and incrementality **aren't available on Starter**.
- **Complaints [3P]:** 3 months paid upfront, 30–45 days before MTA is trustworthy and 90+ days for MMM+, support fading after the sale (Trustpilot).

### Triple Whale (Shopify analytics, adding a science layer)
- **Positioning:** a Shopify analytics and attribution hub. **Compass** combines MTA, MMM and incrementality.
- **Methods:** Triple Pixel MTA, Compass MMM calibrated with tests, in-platform Meta Conversion Lift, and GeoLift testing across platforms (beta).
- **AI/agent:** **Moby**, an AI analyst plus agents and guardrailed automations. A read-only **Triple Whale MCP** (released February 2025) is separate from Moby. AI usage is billed in credits **[3P]**.
- **Pricing:** a public free tier. Paid tiers scale with revenue/GMV and are increasingly gated behind demos. **[3P]** roughly $400–$700/month for a $5M brand, $1,500–$3,000 for $20M, $5,000+ for $50M. MMM, incrementality and agents are a paid add-on bundle.
- **Complaints [3P]:** pixel numbers that don't match the platforms, billing errors, success managers who are hard to reach. G2 4.5 (478 reviews); Shopify 4.1 with about 16% one-star reviews.

### Rockerbox (now DV Rockerbox)
- **Positioning:** a unified measurement platform (MTA + MMM + incrementality), now the "outcomes layer" inside DoubleVerify.
- **Ownership:** DoubleVerify closed the acquisition on **2025-03-13** for $82.3M net of cash (about $85M headline).
- **AI/agent:** DoubleVerify's **DV Neura** (announced 2026-06-17) includes an Insight Agent reachable from Claude via MCP. **[3P]** Rockerbox itself is "developing MCP integrations" and n8n automation.
- **Pricing:** **[3P]** about $24K–$90K/year (Vendr-type ranges).
- **[Inferred]** Its roadmap now follows an ad-verification company's priorities, which may push independent mid-market brands to look elsewhere.

### Google: Meridian, GeoX, Conversion Lift
- **Meridian** (open source, Apache-2.0): Bayesian MMM with reach and frequency support. It became generally available in January 2025. Version 2.0 made JAX the default and added automated calibration. Time-varying ROAS is scheduled for Q4 2026.
- **Scenario Planner** (2026-02-19): a no-code interface on top of Meridian for budget what-ifs. The code lives in the Meridian repo (`scenarioplanner/`).
- **Meridian GeoX** (open source, Apache-2.0, `google/meridian-geox`): geo experiment design and analysis. Beta at Google Marketing Live (May 2026), **generally available 2026-09-09/10**. It supports multi-cell designs and feeds results into Meridian priors. Google claims it's "31% cheaper" and "94% faster design" than unnamed open-source alternatives; independent replication is still pending (PPC Land).
- **Agentic skills:** the Meridian repo now ships `skills/` (model building, budget optimisation, result visualisation, scenario planner, doc consultant), aimed at Google's Antigravity CLI but described as working with any agent. This means **Google is already giving away agent-guided MMM**.
- **Brand signal:** branded Google query volume is now the recommended brand-equity proxy (note that this ties brand measurement to Google data).
- **Partners:** a certified implementation-partner network (20+ at Scenario Planner launch; 30+ per PPC Land).
- **Conversion Lift in Google Ads:** the minimum budget fell from about $100K to **$5K** (2025-11-11), using Bayesian methods. Video, Discovery and Demand Gen are self-serve; Search, Shopping and PMax need a rep.
- **Gap:** you bring your own data and Python skills, and there's no hosted app, connectors, MTA or cross-publisher test execution. **[Inferred]** It's also not neutral: it's Google's model of Google's value.

### Meta: Robyn, GeoLift, Conversion Lift, incremental attribution
- **Robyn** (open source, MIT, R with a Python port under way): ridge-regression MMM with automated settings search. Repo last pushed 2026-01-26 (1.5K stars), so activity has slowed **[Inferred]**. Robyn's creator joined Fospha as an adviser (October 2026).
- **GeoLift** (open source, MIT, R): synthetic-control geo testing. Last pushed 2026-06-30.
- **Conversion Lift:** user-level randomised holdouts in Ads Manager. Eligibility depends on account and region; thresholds quoted on vendor blogs are uncited **[Unverified]**. "GeoLift as a managed service" through Meta's marketing science teams for large advertisers is widely assumed, but **[Unverified]**: I found no public product page.
- **Incremental attribution** (April 2025): an Ads Manager column and optimisation setting, modelled from Meta's lift data. Meta reports a 46% lift in its own tests.
- **Meta Ads MCP:** the official Meta Ads connector available to Claude in this session exposes `ads_experiment_lift_create_test`, `ads_experiment_abtest_create_test` and `ads_experiment_check_eligibility` (observed 2026-10-13). **An agent can already create Meta lift tests programmatically.** This matters for an agent-first stack.
- **MMM partners:** Meta runs Robyn partner programmes (for example, Decision Lab in Vietnam). Cassandra claims official Meta MMM partner status.

### Notable 2025–2026 entrants and adjacent players
| Player | What's new | Why it matters |
|---|---|---|
| **Fospha** (UK) | Daily, impression-led proprietary MMM for ecommerce; **MCP server April 2026**; Robyn's creator joined as adviser (2026-10-07). Claims $40B "optimized spend" **[3P]**. | Always-on MMM for DTC, with agent access. |
| **Polar Analytics** | Shopify BI with "Causal Lift" geo tests. **[3P]** Core about $720/month at <$5M GMV; incrementality add-on about $3,200/month, gated to $10M+ GMV. | Shows geo testing becoming an analytics add-on. |
| **Stella** | Geo-holdout tests, always-on incrementality, MMM. **[3P]** From $2,000/month with a free trial. | Low-cost self-serve challenger to Haus. |
| **Eppo (Datadog)** | **Warehouse-native** GeoLift with synthetic control on your Snowflake/BigQuery/Redshift/Databricks data, no data leaving your warehouse. Acquired by Datadog May 2025. Statsig offers warehouse-native geotests too. | Proves warehouse-native geo testing is viable; product-analytics firms are entering marketing measurement. |
| **BlueAlpha** (SF) | "AI-native OS for marketing": MMM plus lift-informed marginal ROI and automated execution. A public **Claude plugin with 51 skills** across Google, Meta, TikTok and LinkedIn plus a **Meridian** MMM (repo created May 2026). | Closest commercial analogue to "agent-first stack on an open MMM engine". |
| **Newton Research** | Agentic marketing-analytics agents; $9M Series A (August 2025, Greycroft and Bessemer); Horizon Media partnership. | Agencies are buying an agent layer rather than an MMM vendor. |
| **SegmentStream** | ML attribution plus geo holdouts plus automated budget moves. **[3P]** Needs $100K+/month spend. | Also a prolific (and biased) source of competitor comparisons. |
| **LiftLab**, **Analytic Partners** | Enterprise experimentation and MMM incumbents. | Set the enterprise ceiling. |
| **Haus** (comparison only) | Geo-experiment leader; **[3P]** valued about $450M (April 2025). | The benchmark "experiment-first" product. |

---

## 2. Feature matrix

Legend: **Y** = offered; **P** = partial, beta or add-on; **—** = not offered or not found; **?** = unclear or unverified. "Own conn." = the vendor's own data connectors; "WH-native" = reads from or runs in your warehouse.

| Vendor | Bayesian MMM | Geo test design + analysis | Platform-lift import | MTA / pixel | Test-to-MMM calibration loop | Optimizer / scenarios | Automated test execution | Own conn. | WH-native | MCP / API | In-app agent/chat | Self-serve | Public price | Open source / self-host |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recast | Y | Y (GeoLift $100/mo) | ? | — | Y | Y | — | ? | ? | Y / Y | P (Claude plugin) | P | P (GeoLift only) | — |
| Mutinex | ? | — | ? | — | ? | Y | — | Y (DataOS) | ? | — / ? | Y (MAITE) | P | — | — |
| Measured | Y (causal, test-calibrated) | Y (+ audience splits) | ? | — (rejects MTA) | Y | Y | ? | Y (300+) | P | Y / ? | P | P | — | — |
| Paramark | Y | Y | ? | — | Y | Y (forecasts) | — | Y | ? | coming soon | P | — (advisor-led) | **Y** | — |
| Prescient AI | ? (proprietary) | — | ? | — | ? | Y | — | Y (112+) | ? | Y / Y | ? | Y | — ($100K/mo min) | — |
| Lifesight | Y (causal) | Y | Y | Y (incr.-adjusted) | Y | Y | P (budget push) | Y | ? | Y (read-only) | Y (Mia) | Y | — | — |
| Sellforte | Y | Y | Y | P (incr. attribution) | Y | Y | ? | Y (40+) | Y | Y | Y (3 agents) | Y | **Y** | — |
| INCRMNTAL | — (no-holdout causal) | P (module) | ? | — | ? | P | Y (always-on, no holdout) | Y | ? | — | P | Y | — | — |
| WorkMagic | Y (calibrated) | Y (automated) | ? | Y | Y | Y | Y | Y | Y | ? | ? | Y | ? | — |
| Cassandra | Y (Meridian-based? [3P]) | Y | ? | — | Y | Y | P (always-on) | Y | ? | ? | Y (approval-gated) | Y | **Y** | — |
| Keen | ? | — | ? | — | ? | Y (+ benchmarks) | — | Y | Y | — | ? | P | — | — |
| Northbeam | — | P (Meta/Google) | ? | **Y** | P (MMM+ add-on) | P | **Y** (automated) | Y | ? | Y | ? | Y | **Y** | — |
| Triple Whale | P (Compass add-on) | P (beta) | Y (Meta CL) | **Y** | Y | Y | ? | Y | ? | Y (read-only) | Y (Moby) | Y | P (free tier) | — |
| Rockerbox (DV) | P | Y | ? | **Y** | ? | P | ? | Y | ? | P (via DV Neura) | P | P | — | — |
| Fospha | ? (proprietary daily) | ? | ? | — | ? | Y | — | Y | ? | Y | ? | P | — | — |
| Eppo (Datadog) | — | Y | — | — | — | — | — | — | **Y** | ? | — | Y | ? | — |
| Google (Meridian + GeoX + CL) | **Y** | **Y** | n/a (it *is* the platform) | — | **Y** | Y (Scenario Planner) | P (CL in Google Ads only) | — | P (bring your own data) | P (agent skills) | — | Y (code) | free | **Y** |
| Meta (Robyn + GeoLift + CL) | — (ridge) | Y (R) | n/a | — | P (Robyn accepts calibration) | Y | P (CL via Ads MCP) | — | — | Y (Ads MCP) | — | Y (code) | free | **Y** |
| PyMC Labs stack (pymc-marketing, CausalPy, decision-lab, mixlab) | **Y** | Y (CausalPy analysis; design is manual) | — | — | **Y** (lift-test calibration) | Y | — | — | — | P (community MCP) | P (decision-lab MMM agent) | P (mixlab browser UI) | free | **Y** |
| *Haus (reference)* | P | **Y** | ? | — (causal attribution) | Y | Y | Y | Y | ? | ? | Y | Y | — | — |

**What the matrix shows [Inferred]:**
1. **Nobody covers every column, and no one combines "open source / self-host" with "own connectors", "automated test execution" and "agent interface".** That empty square is the opportunity.
2. **MCP is now table stakes** (Recast, Measured, Lifesight, Sellforte, Prescient, Northbeam, Triple Whale, Fospha, DV). Almost all of it is **read-only Q&A over the vendor's results**. Agents can ask questions but can't *design, launch, monitor and fold an experiment back into the model*. Meta's own Ads MCP already exposes lift-test creation, so the plumbing for agent-run experiments exists.
3. **Warehouse-native is rare among marketing vendors** (Sellforte, WorkMagic and Keen read from warehouses; Eppo/Statsig run *inside* them). Most vendors copy your data into their own cloud.

---

## 3. Common customer complaints and gaps

Pulled from reviews, analyst studies and (flagged) competitor blogs.

1. **Opaque, high pricing and tier-gating.** Most vendors are demo-only. Northbeam won't sell MMM+ or incrementality on Starter. Triple Whale's price rises with revenue, not usage. Paramark puts data export only on upper tiers. Polar gates incrementality to $10M+ GMV brands **[3P]**.
2. **Spend minimums.** Prescient requires $100K+/month ad spend. SegmentStream requires $100K+/month **[3P]**. Platform lift tests need volume (Google's CL minimum is now $5K per test; Meta varies by account).
3. **The "last mile": results that need an analyst to act on.** "Here's the experiment result at 95% confidence" still has to become "change these Meta and Google budgets this week" **[3P, competitor source on Measured]**. Paramark and Cassandra sell human advisors precisely because of this.
4. **Slow time to value.** Northbeam: 30–45 days before MTA is trustworthy and 90+ days for MMM+, 3 months paid upfront **[3P]**. Quarterly-business-review cadence at enterprise vendors **[3P]**.
5. **Black boxes and conflicting answers.** Critics call INCRMNTAL's no-holdout method a black box **[3P]**. A CIMM/4As study (2026-03-05) found US advertisers have more measurement than ever but don't trust it. Forrester predicts the wave of new MMM vendors and open-source tools will erode confidence further. Recast markets its transparency because the rest of the market doesn't have it.
6. **Attribution mismatches.** Triple Whale users report pixel numbers that disagree with Meta and Shopify **[3P]**. Platform self-measurement (Meta incremental attribution, Google CL, Meridian's Google-query brand proxy) has an obvious conflict of interest **[Inferred]**.
7. **Support drops off after the sale** (Northbeam and Triple Whale Trustpilot reviews **[3P]**).
8. **Lock-in.** Models, priors and experiment history stay in the vendor's cloud. Export is often a paid feature (Paramark). Switching vendors means starting over **[Inferred]**.
9. **Read-only AI.** 2026's MCP launches mostly answer questions. Lifesight says "explicit human approval" workflows are still on the roadmap. Few let an agent run the full loop of hypothesis → test design → launch → readout → model update **[Inferred]**.
10. **Experiment ops are still manual.** Except for Northbeam (Meta/Google only), WorkMagic and Haus, someone still has to choose geos, set up campaign geo-exclusions, watch for contamination and end the test.

---

## 4. Commoditised vs genuinely proprietary

### Commoditised (good free code exists as of 2026-10-13)
| Capability | Open-source equivalents |
|---|---|
| Bayesian MMM engine | **Meridian** (Google, Apache-2.0; 1.6K stars; pushed 2026-10-13), **PyMC-Marketing** (Apache-2.0; 1.3K stars; pushed 2026-10-13) |
| Non-Bayesian MMM | **Robyn** (Meta, MIT; slowing), Uber **Orbit** (structural time series) |
| Geo-test analysis (synthetic control) | **Meridian GeoX** (GA September 2026), **GeoLift** (Meta, R), **CausalPy** (PyMC Labs; 1.2K stars), **Murray** (Python, MIT), CausalImpact, Google matched_markets / trimmed_match |
| Geo-test design / power analysis | GeoX, GeoLift, Murray (detectable-effect heatmaps) |
| Calibrating MMM with lift tests | Meridian (automated calibration in v2), PyMC-Marketing |
| Budget optimiser / scenario planner | Meridian Scenario Planner, PyMC-Marketing optimiser |
| Agent guidance for MMM | Meridian `skills/`, PyMC Labs `decision-lab` MMM pack and `pymc-modeling` skills, community `pymc-marketing-mcp` |
| Data connectors / event pipelines | Airbyte, dlt, Meltano/Singer; RudderStack, Snowplow, Jitsu |
| MTA heuristics | ChannelAttribution (Markov/Shapley) |

**[Inferred]:** the *statistics* are commoditised. Anyone selling "we have a better Bayesian MMM" competes with Google and PyMC Labs giving theirs away.

### Genuinely proprietary (hard to copy)
- **Cross-customer benchmark and prior databases.** Measured's 30K+ experiments **[3P]**, Keen's peer benchmarks, Haus's test library. These improve every new customer's priors. An open project could only build this as an opt-in shared commons.
- **User-level randomisation.** Only Meta, Google and other platforms can run true Conversion Lift. Everyone else imports those results.
- **Pixel and identity data for MTA** (Northbeam, Triple Whale, Rockerbox). This requires tracking infrastructure plus scale.
- **Hands-off experiment execution in ad accounts.** It isn't secret, just ongoing engineering: geo-targeting edits across platforms, guardrails, monitoring. Only Northbeam (Meta/Google), Haus, WorkMagic and similar have productised it.
- **Trust that survives a finance review:** brand, case studies, SOC 2/ISO certifications (Lifesight cites four).
- **Human expertise** packaged as service (Paramark, Cassandra, Measured).
- **Offline and retail data feeds** (CPG sell-out, syndicated data) for Keen and Mutinex-type enterprise buyers.

---

## 5. Price points by segment, and who's priced out

| Segment (monthly ad spend) | Typical options today | Indicative price | Source quality |
|---|---|---|---|
| **< $30K/mo** (small DTC, apps, local) | Platform lift (free, if eligible), Recast GeoLift, Triple Whale free tier, open-source libraries | $0–$100/month, *but* needs stats skill and test volume | Vendor-stated |
| **$30K–$100K/mo** | Northbeam Starter (MTA only) $1,500/mo; Stella from $2,000/mo **[3P]**; Cassandra from €2,500/mo; Sellforte testing from $1,900/mo; Triple Whale paid + Compass add-on | ~$1.5K–$4.5K/month = **roughly 2–15% of ad spend** (arithmetic: $2.5K ÷ $30K ≈ 8%) | Mixed |
| **$100K–$500K/mo** (mid-market) | Sellforte $1,900–$8,500/mo; Northbeam Pro $3,500/mo + add-ons; Prescient (min $100K/mo spend, quote); Polar + incrementality ~$5.8K/mo **[3P]**; Recast $5K–$50K/mo **[3P]** | ~$2K–$15K/month | Mixed |
| **$500K+/mo** (enterprise) | Paramark $100K–$220K+/year; Measured ~$39K–$138K/year (median $88.5K) **[3P]**; Rockerbox ~$24K–$90K/year **[3P]**; INCRMNTAL ~$85K ACV **[3P]**; Lifesight, Mutinex, Keen, LiftLab, Analytic Partners quote-only | $40K–$250K+/year | Mixed |

**Who's priced out [Inferred]:**
- **Brands spending under about $50K/month.** A combined MMM-plus-experiments product costs 5–15% of their media budget, and Prescient and SegmentStream won't serve them at all. Their realistic options are platform lift tests (which grade the platform's own homework), Recast GeoLift (geo only), or open-source libraries they can't run without a data scientist.
- **Agencies and freelancers serving many small clients.** Per-brand pricing doesn't fit, and open-source tools lack multi-client operations.
- **Non-US markets with fewer or uneven geographies** (Australia, NZ, smaller EU states). Many automated test products launch US-first (Northbeam Incrementality was US/Meta at launch), and geo designs get harder with few regions.
- **Data-sovereignty-sensitive buyers** (health, finance, EU public sector) who don't want spend and revenue data copied into a vendor's cloud or passed to an LLM via MCP (Recast's docs flag this explicitly).

---

## 6. Existing open-source "full stack" attempts

No project combines connectors, a model, experiment design and execution, a calibration loop, a UI and an agent interface in one self-hostable app as of 2026-10-13. The closest attempts:

| Project | What it covers | How far it got (2026-10-13) |
|---|---|---|
| **Google Meridian + GeoX + Scenario Planner + agent skills** | MMM, geo design and analysis, calibration, budget what-ifs, agent guidance | Most complete *official* stack and actively maintained. But it's a set of Python libraries plus a planner UI: no connectors, no hosted multi-user app, no test execution, Google-centric brand proxy. GeoX repo: 38 stars, created April 2026. |
| **PyMC Labs ecosystem**: pymc-marketing, CausalPy, `decision-lab` (MMM decision-pack agent harness, 199 stars), `mixlab` (browser MMM studio with Rust/WASM NUTS, MIT, created September 2026, 6 stars), `daimon` (Slack/Discord data-science agent), `decision-hub` (skill registry) | MMM, causal analysis, an agent that runs multiple models and refuses to give an answer when they don't agree, a browser UI | Strong pieces, deliberately loosely coupled. No connectors, no geo-test *operations*, no single product. decision-lab's demo shows its MMM agent refusing to recommend reallocations on an adversarial dataset where plain Claude Code did. That's the right behaviour for an agent-first product. |
| **Meta Robyn + GeoLift** | MMM + geo testing in R | Two separate packages. Robyn commits slowed in 2026; no shared app. |
| **pymc-marketing-mcp** (community, Apache-2.0, 2 stars) | MCP server: dataset checks, fitting, mandatory diagnostic gates, lift calibration, budget optimisation, provenance | Well designed ("decision-grade actions stop when evidence is weak"), but one maintainer with almost no adoption. |
| **CreativeLift AI** (Apache-2.0, 1 star, July 2026) | Self-hosted A/B experiments, sequential testing, MMM service, Postgres, Docker | Creative A/B focus, built largely by AI agents, no adoption. More demo than product. |
| **Murray** (MIT) | Geo-test design and analysis in Python | Library only. |
| **Simba** (`getsimba-ai/simba-mmm`) | No-code MMM platform plus MCP, *built on* PyMC-Marketing | **Not open source**: README says "All Rights Reserved"; the repo holds docs. |
| **BlueAlpha plugins** | 51 Claude skills over ad accounts plus a Meridian MMM | Public plugin, no stated license. Execution goes through BlueAlpha's hosted pipeline. A front end for a commercial service. |
| Assorted GitHub "MMM platform/dashboard" repos | Streamlit/React wrappers on Robyn/Meridian/PyMC | Nearly all 0–8 stars, portfolio projects. |

**[Inferred] Why nobody has finished one:** the stats libraries are free, but the expensive parts are boring and ongoing: (a) keeping connectors and ad-platform write APIs working, (b) running geo tests safely in live ad accounts, (c) persisting model, experiment and decision history across refits, and (d) earning trust with non-statisticians. Big companies open-source the engine because it promotes their platform (Google, Meta) or their consulting (PyMC Labs), not the operations layer.

---

## 7. Takeaways for caliper [Inferred]

- **Don't compete on the MMM engine's maths.** Compete on speed and loop-closing. The free engines are good but slow. A Rust engine that fits 100x more models makes an agent's "run 11 approaches and check they agree" workflow (decision-lab's thesis) cheap enough to run every time. Mixlab's use of Rust `nuts-rs` compiled to WASM shows PyMC Labs is moving in this direction.
- **The opening is the operations layer:** connectors → warehouse-native storage → experiment *design and launch through platform APIs/MCP* (Meta's Ads MCP already supports lift-test creation) → readout → automatic MMM calibration → a decision log. Vendors' MCPs are read-only; an open stack could be the first where agents *run* experiments behind human approval.
- **Target the priced-out segment first:** brands spending $10K–$100K/month, agencies, and non-US markets, where $2K–$5K/month tools are 5–15% of the media budget.
- **Gaps an open project can't easily fill:** benchmark priors (possible only as an opt-in shared commons), user-level lift (import it, don't build it), and certifications and brand trust.

---

## Sources

Vendor and primary sources
- Recast: https://getrecast.com/ · GeoLift FAQ (pricing): https://geolift-docs.getrecast.com/docs/frequently-asked-questions · MCP setup: https://docs.getrecast.com/docs/mcp-setup-guide · synthetic control: https://getrecast.com/why-recasts-synthetic-control-methods-are-better/
- Mutinex: https://mutinex.co/ · funding: https://www.smartcompany.com.au/startupsmart/news/mutinex-startup-raises-17-5-million-us-expansion/ · https://adnews.com.au/news/mutinex-raises-17-5-million
- Measured: https://www.measured.com/ · MCP launch: https://www.theatdb.com/news/measured-launches-mcp-server-bringing-marketing-performance-data-into-chatgpt-claude-and-other-ai-platforms · Partners programme: https://www.businesswire.com/news/home/20250326202617/en · funding: https://pulse2.com/media-investment-measurement-platform-company-measured-raises-21-million/ · Vendr pricing: https://vendr.com/marketplace/measured-inc
- Paramark: https://www.paramark.com/ · https://www.paramark.com/pricing · funding: https://www.thesaasnews.com/news/paramark-raises-6-million-in-seed-round · https://www.mrweb.com/drno/news38219.htm
- Prescient AI: https://www.prescientai.com/ · https://www.prescientai.com/pricing · funding: https://refreshmiami.com/news/prescient-ai-raises-10m-series-a-to-help-ecommerce-brands-optimize-their-ad-spend/
- Lifesight: https://lifesight.io/pricing/ · MCP: https://www.newsfilecorp.com/release/300944/Lifesight-Launches-MCP-to-Bring-Unified-Marketing-Measurement-Directly-Into-Claude-and-ChatGPT · https://ppc.land/lifesight-mcp-puts-live-marketing-measurement-inside-claude-and-chatgpt/ · funding: https://www.cbinsights.com/company/lifesight
- Sellforte: https://sellforte.com/pricing · https://sellforte.com/blog/how-does-sellfortes-pricing-work · https://sellforte.com/blog/best-incrementality-testing-tools · https://sellforte.com/blog/frontier-technology-in-marketing-mix-modeling-mmm
- INCRMNTAL: https://www.incrmntal.com/ · https://www.incrmntal.com/pricing · https://getlatka.com/companies/incrmntal · https://www.cbinsights.com/company/incrmntal
- WorkMagic: https://www.workmagic.io/pricing · https://apps.shopify.com/workmagic · https://www.cbinsights.com/company/workmagic/financials
- Cassandra: https://cassandra.app/ · https://cassandra.app/pricing · https://kustiq.com/company/cassandra.com
- Keen: https://keends.com/ · https://wraltechwire.com/tag/keen-decision-systems/
- Northbeam: https://www.northbeam.io/pricing · Incrementality launch: https://www.businesswire.com/news/home/20260407939509/en · https://adexchanger.com/measurement/northbeam-adds-the-third-leg-of-the-attribution-stool-with-incrementality-testing/ · MCP: https://docs.northbeam.io/docs/northbeam-mcp-server-faqs
- Triple Whale: https://triplewhale.com/compass · MCP: https://kb.triplewhale.com/en/articles/15656798-triple-whale-mcp · https://kb.triplewhale.com/en/articles/12461115-the-moby-mcp · geo: https://kb.triplewhale.com/en/articles/16786472-incrementality-geo-pods
- Rockerbox / DoubleVerify: https://www.rockerbox.com/blog/exciting-news-were-joining-doubleverify · SEC 10-Q: https://www.sec.gov/Archives/edgar/data/1819928/000155837025006973/dv-20250331x10q.htm · DV Neura: https://ppc.land/doubleverify-launches-dv-neura-its-ai-engine-for-agentic-ad-campaigns/
- Google Meridian: https://github.com/google/meridian · https://github.com/google/meridian-geox · https://developers.google.com/meridian/geox · GeoX GA: https://ppc.land/googles-meridian-geox-exits-beta-claiming-31-cheaper-geo-experiments/ · https://www.techwyse.com/news/platform-updates/google-meridian-geox-global-launch-brand-signals-agentic-tools · Scenario Planner: https://blog.google/products/ads-commerce/new-meridian-tool-puts-mmm-insights-directly-in-marketers-hands/ · https://ppc.land/googles-meridian-gets-a-scenario-planner-to-close-the-mmm-usability-gap/ · Google CL $5K: https://ppc.land/google-lowers-incrementality-testing-threshold-to-5-000-for-advertisers/ · https://searchengineland.com/google-makes-incrementality-testing-easier-cheaper-and-faster-464575
- Meta: https://github.com/facebookexperimental/Robyn · https://github.com/facebookincubator/GeoLift · incremental attribution: https://www.workmagic.io/blog/incremental-attribution-meta · Robyn partner example: https://www.decisionlab.co/blog/meta-and-decision-lab-bring-ai-powered-marketing-mix-modeling-robyn-to-vietnam · Robyn creator to Fospha: https://briefglance.com/articles/the-end-of-last-click-metas-robyn-creator-joins-fospha-to-revolutionize-mmm · Meta Ads MCP lift-test tools: observed in the Claude connector tool list, 2026-10-13
- Fospha: https://fospha.com/whats-new · https://fospha.com/about-fospha
- Polar Analytics: https://www.polaranalytics.com/post/polar-causal-lift-precise-marketing-attribution · https://eightx.co/blog/compare/how-much-does-polar-analytics-cost
- Eppo / Statsig: https://geteppo.com/eppo-geolift-for-marketers · https://docs.statsig.com/statsig-warehouse-native/geotests/introduction
- Stella: https://sourceforge.net/software/product/Stella-Incrementality/
- BlueAlpha: https://bluealpha.ai · https://github.com/bluealpha-labs/bluealpha-mcp-plugins
- Newton Research: https://www.adweek.com/adweek-wire/newton-research-agentic-ai-for-marketing-analytics-announces-9-million-series-a/
- Haus (comparison): https://haus.io/blog/haus-announces-20m-raise-led-by-01-advisors · https://www.premieralts.com/companies/haus-business-productivity-software/valuation

Open-source projects (GitHub metadata checked 2026-10-13 via the GitHub API)
- https://github.com/pymc-labs/pymc-marketing · https://github.com/pymc-labs/CausalPy · https://github.com/pymc-labs/decision-lab · https://github.com/pymc-labs/mixlab · https://github.com/pymc-labs/decision-hub · https://github.com/pymc-labs/daimon
- https://github.com/imMamdouhaboammar/pymc-marketing-mcp · https://github.com/Hiberius/creativelift-ai · https://github.com/entropyx/murray · https://github.com/getsimba-ai/simba-mmm · https://github.com/uber/orbit · https://github.com/google/lightweight_mmm (archived) · https://github.com/google/matched_markets · https://github.com/google/trimmed_match
- Lists: https://github.com/shakostats/Awesome-Marketing-Science · https://github.com/mbuzzco/awesome-attribution

Third-party pricing, reviews and comparisons (flagged [3P] above; several are competitor-authored)
- CostBench Recast: https://costbench.com/software/marketing-attribution/recast · https://costbench.com/software/marketing-attribution/recast/alternatives/
- SegmentStream comparisons (competitor): https://segmentstream.com/blog/articles/measured-com-alternatives · https://segmentstream.com/blog/articles/rockerbox-alternatives
- Northbeam cost and reviews: https://eightx.co/blog/compare/how-much-does-northbeam-cost · https://nl-be.trustpilot.com/review/northbeam.io
- Triple Whale: https://attribuly.com/blogs/triple-whale-pricing-review/ · https://www.trustpilot.com/review/triplewhale.com?page=2 · https://finsi.ai/blog/triplewhale-alternatives/
- Rockerbox pricing: https://www.wetracked.io/post/rockerbox-pricing
- Market trust: https://ppc.land/drowning-in-data-why-u-s-advertisers-cant-trust-their-own-measurement/ · https://www.emarketer.com/content/mmm--incrementality--other-measurement-trends-that-will-define-2026 · https://www.iab.com/blog/breaking-the-black-box-of-roi-bringing-transparency-to-the-myth-of-mmm-mta/
- Meta CL requirements (uncited thresholds): https://blckalpaca.at/en/knowledge-base/social-media/paid-social-performance-marketing/conversion-lift-meta-tiktok-platform-lift-tests
- PyMC Labs agentic MMM talk: https://www.castfox.net/podcast/measure-up-6299430/episode/agentic-mmm-with-dr-luca-fiaschi-pymc-labs-2100635
