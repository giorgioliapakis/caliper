# How realistic are the scenario-lab worlds?

Written 2026-10-17 for the scenario lab (brief 7.6). Code:
`sim/src/caliper_sim/worlds/business.py` (business models, data profiles,
sampler), `sim/src/caliper_sim/worlds/realism.py` (metrics),
`sim/tests/test_realism.py` (the check). Decisions: D180-D186.

**How to read this.** Every range in `business.py` is a `Range` labelled
**sourced** (a public benchmark backs it; the key is in `SOURCES` and listed
below) or **assumed** (our judgement, with a one-line reason). Most ranges are
assumed. The sourced ones cover the channel ROI ranges, adstock half-lives,
funnel conversion rates, churn, CAC payback, spend mix, lift sizes and ATT
coverage. Benchmarks describe the companies that publish them, which are mostly
large, mostly advertisers that already measure, and mostly self-reported. Treat
"sourced" as "anchored to a public number", not "known to be right".

---

## 1. What the check tests and what it can't

`test_realism.py` samples 10 worlds per business model under the `typical` and
the unrestricted `any` data profiles (140 worlds, about 6 s). For each one it
reads what the generated world actually does from its truth and tables, and
checks:

| check | where the range comes from | basis |
|---|---|---|
| realised ROI per channel, within its channel-type range | `CHANNEL_TYPES[...].roi` or the business model's menu override | mostly sourced |
| digital share of spend (DTC), offline share (omnichannel) | magna_2025; ours for retailers | sourced / assumed |
| media spend / revenue (DTC, omnichannel, QSR) | gartner_cmo_2025 (omnichannel); ours (DTC, QSR) | sourced / assumed |
| signup-to-paid (SaaS) | lenny_2023 | sourced |
| CAC payback per world and its median (SaaS) | benchmarkit_payback, keybanc_payback | sourced |
| signup-to-paid and activation share (PLG) | lenny_2023, openview_plg_2023; activation ours | sourced / assumed |
| organic share of signups, loop multiplier, CAC payback (PLG) | ours (loop); benchmarkit_payback, keybanc_payback (payback) | assumed / sourced |
| lead-to-won (B2B) | product of first_page_sage and ebsta_2024 rates | assumed (derived) |
| incremental CPI (app) | cpi_aggregators | sourced, lower bound widened |
| supply share of spend (marketplace) | ours | assumed |
| lift of a 4-week geo holdout: each world in [0, 60%], pooled median 1-12% | gordon_2019, gordon_2022, johnson_2017 | sourced, diluted (below) |

`CALIPER_REALISM_SEEDS=40 CALIPER_REALISM_PROFILES=typical,any,hard,small,large,clean`
widens the sweep. At that setting (1,680 worlds) everything passed when this was
written.

What the check can't tell you:

- **Realised ROI equals its target by construction.** The generator solves
  each channel's effect size so the planned ROI is hit (`solve_beta`). For
  funnel models the target is long-run revenue per unit of spend, and the
  sampler divides by the value of a first-stage unit, so the long-run truth
  lands on it too (to 1e-6). The ROI check therefore tests the plumbing
  (targets, funnel value, word of mouth) and that the *input* ranges are
  sensible. It does not test whether response curves look like real ones.
  Marketplace is the exception (section 4).
- **Lift is the true effect, not an estimate.** Common random numbers give the
  exact KPI lost in the held-out geos. A real test would also carry noise.
- **Shapes are not checked against real series.** Seasonality, promo spikes,
  daily noise and lag shapes are assumed (`_a(...)` throughout). Nothing here
  says a simulated SaaS signup series looks like a real one, only that its
  totals and ratios are in plausible ranges.
- **The ranges were set alongside the generator.** The first probe found four
  problems, which were fixed in the generator rather than by widening ranges:
  1. DTC brands spent under 3% of revenue on media, so DTC `media_share` was
     raised to 0.25-0.6.
  2. App installs were cheaper incrementally than platforms report as
     attributed CPI, which is backwards. App-network ROI was lowered to a
     12-month ROAS of 0.2-1.5.
  3. A few QSR and retail worlds spent up to 30% of sales on media.
     `media_share` is now clamped so planned spend / revenue sits inside the
     documented band, and the QSR `media_share` was raised.
  4. With few geos, the per-geo baseline multipliers didn't average to 1, so
     the realised brand size missed the plan by up to 3x. Lab worlds now
     normalise them (D186).

  Two ranges *were* widened after the probe, and both are labelled:
  - The app incremental-CPI lower bound went from $0.5 to $0.3. Cheap Android
    installs in low-price markets do exist, but this one is a judgement call.
  - The marketplace supply-share lower bound went from 10% to 5% (assumed in
    any case).

## 2. Results (typical + any profiles, 40 seeds each, 80 worlds per model)

p5 / median / p95.

| model | media spend / revenue | mix | funnel | lift (4-week holdout) |
|---|---|---|---|---|
| DTC | 5.8% / 10.1% / 15.6% | digital 75% / 88% / 100% | n/a | 5.3% / 11.7% / 21.7% |
| omnichannel | 1.5% / 3.1% / 5.4% | offline 31% / 43% / 56% | online share drawn 10-35% | 0.8% / 2.2% / 4.3% |
| SaaS | 3.1% / 9.2% / 17.9% (3-year revenue) | digital 79% / 92% / 100% | signup→paid 2.6% / 9.0% / 23.7%; CAC payback 8.3 / 12.7 / 19.5 months | 0.9% / 2.4% / 6.7% |
| mobile app | 16% / 33% / 64% (12-month revenue) | digital 87% / 93% / 100% | incremental CPI $0.74 / $3.60 / $8.93 | 3.7% / 8.8% / 20.1% |
| B2B | 6.9% / 15.6% / 31.3% (3-year revenue) | digital 93% / 98% / 100% | lead→won 1.8% / 4.9% / 8.6% | 2.4% / 7.4% / 21.1% |
| marketplace | 2.7% / 5.5% / 10.0% | supply 11% / 22% / 35% | realised/target ROI 0.87 / 0.95 / 0.98 | 1.5% / 4.7% / 11.4% |
| QSR | 2.0% / 4.1% / 7.0% | offline 52% / 66% / 79% | n/a | 0.0% / 1.2% / 5.3% |

The pooled lift median is 4.4% across 545 holdouts. The online studies report
5-8% median among exposed users, and a one-channel geo holdout measured on the
whole KPI is diluted relative to that, so 4.4% sits where it should, a little
under them. Lifts are smallest where media is a small share of sales and spread
over many channels (omnichannel, QSR), which matches practice: those are the
businesses where a single-channel geo test struggles for power.

How the SaaS payback is computed: payback months = active months per paying
customer in 3 years / (long-run ROI × gross margin). The median of 12.7 months
sits a little under Benchmarkit's 14-18 months and well under KeyBanc's ~23.
The lab's SaaS companies are slightly more efficient than the surveyed median.
Raising the SaaS ROI ranges' lower ends would move them, but the per-world range
4-48 months and the median range 9-30 months both hold.

## 3. Sources

Channel ROI and media effectiveness:
- **profit_ability_2.** Thinkbox, Ebiquity, EssenceMediacom, Gain Theory:
  *Profit Ability 2* (UK, 2023/24).
  - Profit ROI per GBP over 24 months: average short-term 1.87, full 4.11.
  - By channel: TV 5.61 (linear 5.94), online video 3.86, generic search 3.52,
    paid social 3.20, audio 4.98, print 6.36.
  - These are profit ROIs. Revenue ROIs are higher by 1/margin, and our ranges
    use them loosely as revenue ROI (a known looseness).
  - https://www.thinkbox.tv/news-and-opinion/newsroom/profit-ability-2,
    https://ebiquity.com/news-insights/press/profit-ability-2-the-new-business-case-for-advertising/
- **big_chalk_2024.** Big Chalk via MediaPost (US, 2024). About 200 campaigns,
  gross profit ROI at a 30% margin. Implied revenue ROAS: linear TV ~2.1, CTV
  5.9, online video 6.9, display 7.6, social 7.9, retail media 8.2, streaming
  audio 10.7. Vendor-published.
  https://www.mediapost.com/publications/article/405552/
- **shapiro_2021.** Shapiro, Hitsch, Tuchman, *TV Advertising Effectiveness
  and Profitability*, Econometrica 2021. Median TV elasticity 0.014, and more
  than 80% of brands' TV is below break-even at the margin. This is why the TV
  range starts at 0.3.
  https://insight.kellogg.northwestern.edu/article/tv-advertising-is-usually-not-worth-it
- **meridian_prior.** Google Meridian's default ROI prior, LogNormal(0.2, 0.9):
  median 1.22, 80% between about 0.5 and 6.
  https://developers.google.com/meridian/docs/advanced-modeling/default-prior-distributions
- **blake_2015, simonov_2018, coviello_2017.** Brand search is close to zero
  incremental without competitors bidding (Blake, Nosko, Tadelis: organic
  recovers ~99.5% of traffic), 1-4% of clicks (Simonov, Nosko, Rao), and over
  half of paid brand traffic is lost when competitors bid (Coviello et al.).
  This gives the brand-search ROI range of 0.05-1.5, and is why brand search
  is mostly *caused* by other media in the lab (halos).
  https://faculty.haas.berkeley.edu/stadelis/BNT_ECMA_rev.pdf,
  https://business.columbia.edu/sites/default/files-efs/pubfiles/26238/competition_crowdout.pdf,
  https://cepr.org/voxeu/columns/experiment-estimate-effectiveness-branded-search-ads
- **robyn_adstock.** Robyn's documentation: weekly geometric decay TV 0.3-0.8,
  OOH/print/radio 0.1-0.4, digital 0-0.3. These are converted to daily
  half-lives. Robyn calls them rules of thumb.
  https://facebookexperimental.github.io/Robyn/docs/features/

Spend:
- **magna_2025.** Magna global ad forecast (June 2025): digital pure players
  73% of ad spend, traditional media 27%.
  https://www.adnews.com.au/news/magna-pure-play-digital-driving-ad-spend
- **wpp_tyny_2025.** WPP Media, *This Year Next Year* (Dec 2025): TV ~15% of
  global ad revenue, search ~21%, retail media ~16%.
  https://www.wppmedia.com/news/campaigns-report-this-year-next-year-december-2025
- **gartner_cmo_2025.** Gartner CMO Spend Survey 2025: marketing is 7.7% of
  revenue and paid media 30.6% of that, so paid media is about 2.4% of revenue
  for large firms. The omnichannel band of 0.5-10% is centred near it.
  https://www.gartner.com/en/newsroom/press-releases/2025-05-12-gartner-2025-cmo-spend-survey-reveals-marketing-budgets-have-flatlined-at-seven-percent-of-overall-company-revenue
- **saas_barometer_2025.** B2B SaaS marketing is 9-13% of revenue.
  https://thesaasbarometer.substack.com/p/2025-b2b-saas-marketing-benchmarks
- **census_ecommerce.** US Census Bureau: about 16% of US retail sales online
  (2024). This gives the omnichannel online-share range of 10-35%.

Lift tests:
- **gordon_2019.** Gordon, Zettelmeyer, Bhargava, Chapsky, Marketing Science
  2019: 15 Facebook lift studies, checkout lift median ~7%.
  https://www.kellogg.northwestern.edu/faculty/gordon_b/files/kellogg_fb_whitepaper.pdf
- **gordon_2022.** Gordon, Moakler, Zettelmeyer: 663 Facebook experiments,
  median lower-funnel lift 5%.
- **johnson_2017.** Johnson, Lewis, Nubbemeyer: 432 display experiments,
  median conversion lift 8%.
- **lewis_rao_2015.** Lewis and Rao, QJE 2015: ad effects are small relative to
  sales noise. Not a range, but the reason lifts of a few percent are the
  realistic case.

Funnels, retention, payback:
- **lenny_2023.** Lenny Rachitsky with OpenView and Pendo: freemium self-serve
  3-5% good and 6-8% great; free trial 8-12% good and 15-25% great. The lab
  draws freemium 1.5-8% and trial 8-25%.
  https://lennysnewsletter.com/p/what-is-a-good-free-to-paid-conversion
- **revenuecat_2026.** RevenueCat, *State of Subscription Apps* (2025 data):
  download→paid within 35 days is 2.1% for freemium and 10.7% for hard
  paywalls, and most trials run 3-9 days. Early churn is heavy.
  https://www.revenuecat.com/state-of-subscription-apps/
- **openview_plg_2023.** OpenView Product Benchmarks (2023): free-to-paid
  conversion for self-serve freemium products is typically 3-5%, and few are
  above 10%. Activation is the main lever.
- **chartmogul_churn.** ChartMogul: SMB SaaS median monthly logo churn is 6.1%
  under $25 ARPA, and under 3.5% counts as good below $100 ARPA.
  https://chartmogul.com/blog/good-customer-churn-rate/
- **benchmarkit_payback.** Benchmarkit 2023-2026: median CAC payback 14-18
  months; ~9-11 months under $5k ACV; 22-24 months for $50k+ ACV.
  https://getaleph.com/answers/cac-payback-period-saas-2026 (aggregator)
- **keybanc_payback.** KeyBanc / Sapphire SaaS survey (2022): median CAC
  payback ~23 months.
- **ebsta_2024.** Ebsta and Pavilion (2024): median win rate ~21%, and an
  84-day sales cycle for deals over $100k.
  https://ebsta.com/wp-content/uploads/2024/07/H1-Update-2024-B2B-Sales-Benchmarks.pdf
- **first_page_sage.** MQL→SQL ~13% on average, 13-51% by channel, via
  aggregators. https://prospeo.io/s/b2b-saas-funnel-conversion-benchmarks

Mobile:
- **adjust_att_2025.** ATT opt-in ~35% of users shown the prompt.
  https://www.adjust.com/blog/att-opt-in-rates-2025
- **appsflyer_att.** ATT opt-in ~50% among apps that show it.
  https://www.appsflyer.com/company/newsroom/pr/att-data-findings

  Platform-report coverage is drawn between the two (0.25-0.7).
- **cpi_aggregators.** CPI iOS ~$3.6, Android ~$1.2, from AppsFlyer-based
  aggregators. Higher outside games.
  https://thesocialoutline.com/blog/mobile-app-cpi-benchmarks-2026

## 4. Business models and their main ranges

`business.py` is the source of truth. Every range there carries its basis. The
main ones:

- **DTC e-commerce** (KPI revenue): annual budget $0.5M-$40M (log),
  media share of revenue 25-60%, Black Friday lift 30-100%, 1-4 site-wide sales
  a year. Social, generic search and brand search are always bought; display,
  affiliate, video, audio, TV and OOH are optional. Halos from awareness media
  to brand search have strength 0.1-0.6. All assumed apart from channel ROI
  and adstock.
- **Omnichannel retail** (KPI total sales; online sales is a share stage):
  budget $10M-$200M. TV, social, search and retail media are always bought.
  Online share 10-35% (sourced). Digital tilts sales online by 0-30%. There are
  price and holiday controls, an unobserved weather driver, and a store-network
  level shift.
- **SaaS** (KPI signups):
  - funnel: signups → paid (freemium 1.5-8%, geometric lag 20-120 days; or
    trial 8-25%, Erlang lag 7-30 days) → cohort revenue at ARPU $10-150 a month
    (log);
  - churn: early 10-35%, monthly 1.5-6% (sourced);
  - word of mouth: 0.5-4 referrals per paying user;
  - reporting lags: paid conversions confirmed 0-14 days late, billing 0-35
    days;
  - market: up to 60 real countries (weak geo signal);
  - long-run ROI 0.3-4 by channel, anchored on CAC payback.
- **PLG freemium software** (`plg`, KPI signups; D232):
  - funnel: signups → activated (publishes a public profile, 25-65%, assumed) →
    paid (1.5-6% of signups, sourced: lenny_2023, openview_plg_2023; lag 14-75
    days) → cohort revenue at AUD 6-30 a month, with monthly churn 3-7%
    (sourced);
  - growth loop: each activated profile brings signups, with viral coefficient
    k 0.2-0.7 and a lag of 20-120 days (both assumed). Most signups are organic
    (realism check: 60-99%). A paid signup is worth its direct value times
    1 / (1 - k) in the long run, and the truth splits the two per channel (D230);
  - paid media AUD 100k-400k a month (assumed). Paid budgets grow with the
    business at `growth_confounding` 0-1.5 times its trend (assumed; D233);
  - markets: US markets, New York first. One billboard flight runs in New York
    only, for 90-240 days, starting a quarter to a half into the history.
    Activation events are three-day spikes 3-12 times a year in the three largest
    markets. Organic social spends steadily (D231);
  - long-run ROI 0.1-3.5 by channel, anchored on CAC payback; brand search
    0.05-1 (sourced: blake_2015, simonov_2018).
- **Mobile app** (KPI installs):
  - funnel: installs → payers (1-11%, Erlang 3-9 days; sourced) → revenue at
    $5-20 a month;
  - churn: early 30-55% (sourced), monthly 6-15%;
  - platform reports: ATT-limited coverage 25-70%, claims of organic installs
    2-30%, small counts suppressed below 0-10;
  - 12-month ROI 0.2-1.5 per network.
- **B2B lead generation** (KPI leads):
  - funnel: leads → SQLs (10-40%, 5-30 days) → won (12-30%, 30-150 days;
    sourced) → revenue at ACV $5k-$100k (log), with monthly churn 0.5-2%;
  - small, overdispersed lead counts; CRM lag 0-30 days.
- **Marketplace** (KPI bookings):
  - bookings = demand × (supply / mean supply)^e, with e 0.2-0.8;
  - paid supply acquisition brings 10-40% of supply;
  - net revenue per booking $3-40 (log).

  Everything here is assumed. We found no public benchmark for two-sided
  elasticities. The KPI is concave in media, so demand channels' realised ROI
  lands 2-18% under target (Aumann-Shapley attribution of a concave surface).
  The realism test allows 20% for this model only.
- **QSR / local** (KPI transactions): national TV plus local radio, OOH and
  social that flight per market (40-80% of markets on air at a time), with
  local budgets that differ a lot by market. Ticket $9-15, limited-time offers
  every quarter, weather. The ticket and offer sizes are assumed.

Data profiles (`PROFILES`) vary the data side independently of the business:
- `any`: the brief's full grid, as follows:
  - history 6 months-3 years, 1-200 geos, 3-15 channels;
  - spend variation, collinearity up to 0.95, demand-following share and
    elasticity, ROI spread;
  - carryover and saturation multipliers;
  - 0-2 tracking breaks and 0-3 KPI gaps.
- `typical`, `clean`, `small`, `large` and `hard` narrow that grid.

## 5. Known gaps

- ROI ranges mix profit ROI (Profit Ability 2) with implied revenue ROAS (Big
  Chalk). We take the union, read loosely as revenue ROI. A careful version
  would separate gross-margin assumptions per business model.
- No public data was found for: QSR tickets and franchise ad-fund shares
  (the 1-12% band is assumed), marketplace elasticities, supply-side ROI,
  privacy-threshold levels, halo strengths, and media's share of the KPI for
  any model. These are judgement calls.
- Response curves (Hill or Michaelis-Menten half-saturation 0.6-1.8× mean
  spend, slopes 0.8-2) are not benchmarked.
- Long-run truth stops at `long_run_days` and includes the lag tail of
  conversions after the last day, but not adstock carryover from spend in the
  last days.
- Realised counts are drawn independently per stage around their expected
  values. In a real funnel, a lucky day of signups makes a lucky week of
  conversions later.
