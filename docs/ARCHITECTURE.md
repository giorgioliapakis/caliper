# Caliper v2: Architectural Overhaul, Research Loop & Agent-Native Packaging

> **Status:** Active overhaul plan (starts at D712). Supersedes the v1 autopilot queue (`docs/AUTOPILOT.md`).
> **Principle:** Optimize for real marketing-decision value, not synthetic benchmark gaming. No real brand or company names appear in this repository.

---

## 1. Diagnosis of v1 (Why We Are Overhauling)

Caliper v1 achieved strong systems engineering: a 30x–150x faster Rust port of Google Meridian (`engine/core`), `1e-9`–`1e-12` Rust ports of Google `meridian-geox`, Meta `GeoLift`/`augsynth`, and `trimmed_match` (`engine/geo`), PSIS-LOO stacking (`engine/loo`), replayable manifests, and an agent-safe approval flow.

However, the statistical and product loop stalled at a local minimum:

1. **Single rigid model + 25x post-hoc widening (`cover-5`):** Instead of fixing structural misspecification (regional growth trends, endogenous demand-following spend, delayed effects, funnel halos), v1 froze Meridian 2.1 and applied a synthetic-fitted widening table. Intervals reached **25.6x median width** (88x on the demo brand), making nearly every channel "not decision-ready" and capturing only **13%** of available budget-replan gains (Exam Attempt 5, `R2`).
2. **Confident bias causes real losses:** Post-hoc guards (`loss_guard`, `D678–D679`) stopped **0 of 5** real holdout losses >5% because the model was *confidently wrong* on under-credited channels (e.g., marketplace supply acquisition, generic search).
3. **Single-model VOI cannot beat random (`D641–D643`):** Within a brand, single-model posterior variance has `+0.07` rank correlation with true error because causal bias dominates sampling variance.
4. **Hand-coded Rust gradients blocked ML research:** Changing a model equation required rewriting manual reverse-mode calculus in `engine/core/src/model.rs`, pushing 63 autonomous sessions into building post-hoc warnings and lookup tables rather than better causal models.
5. **Simulator circularity & repo bloat:** All recalibration tables were fitted on `caliper_sim`; on outside generators (`pmx`, `sgw`), trust grades had an inverted correlation (`-0.13`). Over 310 MB of raw JSON/NPZ dumps were committed in `bench/`.

---

## 2. What 10x–100x Speed Actually Unlocks (v2 Statistical Architecture)

Running 100 fits of the *same* misspecified model does not create causal identification. Running **20–50 structurally distinct fits + semi-synthetic checks** in the time Meridian takes for 1 fit unlocks five capabilities:

### 2.1 Proper Scoring Rules (No More Coverage-at-Any-Width)
Every model change in v2 is scored on **proper scoring rules** that reward both honesty and sharpness simultaneously:
- **Winkler Interval Score** (at $\alpha = 0.10$, in log-ROI space): penalizes width *and* misses proportionally. A 25x interval gets crushed even with 95% coverage.
- **Log-ROI CRPS** (Continuous Ranked Probability Score) on posterior draws.
- **Realized Decision Regret** under realistic budget constraints (both mean regret and tail loss).
- **Raw posterior calibration** (post-hoc widening multipliers are **banned** during model R&D so improvements must come from the model itself).

### 2.2 Structural Model Fixes (Priority Order)
1. **Per-region trends (`geo_trend`):** Add a hierarchically shrunk, geo-centered linear time basis (`xi_trend ~ HalfNormal(scale)`) to the per-geo basis (`engine/core` already supports arbitrary `(T, P)` shrunk per-geo bases with exact gradients). Directly targets the **1.8x media over-credit** measured in sparring family `RT` (`D703–D704`) and regional competitor shocks (`CE`).
2. **Causal Specification Multiverse + PSIS-LOO Stacking (`caliper.multiverse`):** Fit a compact, scientifically motivated grid of structural specs (e.g., baseline knots + per-region trend on/off, `max_lag=8` vs `16`, geo-seasonality on/off, sceptical vs default ROI prior), weight them via PSIS-LOO stacking (`engine/loo`), and decompose each channel's uncertainty into:
   - **Within-model sampling uncertainty** (data noise)
   - **Between-model structural sensitivity** (how much ROI moves across plausible causal assumptions)
3. **Bias-Aware Experiment Ranking (v2 VOI):** Rank channels for geo testing by **spend-weighted structural disagreement + confounding risk**, priced by `engine/geo` power/MDE simulations—replacing single-model posterior variance VOI.
4. **Semi-Synthetic Spike-In Validation (`caliper.spikein`):** Take any brand's actual dataset (synthetic today, real brand tomorrow), inject a known synthetic geo-lift / channel signal into the real panel's residuals, refit, and measure exact recovery on *that brand's* noise, seasonality, and regional structure. Works on real brands with zero simulator circularity.
5. **Engine-Neutral Response Interface + PyMC/JAX R&D Tier:** Decouple planner/scenarios/multiverse from Meridian parameter names via a generic counterfactual interface (`spend_plan -> posterior KPI draws`). Prototype harder structural features—endogenous-spend control functions (`BudgetModelEffect`), delayed/Weibull adstock, slope-based lift likelihoods ($\Delta y$ at $x$), and Pathfinder/adaptive MCMC initialization—in PyMC+`nutpie`/JAX first, porting to Rust only what wins on proper scoring rules.

---

## 3. Product Packaging: Inputs, Entry Points, Outputs & MCP Architecture

Caliper is packaged as an **agent-native marketing measurement runtime** with four clean entry points over one deterministic core:

```
Inputs (Data Contract Folder + Optional Intake)
  ├── media_daily.{parquet,csv}      (date, geo, channel, spend, [impressions])
  ├── kpi_daily.{parquet,csv}        (date, geo, kpi — missing = unobserved, never 0)
  ├── geos.{parquet,csv}             (geo, population)
  ├── channels.{parquet,csv}         (channel, [role: awareness|capture|...])
  ├── controls_daily.{parquet,csv}   (optional: price, promos, holidays, demand proxy)
  ├── experiments.{parquet,csv}      (optional: geo tests / lift studies with dates & SE)
  └── context/intake.yaml            (optional: ROI targets, budget caps, fixed channels)
            │
            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │                 Caliper Deterministic Core                           │
  │  Rust: engine/core, engine/geo, engine/loo, engine/diag             │
  │  Python: multiverse stacking, spike-in validator, planner, guard    │
  │  Storage: replayable RunManifests + frozen data snapshots           │
  └─────────────────────────────────────────────────────────────────────┘
            │
   ┌────────┼──────────────────┬───────────────────────┐
   ▼        ▼                  ▼                       ▼
1. MCP    2. CLI          3. Standalone Geo       4. Approval UI
Server    (caliper --json)  Library (engine/geo)    (Next.js app/)
```

### 3.1 Entry Points
1. **MCP Server (`caliper mcp`) — Primary Marketer & Agent Interface:**
   Marketers attach Caliper to their AI agent (Claude, Cursor, or a growth agent). The MCP server enforces strict agent-only auth (agents can read, diagnose, simulate, design tests, and *propose*; humans approve).
   - **Query & Decision Tools:** `channel_roi`, `data_health`, `what_changed`, `recommend_test`, `design_test`, `test_status`, `trust_report`, `propose`, `proposal_status`.
   - **Architectural Self-Awareness & Model Optimization Tools (new in v2):** `diagnose_model` inspects the latest fit, data warnings, convergence diagnostics, and structural sensitivity, and returns a structured optimization plan explicitly split into:
     - **`agent_executable`:** Actions the agent can run right now via Caliper (e.g., enable `geo_trend`, run a multiverse structural check, run a semi-synthetic spike-in check, design a geo holdout, draft a budget proposal).
     - **`human_or_external_required`:** Actions the agent *cannot* perform inside Caliper (e.g., export missing ad accounts, pull a promotion/pricing calendar, add an organic demand proxy for Brand Search, fix a tracking break on a specific date, launch a 4-week geo holdout in ad platforms).
2. **CLI (`caliper ... --json`):** Every command returns the standard `{ok, data, warnings, errors, next_steps}` envelope and records a replayable `RunManifest`.
3. **Standalone Geo-Experimentation Package (`engine/geo`):** Zero-R, zero-JAX unified GeoLift + Meridian GeoX + Trimmed Match + Ratio engine.
4. **Human Approval & Monitoring UI (`app/`):** Thin authenticated dashboard for reviewing channel intervals, trust grades, running experiments, and approving/rejecting agent proposals.

### 3.2 Outputs
- **For Agents:** Structured JSON envelopes with intervals, structural-vs-sampling uncertainty breakdown, decision-readiness flags, caveats, and typed optimization actions.
- **For Marketers:** Plain-English `report.md` + static SVG charts (`roi.svg`, `contribution.svg`) + `predictions.json` (checked prospectively against future data via `caliper check`).
- **For Auditability:** Immutable `RunManifest`s verifiable with `caliper replay <run_id>`.

---

## 4. Recursive Self-Improvement Loop (v2 Protocol)

Every autonomous research iteration follows this traceable loop:
1. **Hypothesize** a structural model, inference, or decision improvement (logged in `DECISIONS.md` with pre-registered proper-scoring criteria before running).
2. **Score** against the baseline using **Winkler Interval Score**, **log-ROI CRPS**, **median |log error|**, **convergence rate**, and **realized decision regret** across:
   - Normal worlds (no-harm check)
   - Targeted failure families (e.g. `RT` regional trends, `DE2` delayed effects, `CE` competitor entry)
   - Outside generators (`pmx`, `sgw`) and semi-synthetic spike-ins
3. **Adopt only if it improves proper scores / decision value without degrading normal worlds.** Never loosen tolerances; never substitute post-hoc widening for model accuracy.
4. **Ship & Verify:** Add unit/integration tests, run `cargo test` + `pytest` + `ruff`, update `DECISIONS.md` and `PROGRESS.md`, and commit cleanly.

---

## 5. Phased Execution Roadmap

- **Phase 1 (Now):**
  - `geo_trend` (shrunk per-region linear trend) in `caliper_rust.py` + controlled benchmark on Normal, `RT`, `CE`, and `pmx`/`sgw` worlds using proper scoring rules.
  - `caliper.multiverse` module: proper scoring rules (Winkler Interval Score, CRPS), structural multiverse fitting + PSIS-LOO stacking, within-vs-between uncertainty decomposition, and bias-aware experiment ranking.
  - `caliper.spikein` module: semi-synthetic geo-lift / channel spike-in validator that runs on any dataset.
  - `diagnose_model` MCP tool: architectural self-awareness separating `agent_executable` vs `human_or_external_required` optimizations.
- **Phase 2 (Next):**
  - Engine-neutral counterfactual response interface (`spend_plan -> draws`) so planner, scenarios, and multiverse work across Rust, PyMC+`nutpie`, and JAX/NumPyro.
  - Structural fixes in PyMC+`nutpie`: endogenous-spend control function for capture channels, delayed/Weibull adstock, slope-based lift-test likelihood ($\Delta y$ at $x$).
  - MCMC convergence fix (Pathfinder/ADVI warm-start or adaptive `eta_m` reparameterization to eliminate the ~20% stuck-chain failures).
- **Phase 3 (Before Real Brand Onboarding):**
  - Calibrate `engine/geo` TBR/Trimmed Match intervals (fix upstream 61% coverage via placebo/conformal calibration).
  - Prune `bench/` 310 MB git bloat and retire dead v1 scaffolding (`cover-5` widening fallback, `brand twin` accuracy code) once multiverse + structural fixes outperform them on proper scoring rules.
  - Run private real-brand pilot (semi-synthetic spike-in + held-out real geo-test prediction).
