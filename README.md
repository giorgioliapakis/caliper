# Caliper

Open-source marketing measurement built in Rust and Python, designed from the ground up for AI agents to run locally on a laptop without a GPU.

Traditional marketing mix models (Meridian, PyMC, Robyn) and geo-experiment tools (GeoLift, GeoX) were built for human data scientists running 15 to 60 minute jobs in notebooks or on cloud GPUs. Caliper ports the core Bayesian MMM and geo-experiment math into **Rust**, cutting runtimes to seconds on a normal MacBook CPU.

That speed changes how measurement works. Instead of running one slow model and hoping it is right, an AI agent can validate your data, check for unexplained spikes, run a planted-truth test, compare 4 competing models, simulate next quarter's budget, and design your next geo holdout in a single real-time session.

## Why Rust + Agent-Native

* **Real-time on a Mac (no GPU, no R, no JAX):** Full geo-level MMM fits run in 10 to 40 seconds on CPU. Geo holdout designs, causal readouts, anomaly checks, and budget simulations run in under 1 to 3 seconds.
* **Built for AI agents to drive:** Every CLI command supports `--json` with a strict output envelope (`ok`, `data`, `warnings`, `errors` with fix hints, and `next_steps`). Includes a 13-tool **MCP server** (`caliper mcp`) and 14 ready-to-use agent skills.
* **Agents propose, humans approve:** Safety caps live in `caliper.toml` (read-only to agents). Agents can diagnose models, run budget what-ifs, design experiments, and draft proposals, but cannot push live ad-account changes without human approval.
* **Honest about uncertainty:** Every channel gets a 90% range, a model-risk score showing whether results depend on fragile assumptions, and a built-in truth check (`spikein`) on your own data before anyone moves budget.

> **Status:** Validated on simulated brands and independent synthetic benchmarks. Every benchmark result, including misses and null results, is documented in [`docs/SCORECARD.md`](docs/SCORECARD.md).

## What Caliper Includes

| Tool | What It Does | Typical Speed (Mac CPU) |
|---|---|---|
| **Rust MMM (`engine/core`)** | Geo-level Bayesian MMM ported from Google Meridian (adstock, diminishing returns, regional trends, partially-pooled channel `changepoints`, and geo-experiment calibration) | 10-40s |
| **Rust Geo Experiments (`engine/geo`)** | Design 2-cell, multi-cell (holdout + scale-up), or rotating pulsed geo tests; track post-test cooldown carryover; detect halo/spillover on secondary KPIs; read out with `TBR_HAC`, Synthetic Diff-in-Diff, GeoLift, and Trimmed Match | Under 1-3s |
| **Budget Simulator, VOI & Playbooks** | Test flat, cut, or increased quarterly budgets with downside risk (`p20`), compute net expected dollar Value of Information (`voi-roadmap`), and simulate conditional Q1 -> Q2 contingency playbooks (`playbook`) | Under 1s |
| **Built-In Trust Checks & Self-Improvement** | Compare competing models (`multiverse`), run planted-truth checks (`spikein`) and a spend-share Blind-Spot Map (`blindspot`), flag KPI spikes (`anomalies`), screen covariates with a mediator guard (`screen-controls`), track time-varying ROI (`tv-roi`), model lagged `trial -> paid` funnels (`caliper.funnel`), and auto-tune specs out-of-sample (`iterate`) | 1-45s (no database needed) |
| **Optional PyMC-Marketing Engine** | Run PyMC-Marketing locally (via Rust `nutpie`) as a second independent engine behind the exact same budget simulator | 3-8 min (no GPU needed) |
| **Agent & Approval Layer** | 19-tool MCP server (`caliper mcp`), JSON CLI, 14 agent skills, scheduled refresh + Slack alert template (`examples/scheduled-refresh/`), and a Next.js approval UI (`app/`) | Real-time |

## Quickstart (Local, No Database Needed)

Requirements: [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/).

```bash
git clone https://github.com/giorgioliapakis/caliper.git && cd caliper
uv sync --all-groups
make engine

# Generate a simulated 51-state demo brand
uv run caliper-sim export --world us_dtc --out data/demo/us_dtc --end yesterday

# 1. Check data hygiene (missing days, unmapped regions, paused channels)
uv run caliper data validate data/demo/us_dtc --json

# 2. Flag unexplained national and regional KPI spikes (<1s)
uv run caliper anomalies data/demo/us_dtc --json

# 3. Plant a fake channel with known ROI to verify the model can recover truth on your data
uv run caliper spikein data/demo/us_dtc --json

# 4. Compare 4 competing models to see which channels are reliable vs. need a geo test
uv run caliper multiverse data/demo/us_dtc --json
```

## Connecting an AI Agent (MCP + Workspaces)

For saved workspaces, full reports, geo-experiment tracking, budget proposals, and the MCP server:

```bash
docker compose up -d --wait
uv run caliper db migrate
uv run caliper workspace create demo --admin you@example.com   # prints token once
uv run caliper report data/demo/us_dtc -w demo --token <token>
```

Start the MCP server for Claude, Cursor, Codex, or any MCP-compatible agent:

```bash
CALIPER_TOKEN=<agent-token> uv run caliper mcp
```

Available MCP tools: `channel_roi`, `data_health`, `what_changed`, `trust_report`, `recommend_test`, `design_test`, `test_status`, `propose`, `proposal_status`, `diagnose_model`, `run_multiverse`, `run_spikein`, `detect_anomalies`, `improve_model`, `screen_controls`, `time_varying_roi`, `voi_roadmap`, `blindspot_map`, `contingency_playbook`.

## Bringing Your Own Data (CSV or Parquet)

Caliper has no brittle warehouse connectors or third-party cloud dependencies. Export 4 to 6 plain **CSV or Parquet** files from Snowflake, BigQuery, Hex, Postgres, or spreadsheets into one local folder alongside a small `dataset.yaml` config (schemas in [`contracts/schemas/`](contracts/schemas/)):

| File (`.csv` or `.parquet`) | Columns | Required |
|---|---|---|
| `media_daily` | `date, geo_id, channel_id, spend` (optional `impressions`) | Yes |
| `kpi_daily` | `date, geo_id, value` (missing rows are treated as unobserved, never zero) | Yes |
| `geos` | `geo_id, population` | Yes |
| `channels` | `channel_id` | Yes |
| `controls_daily` | Product launches, pricing changes, promos, holidays, or organic demand proxies | No |
| `experiments` | Past geo holdout results (dates, lift or ROI, standard error) used to calibrate the model | No |

## Optional: Local PyMC-Marketing Engine

Install PyMC-Marketing alongside the default Rust engine:

```bash
uv sync --all-groups --inexact --package caliper-adapters --extra pymc
make engine
```

Both engines plug into the same budget simulator and risk-adjusted optimizer (`caliper.engines.response`).

## Docs and Licenses

* Architecture overview: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
* Benchmark scorecard: [`docs/SCORECARD.md`](docs/SCORECARD.md)
* Worked example report: [`docs/worked-example.md`](docs/worked-example.md)
* PyMC-Marketing comparison: [`docs/PYMC-PARITY.md`](docs/PYMC-PARITY.md)
* Contributing and security: [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md)

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`LICENSES/`](LICENSES/)). Builds on prior work from [Google Meridian](https://github.com/google/meridian), [PyMC-Marketing](https://github.com/pymc-labs/pymc-marketing), [nuts-rs](https://github.com/pymc-devs/nuts-rs), [meridian-geox](https://github.com/google/meridian-geox), [Meta GeoLift](https://github.com/facebookincubator/GeoLift), [augsynth](https://github.com/ebenmichael/augsynth), [trimmed_match](https://github.com/google/trimmed_match), and Synthetic Difference-in-Differences (Arkhangelsky et al. 2021).
