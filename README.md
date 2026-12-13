# Caliper

Open-source, agent-native marketing measurement in Rust and Python: a fast Bayesian Marketing Mix Model (MMM), a unified geo-experimentation suite, local PyMC-Marketing (`nutpie`) support, and an MCP server for AI agents.

> **Status:** Validated on simulated and independent synthetic benchmarks (`docs/SCORECARD.md`), including `1e-9`–`1e-12` parity oracles against Google Meridian, `meridian-geox`, Meta `GeoLift`, `trimmed_match`, and `arviz-stats`. Every result — including failures and nulls — is reported in [`docs/SCORECARD.md`](docs/SCORECARD.md).

---

## What Caliper Includes

| Component | What It Does | Speed / Parity |
|---|---|---|
| **Fast Rust MMM (`engine/core`)** | Meridian-style geo-hierarchical Bayesian MMM (adstock + Hill saturation + shrunk per-region trends `geo_trend`) on `nuts-rs` | **4–15s** on laptop CPU (**12x–150x** faster than Meridian) |
| **Local PyMC-Marketing (`caliper.engines.pymc_local`)** | Optional local PyMC-Marketing + `nutpie` (Rust `nuts-rs`) with partially-pooled geo priors behind one engine-neutral `ResponseSurface` | Runs locally on CPU, zero GPU required |
| **Unified Rust Geo Experiments (`engine/geo`)** | Google `meridian-geox` (TBR), **`TBR_HAC`** (autocorrelation/selection-robust, 85.5% cov vs 61% upstream), Meta `GeoLift`/ASCM, **`SYNTHDID`** (Synthetic Diff-in-Diff, 87.5% cov), Google `trimmed_match`, `matched_markets`, `ratio` | **227x** faster than R `GeoLift`; zero R or JAX needed |
| **Quant Diagnostics & Multiverse** | `caliper multiverse` (PSIS-LOO stacking + structural sensitivity), `caliper spikein` (planted-truth check on your own data), `caliper anomalies` (fast national + per-geo residual z-scores) | Seconds on laptop CPU, **zero Postgres required** |
| **Agent & Governance Layer** | 13-tool **MCP server (`caliper mcp`)** with `diagnose_model` (separating agent-executable vs. human/external actions), JSON-envelope CLI, 14 agent skills, and a Next.js human-approval UI (`app/`) | Deterministic math; agents propose, humans approve |

---

## Quickstart (Zero-Database Standalone Mode)

Requirements: [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/).

```bash
git clone https://github.com/giorgioliapakis/caliper.git && cd caliper
uv sync --all-groups
make engine

# Generate a simulated 51-state demo brand in the canonical data contract
uv run caliper-sim export --world us_dtc --out data/demo/us_dtc --end yesterday

# 1. Validate data hygiene (missing KPIs, spend units, regional trends, tracking shifts)
uv run caliper data validate data/demo/us_dtc --json

# 2. Detect unexplained national and per-geo KPI anomalies (<1s)
uv run caliper anomalies data/demo/us_dtc --json

# 3. Semi-synthetic spike-in check (proves recoverability directly on this panel)
uv run caliper spikein data/demo/us_dtc --json

# 4. Causal multiverse (PSIS-LOO stacking + structural sensitivity + geo-test priority)
uv run caliper multiverse data/demo/us_dtc --json
```

---

## Full Workspace, Reports & MCP Server

For persistent workspaces, replayable runs, geo-test tracking, the MCP server, and the human-approval web UI:

```bash
docker compose up -d --wait
uv run caliper db migrate
uv run caliper workspace create demo --admin you@example.com   # prints token once
uv run caliper report data/demo/us_dtc -w demo --token <token>
```

Connect an AI agent over stdio MCP:

```bash
CALIPER_TOKEN=<agent-token> uv run caliper mcp
```

Available MCP tools: `channel_roi`, `data_health`, `what_changed`, `trust_report`, `recommend_test`, `design_test`, `test_status`, `propose`, `proposal_status`, `diagnose_model`, `run_multiverse`, `run_spikein`, `detect_anomalies`.

---

## Input Data Contract

Caliper reads one folder of Parquet or CSV files plus `dataset.yaml` (JSON Schemas in [`contracts/schemas/`](contracts/schemas/)):

| Table | Contents | Required |
|---|---|---|
| `media_daily` | `date, geo_id, channel_id, spend` (optional `impressions`) | Yes |
| `kpi_daily` | `date, geo_id, value` (missing rows are unobserved, never zero) | Yes |
| `geos` | `geo_id, population` | Yes |
| `channels` | `channel_id` | Yes |
| `controls_daily` | Exogenous controls: promos, pricing, launches, holidays, demand proxies | No |
| `experiments` | Past geo holdouts or lift studies with dates, lift/ROI, and SE | No |

---

## Optional Local PyMC-Marketing Engine

Install PyMC-Marketing + `nutpie` alongside the Rust engine:

```bash
uv sync --all-groups --inexact --package caliper-adapters --extra pymc
make engine
```

Both `CaliperResponseSurface` (Rust) and `PyMCResponseSurface` (`caliper.engines.pymc_local`) implement the same engine-neutral `ResponseSurface` protocol (`caliper.engines.response`), including group-constrained (`GroupCap`) risk-adjusted budget optimization.

---

## Documentation & Prior Art

* Architecture & v2 design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
* Honest benchmark scorecard (wins, failures, and nulls): [`docs/SCORECARD.md`](docs/SCORECARD.md)
* Worked example report: [`docs/worked-example.md`](docs/worked-example.md)
* PyMC-Marketing feature comparison: [`docs/PYMC-PARITY.md`](docs/PYMC-PARITY.md)
* Contributing & security: [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md)

### Attribution & Licenses
Licensed under **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`LICENSES/`](LICENSES/)). Builds on prior art from:
* [Google Meridian](https://github.com/google/meridian) (Apache-2.0)
* [PyMC-Marketing](https://github.com/pymc-labs/pymc-marketing) (Apache-2.0) and [nuts-rs](https://github.com/pymc-devs/nuts-rs) (MIT)
* [meridian-geox](https://github.com/google/meridian-geox) (Apache-2.0), [Meta GeoLift](https://github.com/facebookincubator/GeoLift) (MIT), [augsynth](https://github.com/ebenmichael/augsynth) (MIT), [trimmed_match](https://github.com/google/trimmed_match) (Apache-2.0), and Synthetic Difference-in-Differences (Arkhangelsky et al. 2021, BSD-3-Clause reference).
