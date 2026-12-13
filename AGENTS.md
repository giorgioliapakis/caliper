# Agent Instructions

Caliper is an open-source marketing measurement engine (Rust + Python + MCP + Next.js approval UI).

## Layout

| Path | What |
|---|---|
| `engine/` | Rust workspace: `core` (MMM), `diag`, `geo` (TBR, GeoLift, Trimmed Match, SYNTHDID, Ratio), `loo`, `sbc`, `screen`, `voi`, `worlds`, `py` (PyO3 module `_caliper_engine`) |
| `service/` | Python package `caliper`: CLI, contracts, data validate/load, db (Alembic), multiverse, spikein, anomalies, engines (`caliper`, `pymc-local`), API/MCP |
| `sim/` | `caliper_sim`: deterministic simulated marketing worlds and `caliper-sim export` |
| `adapters/` | `caliper_adapters`: optional reference adapters (Meridian, PyMC-Marketing) |
| `oracles/` | Numerical parity tests and `tolerances.toml` |
| `contracts/schemas/` | Exported JSON Schemas (run `make schemas` after contract edits) |
| `app/` | Next.js human-approval and monitoring UI |

## Common Commands

```bash
uv sync --all-groups && make engine
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
uv run ruff check . && uv run caliper contracts export --check && uv run pytest
```

## Contracts & Safety Rules

- Every CLI command supports `--json` and returns `{envelope_version, ok, data, warnings, errors, next_steps}`.
- After changing any contract in `service/src/caliper/contracts/`, run `make schemas`.
- Never use real credentials or call live ad-platform APIs.
- Agents act through agent tokens only and can only propose changes; humans approve.
- Never weaken oracle tolerances or skip tests.
