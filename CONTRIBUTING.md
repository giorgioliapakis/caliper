# Contributing to Caliper

Thank you for contributing to Caliper.

## Development Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs/) (MSRV 1.90), Docker (for Postgres-backed tests), and Node/pnpm (for `app/`).

```bash
uv sync --all-groups
make engine
```

## Running Checks

```bash
# Rust
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Python
uv run ruff check .
uv run ruff format --check .
uv run caliper contracts export --check
uv run pytest
```

## Principles

- **Deterministic math:** Every number reported to a user comes from deterministic, tested code and a replayable `RunManifest`.
- **Proper scoring rules:** Model improvements are evaluated on strictly proper scoring rules (Winkler interval score, CRPS, realized decision regret) rather than coverage-at-any-width.
- **No silent tolerance loosening:** Oracle parity tests in `oracles/` enforce exact numerical agreement with upstream references (`oracles/tolerances.toml`).
- **Schema sync:** After modifying any Pydantic contract in `service/src/caliper/contracts/`, run `make schemas` and commit `contracts/schemas/`.
- **No private data:** Never commit real brand data, credentials, or API tokens.
