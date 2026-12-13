# Common tasks. Agents: every target is non-interactive.
export CARGO_BUILD_JOBS ?= 6

.PHONY: setup up down migrate engine test test-py test-rust lint app-check schemas check ci demo atlas atlas-plan

setup:            ## Install Python deps, build the Rust extension, install app deps
	uv sync --all-groups
	$(MAKE) engine
	cd app && pnpm install --frozen-lockfile

up:               ## Start Postgres
	docker compose up -d --wait

down:
	docker compose down

migrate:
	uv run caliper db migrate

engine:           ## Build the PyO3 extension into the venv
	uv run maturin develop -m engine/py/Cargo.toml --release -q

test: test-rust test-py

test-rust:
	cargo test --workspace

test-py:
	uv run pytest

demo:            ## Write the demo brand as a data-contract dataset and validate it
	uv run caliper-sim export --world us_dtc --out data/demo/us_dtc
	uv run caliper data validate data/demo/us_dtc

lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	uv run ruff check .
	uv run ruff format --check .
	uv run caliper contracts export --check
	uv run python oracles/check_tolerances.py

app-check:
	cd app && pnpm typecheck && pnpm lint && pnpm build

schemas:
	uv run caliper contracts export

atlas-plan:       ## Projected Modal cost of the frozen eval set (no spend)
	uv run caliper lab plan --set eval

atlas:            ## Run the frozen eval set on Modal behind the $50 guard, then rebuild bench/atlas
	uv run caliper lab run --set eval --target modal
	uv run caliper lab spend
	uv run caliper lab atlas

check: lint test app-check

ci:               ## Local CI: the same checks as the GitHub workflow, on a throwaway Postgres
	scripts/ci-local.sh
