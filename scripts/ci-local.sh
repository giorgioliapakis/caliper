#!/usr/bin/env bash
# Local CI: the same checks as .github/workflows/ci.yml, run on this machine.
# Uses a throwaway Postgres container on its own port and in-memory storage, so it
# never touches the stack started by `make up`. Usage: scripts/ci-local.sh [rust|python|app]...
set -euo pipefail
cd "$(dirname "$0")/.."

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
command -v sccache >/dev/null && export RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"

PG_NAME="caliper-ci-pg-$$"
PG_PORT="${CALIPER_CI_PG_PORT:-5439}"
JOBS=("$@")
[ ${#JOBS[@]} -eq 0 ] && JOBS=(rust python app)

step() { printf '\n==> %s\n' "$*"; }

# The full dev venv: every dependency group and the Rust extension. A plain `uv sync`
# would strip both (pandas, pytest, the engine...), so every step that syncs uses this.
PYENV_READY=0
pyenv() {
  [ "$PYENV_READY" = 1 ] && return
  step "python: sync";   uv sync --all-groups
  step "python: engine"; uv run maturin develop -m engine/py/Cargo.toml --release -q
  PYENV_READY=1
}

rust() {
  step "rust: fmt";    cargo fmt --all --check
  step "rust: clippy"; cargo clippy --workspace --all-targets -- -D warnings
  step "rust: test";   cargo test --workspace
}

python() {
  docker info >/dev/null 2>&1 || { echo "local CI: Docker isn't running; start Docker Desktop and retry" >&2; exit 1; }
  step "python: throwaway postgres on :$PG_PORT"
  docker run -d --rm --name "$PG_NAME" -p "127.0.0.1:$PG_PORT:5432" --tmpfs /var/lib/postgresql/data \
    -e POSTGRES_USER=caliper -e POSTGRES_PASSWORD=caliper -e POSTGRES_DB=caliper \
    postgres:16-alpine >/dev/null
  trap 'docker rm -f "$PG_NAME" >/dev/null 2>&1 || true' EXIT
  for _ in $(seq 1 60); do
    docker exec "$PG_NAME" pg_isready -U caliper >/dev/null 2>&1 && break
    sleep 1
  done
  export CALIPER_DATABASE_URL="postgresql+psycopg://caliper:caliper@localhost:$PG_PORT/caliper"
  export CALIPER_PG_PORT="$PG_PORT"
  export CALIPER_REQUIRE_DB=1

  pyenv
  step "python: ruff";      uv run ruff check .
  uv run ruff format --check .
  step "python: contracts"; uv run caliper contracts export --check
  base="$(git merge-base origin/master HEAD 2>/dev/null || git rev-parse HEAD~1)"
  step "python: tolerances vs $base"; uv run python oracles/check_tolerances.py "$base"
  step "python: migrate";   uv run caliper db migrate
  step "python: pytest";    uv run pytest
}

app() {
  step "app: install"; (cd app && pnpm install --frozen-lockfile)
  pyenv  # check:types runs `uv run python` on the contracts
  step "app: checks";  (cd app && pnpm check:types && pnpm typecheck && pnpm lint && pnpm build)
}

for j in "${JOBS[@]}"; do "$j"; done
printf '\nlocal CI passed: %s on %s\n' "${JOBS[*]}" "$(git rev-parse --short HEAD)"
