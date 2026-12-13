# Caliper app

The web app people use to read Caliper's answers and approve or reject what agents
propose. Next.js 16 on the Caliper UI starter. It reads everything from the Caliper
API (`service/src/caliper/api`) on the server; the browser never talks to the API.

## Run it

```bash
docker compose up -d --wait               # Postgres on :5433 (repo root)
uv run caliper db migrate
uv run python -m caliper.demo_seed         # demo workspace, prints your sign-in token
uv run caliper serve                       # API on http://127.0.0.1:8700
cd app && pnpm install && pnpm dev        # app on http://localhost:3000
```

Open http://localhost:3000. With no session you land on the sign-in page.

The demo's fits, proposals and readiness report are invented, and it has loaded no
data, so Data health says so. To see Data health with real loaded data, load the
simulated demo brand into the workspace (readiness is then computed from that data):

```bash
make demo                                                   # writes data/demo/us_dtc
uv run python -m caliper.demo_seed --data data/demo/us_dtc   # or: caliper data load -w demo data/demo/us_dtc
```

Data health shows the workspace's newest load only: the range the company vouched for,
the last day with a recorded KPI, the share of region-days with one, each channel's geo
coverage, and what the validator flagged. Another workspace's load never shows here.

## Signing in

Each person signs in with their own personal `crf_` token. The app checks it with
`GET /api/whoami` and keeps it in an httpOnly, SameSite=strict cookie (`secure` when
served over https), so page scripts can't read it and other sites can't send it.
Every page and every approve or reject then calls the API with that person's token,
and the API checks their role in the workspace. The app holds no token of its own.

- **The demo:** `python -m caliper.demo_seed` prints `sign_in.token`, the approver
  `owner@example.com`'s token, and keeps it in `data/demo/<workspace>-tokens.env`
  (`OWNER_TOKEN`). Running the seed again keeps a token that still works.
- **A new workspace:** `caliper workspace create <id> --admin you@example.com` prints the
  admin's token once. That is the admin's sign-in token.
- **Someone else:** an admin grants a role, then issues their token:

  ```bash
  caliper workspace grant ana@example.com approver -w <id> --token <admin token>
  caliper auth token --for user:ana@example.com -w <id> --token <admin token>
  ```

  The token is shown once, works only in that workspace, and the issue is audited
  (`caliper audit list -w <id>`).

Agent tokens (`caliper auth token --for agent:<name> -w <id>`) can't sign in: the
sign-in page refuses them. Agents read and propose through the API or MCP. Sign out
from the account menu (top right) or ⌘K. A token that is revoked or loses its role
sends the person back to sign-in on their next page.

## Environment

| Variable | Default | What |
|---|---|---|
| `CALIPER_API_URL` | `http://127.0.0.1:8700` | The Caliper API. |
| `CALIPER_WORKSPACE` | `default` | The workspace the app shows. The demo seed writes it to `app/.env.local`. |

There is no token variable. (`CALIPER_API_TOKEN` from before sign-in is ignored; the
seed removes it from `.env.local`.)

## Ports

| Port | What |
|---|---|
| 3000 | `pnpm dev` / `pnpm start` |
| 8700 | `uv run caliper serve` (API) |
| 5433 | Postgres (docker compose) |
| 8701, 3101-3104 | `pnpm e2e`: its own API and four app servers (see `playwright.config.ts`) |

### A second stack

To run a second, isolated copy beside the first (another branch, a clean demo), give
it its own compose project, Postgres port, API port and app port. Leave the variables
unset for the first stack; their defaults are the ports above.

| Variable | Default | What |
|---|---|---|
| `CALIPER_COMPOSE_PROJECT` | `caliper` | Compose project name. A new name gets its own container and its own data volume. |
| `CALIPER_PG_PORT` | `5433` | The host port Postgres listens on. |

```bash
# From the repo root. Postgres on :5434, in project caliper2 (its own volume).
CALIPER_COMPOSE_PROJECT=caliper2 CALIPER_PG_PORT=5434 docker compose up -d --wait
export CALIPER_DATABASE_URL=postgresql+psycopg://caliper:caliper@localhost:5434/caliper
export CALIPER_STORAGE_URL=file://./data/objects-2      # optional: keep its draws apart too
uv run caliper db migrate
uv run python -m caliper.demo_seed --token-file data/demo/second-tokens.env --env-file data/demo/second.env
uv run caliper serve --port 8710                        # API on :8710

# Another terminal, in app/. Next reads PORT (same as `pnpm dev -p 3010`).
CALIPER_API_URL=http://127.0.0.1:8710 CALIPER_WORKSPACE=demo PORT=3010 pnpm dev
```

**Set the second stack's own database URL** (`CALIPER_DATABASE_URL` above, or
`CALIPER_PG_PORT`, which the default URL follows). Without it, every command talks to
the first stack's database, and a `caliper.toml` with `[database] url` set wins over
`CALIPER_PG_PORT`. Check with `uv run caliper doctor --json`: `database.url` (password
hidden) and `database.url_source` say which database and why.

Stop it with `CALIPER_COMPOSE_PROJECT=caliper2 docker compose down` (add `-v` to drop its
data). Every command that touches the database needs the same `CALIPER_DATABASE_URL`,
including `pnpm e2e`, whose ports (8701, 3101-3104) are fixed, so run it in one stack
at a time. Two more things to know:

- `--env-file data/demo/second.env` stops the seed from rewriting `app/.env.local`,
  which the first stack's app reads. Pass `CALIPER_WORKSPACE` on the command line
  instead (variables you set win over `.env.local`). The seed prints the sign-in token
  and keeps it in `data/demo/second-tokens.env`.
- Browsers share cookies across ports on the same host, so signing in to one app
  signs you out of the other. Open one at `localhost` and the other at `127.0.0.1`.

`localhost` and `127.0.0.1` both work in `pnpm dev` (`allowedDevOrigins` in
`next.config.ts`). Without that entry Next's dev server blocks its own scripts on
`127.0.0.1`, so nothing hydrates and buttons such as Approve do nothing. Another
hostname (a tunnel, a LAN address) needs adding there too.

## Checks

```bash
pnpm typecheck && pnpm lint && pnpm build
pnpm e2e        # builds, seeds workspaces e2e, e2e-empty and e2e-data (loads the demo world), starts the API and four app servers
pnpm gen:types  # after a contract change (then `pnpm check:types` in CI)
```

`pnpm e2e` uses the database in `CALIPER_DATABASE_URL` (default: the compose Postgres).
Screenshots land in `e2e/screenshots/`; the reviewed set is in `docs/screenshots/m2/`.

## The API's schema

The API describes itself in OpenAPI. These three routes need no token (they list the
routes, never any data); every data route still needs one, and only `/api/health`
is open besides them:

| Route | What |
|---|---|
| `/openapi.json` | The OpenAPI schema, as JSON. |
| `/docs` | Interactive docs (Swagger UI) built from it. |
| `/redoc` | The same schema, as a readable page. |

```bash
curl -s http://127.0.0.1:8700/openapi.json | jq '.paths | keys'
```

The schema lists every route and its parameters. Routes answer in Caliper's envelope
(`{ok, data, errors, ...}`), which the schema doesn't spell out; the typed shapes are
in `contracts/schemas/*.json` and, for the app, `lib/caliper-contracts.gen.ts`.

`/docs` can't send your token: the schema declares no sign-in scheme, and Swagger UI
ignores an `authorization` header typed as a parameter. Call data routes with curl
or another client instead:

```bash
curl -s -H "Authorization: Bearer $OWNER_TOKEN" http://127.0.0.1:8700/api/workspaces/demo/proposals
```

## What's where

| Path | What |
|---|---|
| `app/(app)/*` | Signed-in pages: Overview, Channels, Approvals, Data health, Settings. |
| `app/(auth)/sign-in` | The sign-in page. |
| `app/session-actions.ts` | Sign in and sign out (server actions). |
| `app/(app)/approvals/actions.ts` | Approve and reject, as the signed-in person. |
| `proxy.ts` | Sends requests without a session to sign-in. |
| `lib/session.ts`, `lib/auth.ts` | The session cookie, and checking a token against the API. |
| `lib/caliper.ts` | The one API client; every call carries the person's token. |
| `components/caliper`, `components/measure` | Caliper's own components. |
| `components/ui`, `components/blocks` | Synced from Caliper UI; don't edit (see `AGENTS.md`). |

Read `AGENTS.md` and `STYLE.md` before UI work.
