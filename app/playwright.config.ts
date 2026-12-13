import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { defineConfig, devices } from "@playwright/test";

/* End-to-end tests against a real stack:
 *   - the Caliper API (`uv run caliper serve`) on :8701, reading the docker compose Postgres;
 *   - the app (`next start`, built by `pnpm e2e`) on :3101 against workspace `e2e`, seeded fresh;
 *   - the app on :3102 pointed at a port nothing listens on (API-down states);
 *   - the app on :3103 against `e2e-empty`, a workspace with nothing in it;
 *   - the app on :3104 against `e2e-data`, with the demo world (180 days to yesterday, warts
 *     included) loaded by `caliper data load`, for Data health.
 * Run `docker compose up -d --wait` and `uv run caliper db migrate` first. */

const repo = join(__dirname, "..");
const API = "http://127.0.0.1:8701";
export const E2E = { workspace: "e2e", empty: "e2e-empty", data: "e2e-data", api: API };

/* Seed once, in the runner process; workers inherit the tokens through the env. The app
 * servers get no token: every test signs in as a person (helpers.signIn) or doesn't. */
if (!process.env.CALIPER_E2E_OWNER_TOKEN) {
  const dir = join(__dirname, "e2e", ".auth");
  mkdirSync(dir, { recursive: true });
  const run = (args: string[]) => execFileSync("uv", ["run", "--quiet", ...args], { cwd: repo, stdio: "pipe" });
  const seed = (workspace: string, ...flags: string[]) => {
    const tokenFile = join(dir, `${workspace}-tokens.env`);
    const envFile = join(dir, `${workspace}.env`);
    run(["python", "-m", "caliper.demo_seed", "--workspace", workspace, "--reset", "--token-file", tokenFile, "--env-file", envFile, ...flags]);
    const text = readFileSync(tokenFile, "utf8");
    const get = (key: string) => {
      const value = new RegExp(`^${key}=(.+)$`, "m").exec(text)?.[1];
      if (!value) throw new Error(`The demo seed didn't write ${key} for ${workspace}`);
      return value;
    };
    return { owner: get("OWNER_TOKEN"), agent: get("AGENT_TOKEN") };
  };
  const main = seed(E2E.workspace);
  // The demo world in the data contract, ending yesterday so freshness is real, loaded into
  // a workspace of its own: the e2e workspace's fits and readiness are invented for another brand.
  // "Yesterday" is pinned to today's UTC date, the calendar the app measures freshness on, so
  // the page reads the same at any hour (the brand's own timezone can be a day behind UTC).
  const data = join(dir, "data");
  const today = new Date().toISOString().slice(0, 10);
  run(["caliper-sim", "export", "--world", "us_dtc", "--n-days", "180", "--end", "yesterday", "--today", today, "--out", data]);
  const loaded = seed(E2E.data, "--empty", "--data", data);
  const empty = seed(E2E.empty, "--empty");
  process.env.CALIPER_E2E_OWNER_TOKEN = main.owner;
  process.env.CALIPER_E2E_AGENT_TOKEN = main.agent;
  process.env.CALIPER_E2E_EMPTY_OWNER_TOKEN = empty.owner;
  process.env.CALIPER_E2E_DATA_OWNER_TOKEN = loaded.owner;
}

const app = (port: number, env: Record<string, string>) => ({
  command: `pnpm exec next start -p ${port}`,
  // The sign-in page is the one page that renders without a session.
  url: `http://127.0.0.1:${port}/sign-in`,
  reuseExistingServer: false,
  timeout: 60_000,
  env,
});

export default defineConfig({
  testDir: "e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  timeout: 60_000,
  use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 }, trace: "retain-on-failure" },
  webServer: [
    {
      command: "uv run caliper serve --port 8701",
      cwd: repo,
      url: `${API}/api/health`,
      reuseExistingServer: false,
      timeout: 60_000,
    },
    // `pnpm e2e` builds first; the three servers share that build.
    app(3101, { CALIPER_API_URL: API, CALIPER_WORKSPACE: E2E.workspace }),
    app(3102, { CALIPER_API_URL: "http://127.0.0.1:8799", CALIPER_WORKSPACE: E2E.workspace }),
    app(3103, { CALIPER_API_URL: API, CALIPER_WORKSPACE: E2E.empty }),
    app(3104, { CALIPER_API_URL: API, CALIPER_WORKSPACE: E2E.data }),
  ],
});
