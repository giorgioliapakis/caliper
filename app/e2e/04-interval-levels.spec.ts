import { execFileSync } from "node:child_process";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

import { APP, signIn, WS } from "./helpers";

/* Runs last: adds a third fit to the e2e workspace whose intervals are 80%, not 90%.
 * "What changed" must label each side with its own level. */
test("what changed labels each side's interval with its own level", async ({ context, page }) => {
  await signIn(context);
  const py = `
from datetime import UTC, datetime, timedelta
from caliper.db import session_scope
from caliper.demo_seed import _fit, LATEST
from caliper.queries import latest_fit
with session_scope() as s:
    prev = latest_fit(s, "${WS}")
    through = datetime.fromisoformat(prev.manifest["params"]["data_through"]).date() + timedelta(days=7)
    _fit(s, "${WS}", {"google_search": (3.3, 2.9, 3.7), **{k: v for k, v in LATEST.items() if k != "google_search"}},
         data_through=through, created_at=datetime.now(UTC), reason="e2e: 80% intervals", ci_level=0.8)
`;
  execFileSync("uv", ["run", "--quiet", "python", "-c", py], { cwd: join(__dirname, "..", ".."), stdio: "pipe" });
  await page.goto(APP + "/");
  const row = page.locator('[data-slot="roi-change"][data-channel="google_search"]');
  await expect(row).toContainText("3.1× → 3.3×");
  await expect(row).toContainText("90% interval 2.4× to 3.9× before, 80% interval 2.9× to 3.7× now");
});
