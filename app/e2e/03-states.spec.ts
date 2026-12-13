import { expect, test } from "@playwright/test";

import { APP_API_DOWN, APP_EMPTY, EMPTY_OWNER_TOKEN, PAGES, shoot, signIn } from "./helpers";

test.describe("API down", () => {
  // A session from before the API went away: the pages say what's wrong instead of
  // sending the person back to sign-in, which couldn't check their token either.
  test.beforeEach(async ({ context }) => signIn(context, APP_API_DOWN));
  for (const p of PAGES) {
    test(`${p.name} explains the API is unreachable`, async ({ page }) => {
      await page.goto(APP_API_DOWN + p.path);
      await expect(page.getByRole("heading", { name: "Can't reach the Caliper API" })).toBeVisible();
      await expect(page.getByText("uv run caliper serve --port 8700")).toBeVisible();
      await expect(page.getByRole("button", { name: "Reload" })).toHaveAttribute("href", p.path);
      // The shell still renders, so you can move around.
      await expect(page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Channels" })).toBeVisible();
    });
  }
  test("screenshot", async ({ page }) => {
    await page.goto(APP_API_DOWN + "/");
    await shoot(page, "api-down-light-1440");
  });
});

test.describe("empty workspace", () => {
  test.beforeEach(async ({ context }) => signIn(context, APP_EMPTY, EMPTY_OWNER_TOKEN));
  test("overview and channels say no model has been fitted, with the command", async ({ page }) => {
    await page.goto(APP_EMPTY + "/");
    await expect(page.getByText("No model has been fitted yet")).toBeVisible();
    await expect(page.getByText("caliper fit --engine meridian")).toBeVisible();
    await shoot(page, "empty-overview-light-1440");
    await page.goto(APP_EMPTY + "/channels");
    await expect(page.getByText("No model has been fitted yet")).toBeVisible();
    await expect(page.getByText("No data is loaded yet")).toBeVisible();
    // Another workspace's load (e2e has one) is never this workspace's data.
    await page.goto(APP_EMPTY + "/data-health");
    await expect(page.getByText("No data is loaded yet")).toBeVisible();
    await expect(page.getByText("caliper data load -w e2e-empty <dir>")).toBeVisible();
  });
  test("approvals says nothing is waiting", async ({ page }) => {
    await page.goto(APP_EMPTY + "/approvals");
    await expect(page.getByText("Nothing is waiting for you")).toBeVisible();
    await expect(page.getByText("No decisions yet.")).toBeVisible();
  });
});
