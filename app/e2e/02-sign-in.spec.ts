import { expect, test } from "@playwright/test";

import { AGENT_TOKEN, api, APP, OWNER_TOKEN, PAGES, SESSION_COOKIE, shoot, signIn, WS } from "./helpers";

/* Sign-in with a personal token (D100). Runs after 02-approval, so one proposal is still
 * pending, and before 04, whose new fit expires it. */

const tokenField = (page: import("@playwright/test").Page) => page.getByLabel("Personal token");

test("no session: every page sends you to sign-in, and back afterwards", async ({ page }) => {
  for (const p of PAGES) {
    await page.goto(APP + p.path);
    await expect(page).toHaveURL(new RegExp(`/sign-in${p.path === "/" ? "$" : `\\?next=${encodeURIComponent(p.path)}`}`));
    await expect(page.getByRole("heading", { name: "Sign in to Caliper" })).toBeVisible();
  }
});

test("the owner signs in with their token and lands where they were going", async ({ page, context }) => {
  await page.goto(APP + "/approvals");
  await expect(page).toHaveURL(/\/sign-in\?next=%2Fapprovals$/);
  await tokenField(page).fill(OWNER_TOKEN);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page).toHaveURL(APP + "/approvals");
  await expect(page.getByRole("heading", { name: "Approvals", level: 1 })).toBeVisible();
  // The cookie holds the token where page scripts can't read it, and only for this site.
  const cookie = (await context.cookies(APP)).find((c) => c.name === SESSION_COOKIE)!;
  expect(cookie).toMatchObject({ httpOnly: true, sameSite: "Strict", secure: false });
  expect(await page.evaluate(() => document.cookie)).not.toContain(SESSION_COOKIE);
  await page.getByRole("button", { name: "Account menu" }).click();
  await expect(page.getByRole("menu").getByText("owner@example.com", { exact: true })).toBeVisible();
});

test("an agent's token is refused, with the reason", async ({ page, context }) => {
  await page.goto(APP + "/sign-in");
  await tokenField(page).fill(AGENT_TOKEN);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByText("That's an agent's token. Agents can't sign in to the app")).toBeVisible();
  await expect(page).toHaveURL(APP + "/sign-in");
  expect((await context.cookies(APP)).some((c) => c.name === SESSION_COOKIE)).toBe(false);
  await shoot(page, "sign-in-agent-refused-light-1440");
});

test("a token that isn't valid is refused, and a stale session goes back to sign-in", async ({ page, context }) => {
  await page.goto(APP + "/sign-in");
  await tokenField(page).fill("crf_not_a_real_token");
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByText("That token isn't valid.")).toBeVisible();
  await signIn(context, APP, "crf_revoked_or_never_issued");
  await page.goto(APP + "/channels");
  await expect(page).toHaveURL(/\/sign-in\?reason=invalid&next=%2Fchannels$/);
  await expect(page.getByText("That token isn't valid.")).toBeVisible();
});

test("approving without a session records nothing", async ({ page, context }) => {
  await signIn(context);
  await page.goto(APP + "/approvals");
  const card = page.locator('[data-slot="proposal-card"]').first();
  const id = await card.getAttribute("data-proposal");
  expect(id).toBeTruthy();
  // The session ends (signed out in another tab, cookie expired) while the page is open.
  await context.clearCookies();
  const panel = card.locator('[data-slot="decision-panel"]');
  await panel.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(panel.getByText("Add a note for the audit log")).toBeVisible();
  await panel.getByRole("button", { name: "Evidence and caps check out" }).click();
  await panel.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(page.getByText("You're signed out, so the decision wasn't recorded.")).toBeVisible();
  const p = await api<{ status: string; decided_by: string | null }>(`/api/proposals/${id}`);
  expect(p.body.data).toMatchObject({ status: "pending", decided_by: null });
  // And straight at the API, without a token, it's refused too.
  const res = await fetch(`http://127.0.0.1:8701/api/proposals/${id}/approve`, { method: "POST" });
  expect(res.status).toBe(401);
  const all = await api<{ id: string }[]>(`/api/workspaces/${WS}/proposals?status=pending`);
  expect(all.body.data.map((x) => x.id)).toContain(id);
});

test("sign out ends the session", async ({ page, context }) => {
  await signIn(context);
  await page.goto(APP + "/");
  await page.getByRole("button", { name: "Account menu" }).click();
  await page.getByRole("menuitem", { name: "Sign out" }).click();
  await expect(page).toHaveURL(APP + "/sign-in");
  expect((await context.cookies(APP)).some((c) => c.name === SESSION_COOKIE)).toBe(false);
  await page.goto(APP + "/settings");
  await expect(page).toHaveURL(/\/sign-in\?next=%2Fsettings$/);
});

test.describe("sign-in screenshots", () => {
  for (const theme of ["light", "dark"] as const) {
    for (const width of [1440, 390]) {
      test(`${theme}, ${width}px`, async ({ browser }) => {
        const context = await browser.newContext({ colorScheme: theme, viewport: { width, height: width < 600 ? 844 : 900 } });
        const page = await context.newPage();
        await page.goto(APP + "/sign-in");
        await expect(page.getByRole("heading", { name: "Sign in to Caliper" })).toBeVisible();
        await shoot(page, `sign-in-${theme}-${width}`);
        await context.close();
      });
    }
  }
});
