import { expect, test } from "@playwright/test";

import { api, APP, signIn, WS } from "./helpers";

test.beforeEach(async ({ context }) => signIn(context));

type P = { id: string; status: string; approved_by: string | null; decided_by: string | null; decision_note: string | null };

test("approving a pending proposal in the UI approves it in the API, with the note", async ({ page }) => {
  await page.goto(APP + "/approvals");
  const card = page.locator('[data-slot="proposal-card"]').filter({ hasText: "Move $144 a day from Meta to Google Search" });
  const id = await card.getAttribute("data-proposal");
  expect(id).toBeTruthy();

  const panel = card.locator('[data-slot="decision-panel"]');
  // The choice and the button that records it use the same verb; there's no "Continue" in between.
  await expect(panel.getByRole("button", { name: "Continue" })).toHaveCount(0);
  await panel.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(panel.getByText("Add a note for the audit log")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Approve", exact: true })).toBeDisabled();
  await panel.getByRole("button", { name: "Evidence and caps check out" }).click();
  // The note is several lines, not a one-line input, and keeps its accessible name.
  const note = panel.getByRole("textbox", { name: "Your note" });
  expect(await note.evaluate((el) => el.tagName)).toBe("TEXTAREA");
  await note.fill("Fine for the Q4 push");
  await note.press("Enter");
  await note.pressSequentially("Revisit after the November fit");
  await expect(note).toHaveValue("Fine for the Q4 push\nRevisit after the November fit");
  // Enter made a new line instead of sending.
  await expect(panel.getByRole("button", { name: "Approve", exact: true })).toBeEnabled();
  await panel.getByRole("button", { name: "Approve", exact: true }).click();

  await expect(page.getByText("Approved", { exact: true }).first()).toBeVisible();
  await expect(page.locator(`[data-slot="decided-row"][data-proposal="${id}"]`)).toHaveAttribute("data-status", "approved");
  await expect(page.locator('[data-slot="proposal-card"]')).toHaveCount(2);

  const all = await api<P[]>(`/api/workspaces/${WS}/proposals`);
  const p = all.body.data.find((x) => x.id === id)!;
  expect(p.status).toBe("approved");
  expect(p.approved_by).toBe("owner@example.com");
  expect(p.decided_by).toBe("user:owner@example.com");
  expect(p.decision_note).toContain("Evidence and caps check out");
  expect(p.decision_note).toContain("Fine for the Q4 push\nRevisit after the November fit");
  // The audit log has the same note.
  const events = await api<{ action: string; target: string; reason: string }[]>(`/api/workspaces/${WS}/activity?limit=50`);
  expect(events.body.data.find((e) => e.action === "proposal.approve" && e.target === id)?.reason).toBe(p.decision_note);
  await expect(page.locator(`[data-slot="decided-row"][data-proposal="${id}"]`)).toContainText("Fine for the Q4 push");
});

test("rejecting works too, and the sidebar count drops", async ({ page }) => {
  await page.goto(APP + "/approvals");
  const card = page.locator('[data-slot="proposal-card"]').filter({ hasText: "Trim YouTube" });
  const id = await card.getAttribute("data-proposal");
  const panel = card.locator('[data-slot="decision-panel"]');
  await panel.getByRole("button", { name: "Reject", exact: true }).click();
  await expect(panel.getByText("Why reject it? This goes in the audit log.")).toBeVisible();
  // The button that records it says the verb that was picked, never "Approve".
  await expect(panel.getByRole("button", { name: "Approve", exact: true })).toHaveCount(0);
  await expect(panel.getByRole("textbox", { name: "Your note" })).toHaveJSProperty("tagName", "TEXTAREA");
  await panel.getByRole("button", { name: "Wait for the next model run" }).click();
  await panel.getByRole("button", { name: "Reject", exact: true }).click();
  await expect(page.locator(`[data-slot="decided-row"][data-proposal="${id}"]`)).toHaveAttribute("data-status", "rejected");
  await expect(page.locator(`[data-sidebar="menu-item"]`).filter({ hasText: "Approvals" })).toContainText("1");
  const all = await api<P[]>(`/api/workspaces/${WS}/proposals`);
  const p = all.body.data.find((x) => x.id === id)!;
  expect(p.status).toBe("rejected");
  expect(p.decided_by).toBe("user:owner@example.com");
  expect(p.decision_note).toContain("Wait for the next model run");
});
