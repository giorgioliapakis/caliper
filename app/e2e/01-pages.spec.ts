import { expect, test } from "@playwright/test";

import { api, APP, APP_DATA, DATA_OWNER_TOKEN, DATA_WS, OWNER_TOKEN, PAGES, shoot, signIn, WS } from "./helpers";

test.beforeEach(async ({ context }) => signIn(context));

test.describe("pages render real data from the API", () => {
  test("overview: claims, approvals waiting, what changed, readiness", async ({ page }) => {
    // decision-ready is the calibrated interval's (D309); the demo's invented fits get the
    // widest widening, so the count comes from the API rather than the raw intervals
    const roi = await api<{ decision_ready: boolean }[]>(`/api/workspaces/${WS}/channels/roi`);
    const nReady = roi.body.data.filter((a) => a.decision_ready).length;
    await page.goto(APP + "/");
    await expect(page.getByRole("heading", { name: "Overview", level: 1 })).toBeVisible();
    await expect(page.getByText("You're looking at demo data")).toBeVisible();
    await expect(page.locator('[data-slot="stat-card"]').filter({ hasText: "Decision-ready claims" })).toContainText(
      `${nReady} of ${roi.body.data.length}`,
    );
    await expect(page.locator('[data-slot="stat-card"]').filter({ hasText: "Waiting for approval" })).toContainText("3");
    await expect(page.locator('[data-slot="claim"]')).toHaveCount(nReady);
    await expect(page.locator('[data-slot="pending-proposal"]')).toHaveCount(3);
    await expect(page.locator('[data-slot="feed-item"]').filter({ hasText: "approved" })).toHaveCount(1);
    // Every caveat is shown: the one all claims share, once.
    await expect(page.locator('[data-slot="shared-caveats"]')).toContainText(
      "Every claim: Not graded yet: no trust report has been run.",
    );
    // The sidebar badge counts what's pending.
    await expect(page.locator(`[data-sidebar="menu-item"]`).filter({ hasText: "Approvals" })).toContainText("3");
  });

  test("overview: what changed in return since the previous model", async ({ page }) => {
    type Cal = { ci_low: number; ci_high: number; decision_ready: boolean } | null;
    type Side = {
      estimate: number;
      ci_low: number;
      ci_high: number;
      ci_level: number;
      decision_ready: boolean;
      decision_interval: "raw" | "calibrated";
      raw_decision_ready: boolean | null;
      calibrated_interval: Cal;
    } | null;
    const changes = await api<{ status: string; channels: { channel: string; before: Side; after: Side }[] }>(
      `/api/workspaces/${WS}/channels/roi/changes`,
    );
    expect(changes.body.data.status).toBe("compared");
    const range = (a: Side) => `${Math.round(a!.ci_level * 100)}% interval ${a!.ci_low.toFixed(1)}× to ${a!.ci_high.toFixed(1)}×`;
    await page.goto(APP + "/");
    const rows = page.locator('[data-slot="roi-change"]');
    await expect(rows).toHaveCount(changes.body.data.channels.length);
    for (const c of changes.body.data.channels) {
      const row = page.locator(`[data-slot="roi-change"][data-channel="${c.channel}"]`);
      await expect(row).toContainText(`${c.before!.estimate.toFixed(1)}× → ${c.after!.estimate.toFixed(1)}×`);
      await expect(row).toContainText(`${range(c.before)} before, ${range(c.after)} now`);
      await expect(row).toContainText(c.after!.decision_ready ? "Still decision-ready" : "Still not ready");
      // Both intervals and both verdicts are shown (D309): decision-ready reads the calibrated
      // interval, the model's own sits beside it, labelled.
      const cal = (a: Side) =>
        a!.calibrated_interval ? `${a!.calibrated_interval.ci_low.toFixed(1)}× to ${a!.calibrated_interval.ci_high.toFixed(1)}×` : "none";
      if (c.after!.calibrated_interval) {
        await expect(row.locator('[data-slot="change-calibrated"]')).toHaveText(
          `Calibrated ${cal(c.before)} before, ${cal(c.after)} now`,
        );
        expect(c.after!.decision_ready).toBe(c.after!.calibrated_interval.decision_ready);
      }
      if (c.after!.decision_interval === "calibrated") {
        await expect(row.locator('[data-slot="change-raw-verdict"]')).toHaveText(
          `Model's own interval: ${c.after!.raw_decision_ready ? "ready" : "not ready"}`,
        );
      }
    }
    // Biggest move first: Google Search went from 2.8× to 3.1×.
    await expect(rows.first()).toHaveAttribute("data-channel", "google_search");
  });

  test("channels: ROI with intervals, decision-ready flags, measured together, readiness", async ({ page }) => {
    const roi = await api<
      {
        channel: string;
        caveats: string[];
        estimate: number;
        ci_low: number;
        ci_high: number;
        ci_level: number;
        decision_ready: boolean;
        decision_interval: "raw" | "calibrated";
        raw_decision_ready: boolean | null;
        interval_label: string | null;
        calibrated_interval: { ci_low: number; ci_high: number; ci_level: number; decision_ready: boolean } | null;
      }[]
    >(`/api/workspaces/${WS}/channels/roi`);
    await page.goto(APP + "/channels");
    const rows = page.locator('[data-slot="roi-row"]');
    await expect(rows).toHaveCount(roi.body.data.length);
    for (const a of roi.body.data) {
      const channel = a.channel;
      const row = page.locator(`[data-slot="roi-row"][data-channel="${channel}"]`);
      await expect(row).toContainText(`${a.estimate.toFixed(1)}×`);
      await expect(row).toContainText(`${a.ci_low.toFixed(1)}× to ${a.ci_high.toFixed(1)}×`);
      const pct = (l: number) => `${Math.round(l * 100)}%`;
      const raw = `${a.ci_low.toFixed(1)}× to ${a.ci_high.toFixed(1)}×`;
      const cal = a.calibrated_interval;
      await expect(row.locator('[data-slot="interval-bar"]')).toHaveAttribute(
        "aria-label",
        new RegExp(`model's own ${pct(a.ci_level)} interval ${raw}`),
      );
      await expect(row.locator('[data-slot="raw-interval"]')).toContainText(raw);
      if (a.interval_label) await expect(row.locator('[data-slot="raw-interval"]')).toHaveAttribute("title", a.interval_label);
      if (cal) {
        const calText = `${cal.ci_low.toFixed(1)}× to ${cal.ci_high.toFixed(1)}×`;
        await expect(row.locator('[data-slot="calibrated-interval"]')).toHaveText(`Calibrated ${calText}`);
        await expect(row.locator('[data-slot="interval-bar"]')).toHaveAttribute(
          "aria-label",
          new RegExp(`calibrated ${pct(cal.ci_level)} interval ${calText}`),
        );
        await expect(row.locator('[data-slot="interval-outer"]')).toHaveCount(1);
        // the badge follows the calibrated verdict, never the raw one
        expect(a.decision_ready).toBe(cal.decision_ready);
      } else {
        await expect(row.locator('[data-slot="calibrated-interval"]')).toHaveCount(0);
      }
      if (a.decision_interval === "calibrated") {
        await expect(row.locator('[data-slot="raw-verdict"]')).toHaveText(
          `Model's own interval: ${a.raw_decision_ready ? "ready" : "not ready"}`,
        );
      }
      await expect(row).toContainText(a.decision_ready ? "Decision-ready" : "Not yet");
      const bar = row.locator('[data-slot="interval-bar"]');
      if (a.decision_ready) await expect(bar).toHaveAttribute("data-highlight", "true");
      else await expect(bar).not.toHaveAttribute("data-highlight");
    }
    const group = page.locator('[data-slot="roi-group"]');
    await expect(group).toContainText("Measured together");
    await expect(group.locator('[data-slot="roi-row"]')).toHaveCount(2);
    await expect(group).toContainText("Meta");
    await expect(group).toContainText("TikTok");
    await expect(page.getByText("Not graded yet").first()).toBeVisible();
    // Every caveat the API gives is on the page: shared ones once under the table, the rest on their row.
    const shared = page.locator('[data-slot="roi-table"] [data-slot="shared-caveats"]');
    const everywhere = roi.body.data[0]!.caveats.filter((c) => roi.body.data.every((a) => a.caveats.includes(c)));
    for (const c of everywhere) await expect(shared).toContainText(c);
    for (const a of roi.body.data)
      for (const c of a.caveats.filter((x) => !everywhere.includes(x)))
        await expect(page.locator(`[data-slot="roi-row"][data-channel="${a.channel}"] [data-slot="row-caveats"]`)).toContainText(c);
    // The KPI checks, in plain English.
    const kpi = page.locator('[data-slot="kpi-checks"]');
    await expect(kpi.locator('[data-check="kpi_coverage"]')).toContainText(/Revenue is recorded for [\d.]+% of region-days/);
    await expect(kpi.locator('[data-check="kpi_variation"]')).toContainText("Revenue rises and falls over time");
    const tv = page.locator('[data-slot="accordion-item"][data-channel="tv"]');
    await expect(tv).toContainText("Can't answer yet");
    await expect(tv).toContainText("Next:");
    await tv.getByRole("button").click();
    await expect(tv).toContainText("Spend variation");
  });

  test("approvals: pending queue with impact, caps and evidence; decided history", async ({ page }) => {
    await page.goto(APP + "/approvals");
    const cards = page.locator('[data-slot="proposal-card"]');
    await expect(cards).toHaveCount(3);
    const shift = cards.filter({ hasText: "Move $144 a day from Meta to Google Search" });
    await expect(shift).toContainText("+$4,180");
    await expect(shift).toContainText("90% interval −$1,250 to +$9,600");
    await expect(shift).toContainText("86%");
    await expect(shift.locator('[data-slot="cap-check"]')).toContainText("within every cap");
    await expect(shift).toContainText(/fit_\d{8}T/);
    // The approver sees whether each cited fit converged (D190).
    await expect(shift.locator('[data-slot="evidence"] [data-converged="true"]')).toContainText("Converged");
    const test_ = cards.filter({ hasText: "Pause TikTok in 4 regions" });
    await expect(test_).toContainText("1.8% over the test");
    await expect(page.locator('[data-slot="decided-row"]')).toHaveCount(2);
    await expect(page.locator('[data-slot="decided-row"][data-status="rejected"]')).toContainText("too wide to act on");
    // Decider and note come from the proposal itself.
    const all = await api<{ id: string; status: string; decided_by: string | null; decision_note: string | null }[]>(
      `/api/workspaces/${WS}/proposals`,
    );
    for (const p of all.body.data.filter((x) => x.decided_by)) {
      const row = page.locator(`[data-slot="decided-row"][data-proposal="${p.id}"]`);
      await expect(row).toContainText(p.decided_by!.split(":")[1]!);
      await expect(row).toContainText(p.decision_note!);
    }
  });

  test("data health: the workspace's newest load, with its range, KPI coverage and warnings", async ({ page, context }) => {
    type Health = {
      workspace_id: string;
      loaded: boolean;
      complete: { start: string; end: string };
      last_observed_kpi_day: string;
      kpi_observed_share: number;
      channels: {
        channel_id: string;
        geo_coverage: number;
        first_spend_day: string | null;
        last_spend_day: string | null;
        flags?: string[];
      }[];
      warnings: { code: string; message: string; hint: string }[];
    };
    // The e2e workspace has loaded no data: its fits and readiness are invented.
    await page.goto(APP + "/data-health");
    await expect(page.getByText("No data is loaded yet")).toBeVisible();
    await expect(page.getByText(`caliper data load -w ${WS} <dir>`)).toBeVisible();
    // e2e-data has the demo world loaded (playwright.config.ts), warts included.
    const health = await api<Health>(`/api/workspaces/${DATA_WS}/data-health`, {
      headers: { authorization: `Bearer ${DATA_OWNER_TOKEN}` },
    });
    const h = health.body.data;
    expect(h).toMatchObject({ workspace_id: DATA_WS, loaded: true });
    expect(h.channels.map((c) => c.channel_id).sort()).toEqual(["google_search", "meta", "pinterest", "tiktok"]);
    expect(h.kpi_observed_share).toBeLessThan(1);
    expect(h.warnings.map((w) => w.code)).toEqual(expect.arrayContaining(["W_DATA_KPI_UNOBSERVED", "W_DATA_UNKNOWN_GEO_SPEND"]));
    await signIn(context, APP_DATA, DATA_OWNER_TOKEN);
    await page.goto(APP_DATA + "/data-health");
    for (const c of h.channels) {
      await expect(page.locator(`tr[data-channel="${c.channel_id}"]`)).toBeVisible();
    }
    // The demo was pulled today, so its complete range ends 3 days ago (the prepare-data
    // rule): that's fresh, not behind.
    await expect(page.getByText(/^Fresh · from /)).toBeVisible();
    await expect(page.getByText("KPI observed", { exact: true })).toBeVisible();
    const placedLess = h.channels.find((c) => c.geo_coverage < 1)!;
    await expect(page.locator(`tr[data-channel="${placedLess.channel_id}"]`)).toContainText(
      `${(placedLess.geo_coverage * 100).toFixed(1)}%`,
    );
    // A channel the validator flagged when loading is never a green "Spending": the demo
    // pauses Pinterest before the end, on purpose (D195).
    const flagged = h.channels.filter((c) => c.flags?.length);
    expect(flagged.map((c) => c.channel_id)).toContain("pinterest");
    for (const c of flagged) {
      const row = page.locator(`tr[data-channel="${c.channel_id}"]`);
      // a mid-range pause alone (W_DATA_CHANNEL_GAP, D650) keeps spending, flagged
      const label = c.flags!.includes("W_DATA_CHANNEL_WENT_DARK")
        ? "No spend after"
        : c.flags!.includes("W_DATA_CHANNEL_ENDS_EARLY")
          ? "Ends early"
          : "Spending, flagged";
      await expect(row).toContainText(label);
      await expect(row.getByText("Spending", { exact: true })).toHaveCount(0);
    }
    // A share below 1 never rounds up to 100%.
    await expect(page.locator('[data-slot="stat-card"]').filter({ hasText: "KPI observed" })).not.toContainText("100");
    // A code can repeat (one finding per table, e.g. W_DATA_ROWS_OUTSIDE_COMPLETE): each
    // finding is its own row, in order.
    const seen: Record<string, number> = {};
    for (const w of h.warnings) {
      const nth = (seen[w.code] = (seen[w.code] ?? -1) + 1);
      const rows = page.locator(`[data-slot="load-warnings"] [data-warning="${w.code}"]`);
      await expect(rows).toHaveCount(h.warnings.filter((x) => x.code === w.code).length);
      const row = rows.nth(nth);
      await expect(row).toContainText(w.message);
      await expect(row).toContainText(w.hint);
    }
    await expect(page.locator('[data-slot="kpi-checks"] [data-check="kpi_coverage"]')).toContainText("region-days");
    // The API keeps coverage raw, and the page never rounds a gap up to 100%.
    const ready = await api<{ report: { kpi_checks: { name: string; value: number | null }[] } }>(
      `/api/workspaces/${DATA_WS}/readiness`,
      { headers: { authorization: `Bearer ${DATA_OWNER_TOKEN}` } },
    );
    const coverage = ready.body.data.report.kpi_checks.find((c) => c.name === "kpi_coverage")!.value!;
    expect(coverage).toBeCloseTo(h.kpi_observed_share, 9);
    if (coverage < 1)
      await expect(page.locator('[data-slot="kpi-checks"] [data-check="kpi_coverage"]')).not.toContainText("100%");
    // Missing values are null in the API, so the page never shows "None" or an unparsable date.
    await expect(page.locator("tbody")).not.toContainText("None");
    await expect(page.locator("main").last()).not.toContainText("Invalid Date");
    // Every calendar date on the page carries its year, so a range across New Year reads right.
    const day = (iso: string) =>
      new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" }).format(
        Date.parse(`${iso}T00:00:00Z`),
      );
    await expect(page.locator('[data-slot="channels-health"]')).toContainText(
      `Complete range ${day(h.complete.start)} to ${day(h.complete.end)}.`,
    );
    await expect(page.locator('[data-slot="stat-card"]').filter({ hasText: "Complete through" })).toContainText(day(h.complete.end));
    await expect(page.locator('[data-slot="stat-card"]').filter({ hasText: "Last KPI day recorded" })).toContainText(
      day(h.last_observed_kpi_day),
    );
    for (const c of h.channels.filter((x) => x.first_spend_day && x.last_spend_day && x.first_spend_day !== x.last_spend_day)) {
      await expect(page.locator(`tr[data-channel="${c.channel_id}"]`)).toContainText(
        `${day(c.first_spend_day!)} to ${day(c.last_spend_day!)}`,
      );
    }
  });

  test("settings: the workspace's caps, read-only", async ({ page }) => {
    const s = await api<{ caps: { max_daily_change_pct_per_channel: number; max_holdout_revenue_pct: number } }>(
      `/api/workspaces/${WS}/settings`,
    );
    await page.goto(APP + "/settings");
    const caps = page.locator('[data-slot="caps"]');
    await expect(caps).toContainText(`${s.body.data.caps.max_daily_change_pct_per_channel}% a day`);
    await expect(caps).toContainText(`${s.body.data.caps.max_holdout_revenue_pct}% of revenue`);
    await expect(page.getByText("Agents can't change them")).toBeVisible();
    await expect(caps.locator("input, button")).toHaveCount(0);
  });

  test("the app shows who is signed in, from whoami on their token", async ({ page }) => {
    const me = await api<{ actor: { kind: string; id: string }; workspaces: { workspace_id: string; role: string }[] }>(
      "/api/whoami",
      { headers: { authorization: `Bearer ${OWNER_TOKEN}` } },
    );
    expect(me.body.data.actor).toEqual({ kind: "user", id: "owner@example.com" });
    expect(me.body.data.workspaces).toEqual([{ workspace_id: WS, name: "Larder & Co (demo)", role: "approver" }]);
    await page.goto(APP + "/settings");
    await expect(page.getByText("You're signed in as owner@example.com, approver here, with your personal token.")).toBeVisible();
    await expect(page.locator('[data-slot="settings-row"]').filter({ hasText: "owner@example.com" })).toContainText("You");
  });
});

test.describe("screenshots", () => {
  for (const theme of ["light", "dark"] as const) {
    for (const width of [1440, 390]) {
      test(`every page, ${theme}, ${width}px`, async ({ browser }) => {
        const context = await browser.newContext({ colorScheme: theme, viewport: { width, height: width < 600 ? 844 : 900 } });
        await signIn(context);
        const page = await context.newPage();
        for (const p of PAGES) {
          await page.goto(APP + p.path);
          await expect(page.getByRole("heading", { name: p.heading, level: 1 })).toBeVisible();
          await shoot(page, `${p.name}-${theme}-${width}`);
        }
        // Data health with data in it: the workspace that loaded the demo world.
        await signIn(context, APP_DATA, DATA_OWNER_TOKEN);
        await page.goto(APP_DATA + "/data-health");
        await expect(page.locator('[data-slot="load-warnings"]')).toBeVisible();
        await shoot(page, `data-health-${theme}-${width}`);
        await context.close();
      });
    }
  }
});
