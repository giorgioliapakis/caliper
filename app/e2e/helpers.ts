import { mkdirSync } from "node:fs";
import { join } from "node:path";
import type { BrowserContext, Page } from "@playwright/test";

export const APP = "http://127.0.0.1:3101";
export const APP_API_DOWN = "http://127.0.0.1:3102";
export const APP_EMPTY = "http://127.0.0.1:3103";
export const APP_DATA = "http://127.0.0.1:3104";
export const API = "http://127.0.0.1:8701";
export const WS = "e2e";
/** A workspace with the demo world loaded through `caliper data load` and nothing else. */
export const DATA_WS = "e2e-data";

export const PAGES = [
  { path: "/", name: "overview", heading: "Overview" },
  { path: "/channels", name: "channels", heading: "Channels" },
  { path: "/approvals", name: "approvals", heading: "Approvals" },
  { path: "/data-health", name: "data-health", heading: "Data health" },
  { path: "/settings", name: "settings", heading: "Settings" },
] as const;

/* Personal tokens from the seed (playwright.config.ts): the e2e workspace's approver,
 * its agent, and the empty and data workspaces' approvers. */
export const OWNER_TOKEN = process.env.CALIPER_E2E_OWNER_TOKEN!;
export const AGENT_TOKEN = process.env.CALIPER_E2E_AGENT_TOKEN!;
export const EMPTY_OWNER_TOKEN = process.env.CALIPER_E2E_EMPTY_OWNER_TOKEN!;
export const DATA_OWNER_TOKEN = process.env.CALIPER_E2E_DATA_OWNER_TOKEN!;
export const SESSION_COOKIE = "caliper_session";

/** Read straight from the API as the owner, to compare what the page shows with the source. */
export async function api<T>(path: string, init?: RequestInit): Promise<{ status: number; body: { ok: boolean; data: T } }> {
  const res = await fetch(`${API}${path}`, {
    ...init,
    headers: { authorization: `Bearer ${OWNER_TOKEN}`, ...init?.headers },
  });
  return { status: res.status, body: await res.json() };
}

/** Start a session the way sign-in does (the cookie it sets), without the form. The
 * sign-in form itself is tested in 02-sign-in.spec.ts. */
export async function signIn(context: BrowserContext, app = APP, token = OWNER_TOKEN) {
  await context.addCookies([{ name: SESSION_COOKIE, value: token, url: app, httpOnly: true, sameSite: "Strict" }]);
}

const SHOTS = join(__dirname, "screenshots");

/** A full-page screenshot. The app scrolls inside <main>, so grow the viewport to fit it first. */
export async function shoot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true });
  const width = page.viewportSize()?.width ?? 1440;
  const height = await page.evaluate(() => {
    const mains = document.querySelectorAll("main");
    return (mains[mains.length - 1]?.scrollHeight ?? 900) + 64;
  });
  await page.setViewportSize({ width, height: Math.max(height, width < 600 ? 844 : 900) });
  await page.waitForTimeout(250);
  await page.screenshot({ path: join(SHOTS, `${name}.png`), animations: "disabled" });
  await page.setViewportSize({ width, height: width < 600 ? 844 : 900 });
}
