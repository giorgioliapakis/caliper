/* Proposal helpers: a plain-English title, and the cap check shown to the
 * approver. The API enforces the caps (caliper.decisions.caps) on create,
 * approve and apply; this mirrors the same arithmetic so the approver sees
 * how close each proposal sits to its limits. */

import type { Proposal, SafetyCaps } from "@/lib/caliper";
import { channelName, listJoin, money, signedPercent } from "@/lib/format";

export const TYPE_LABEL: Record<string, string> = {
  budget_change: "Budget change",
  launch_test: "Geo test",
  stop_test: "Stop a test",
  spec_change: "Model change",
  test_fix: "Fix a test",
};

const FIX_TITLE: Record<string, string> = {
  add_geo_exclusions: "Add the missing region exclusions",
  stop_holdout_delivery: "Stop ads reaching the holdout regions",
  revert_edit: "Undo a change made during the test",
  check_delivery: "Check why delivery dropped",
  check_treatment: "Check the test's spend change is live",
  setup_fix: "Fix the test's setup before launch",
};

const weeks = (start: string, end: string) => Math.round((Date.parse(end) - Date.parse(start)) / (7 * 86_400_000));

export function proposalTitle(p: Proposal, currency = "USD"): string {
  const pl = p.payload;
  switch (pl.type) {
    case "budget_change": {
      const up = pl.changes.filter((c) => c.proposed_daily > c.current_daily);
      const down = pl.changes.filter((c) => c.proposed_daily < c.current_daily);
      if (up.length === 1 && down.length === 1) {
        const moved = Math.min(up[0]!.proposed_daily - up[0]!.current_daily, down[0]!.current_daily - down[0]!.proposed_daily);
        return `Move ${money(moved, currency)} a day from ${channelName(down[0]!.channel)} to ${channelName(up[0]!.channel)}`;
      }
      if (pl.changes.length === 1) {
        const c = pl.changes[0]!;
        const verb = c.proposed_daily > c.current_daily ? "Raise" : "Trim";
        return `${verb} ${channelName(c.channel)} from ${money(c.current_daily, currency)} to ${money(c.proposed_daily, currency)} a day`;
      }
      return `Rebalance ${listJoin(pl.changes.map((c) => channelName(c.channel)))}`;
    }
    case "launch_test": {
      const n = pl.treatment_geos.length;
      const verb = pl.treatment_type === "geo_scale_up" ? "Raise" : pl.treatment_type === "geo_scale_down" ? "Cut" : "Pause";
      return `${verb} ${channelName(pl.channel)} in ${n} region${n === 1 ? "" : "s"} for ${weeks(pl.start_date, pl.end_date)} weeks`;
    }
    case "test_fix":
      return `${FIX_TITLE[pl.kind] ?? "Fix"} on ${pl.platform} (${pl.experiment_id})`;
    case "stop_test":
      return `Stop test ${pl.experiment_id}`;
    case "spec_change":
      return "Change the model specification";
    default:
      return TYPE_LABEL[p.type] ?? p.type;
  }
}

export type CapCheck = { label: string; detail: string; ok: boolean };

/** Risk read from the test's design run (the caps use the same number). */
export type DesignRisk = { estimate: number; ci_low: number; ci_high: number } | null;

export function capChecks(p: Proposal, caps: SafetyCaps | null, risk: DesignRisk = null): CapCheck[] {
  const pl = p.payload;
  if (!caps) {
    return [{ label: "No safety policy", detail: "Writes are blocked until an admin sets one", ok: false }];
  }
  const perChannel = caps.max_daily_change_pct_per_channel ?? 10;
  const weekly = caps.max_weekly_change_pct_total ?? 15;
  const holdout = caps.max_holdout_revenue_pct ?? 5;
  const protectedChannels = caps.protected_channels ?? [];
  const out: CapCheck[] = [];
  if (pl.type === "budget_change") {
    for (const c of pl.changes) {
      const pct = c.current_daily === 0 ? (c.proposed_daily === 0 ? 0 : Infinity) : (100 * (c.proposed_daily - c.current_daily)) / c.current_daily;
      out.push({
        label: `${channelName(c.channel)} ${Number.isFinite(pct) ? signedPercent(pct) : "from zero"}`,
        detail: `Limit ${perChannel}% per channel per day`,
        ok: Math.abs(pct) <= perChannel,
      });
    }
    const current = pl.changes.reduce((s, c) => s + c.current_daily, 0);
    const moved = pl.changes.reduce((s, c) => s + Math.abs(c.proposed_daily - c.current_daily), 0);
    const share = current > 0 ? (100 * moved) / current : 0;
    /* An upper bound: the API divides by every channel's budget and counts the
     * week's other approved changes from the ledger. */
    out.push({
      label: `Moves ${share.toFixed(1)}% of these channels' budget`,
      detail: `Limit ${weekly}% of all budget per week`,
      ok: share <= weekly,
    });
    const touched = pl.changes.filter((c) => protectedChannels.includes(c.channel) && c.proposed_daily !== c.current_daily);
    out.push({
      label: touched.length ? `Touches ${listJoin(touched.map((c) => channelName(c.channel)))}` : "No protected channels",
      detail: protectedChannels.length ? `Protected: ${listJoin(protectedChannels.map(channelName))}` : "None are protected",
      ok: touched.length === 0,
    });
  }
  if (pl.type === "launch_test") {
    out.push(
      risk
        ? {
            label: `${risk.estimate.toFixed(1)}% of revenue at risk`,
            detail: `Limit ${holdout}% for a holdout`,
            ok: risk.estimate <= holdout,
          }
        : { label: "Revenue at risk unknown", detail: "The design run has no estimate", ok: false },
    );
    out.push({
      label: protectedChannels.includes(pl.channel) ? `${channelName(pl.channel)} is protected` : "Channel can be held out",
      detail: protectedChannels.length ? `Protected: ${listJoin(protectedChannels.map(channelName))}` : "None are protected",
      ok: !protectedChannels.includes(pl.channel),
    });
  }
  return out;
}
