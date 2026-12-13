/* Joins the model's ROI answers with the readiness report, per channel. Pure. */

import type { Answer, ChannelReadiness, Check, ConfoundedGroup, Readiness } from "@/lib/caliper";
import { share } from "@/lib/format";

export type ChannelRow = {
  channel: string;
  answer: Answer | null;
  readiness: ChannelReadiness | null;
  /** every caveat on the answer, in the API's order */
  caveats: string[];
};

export type ChannelBlock =
  | { kind: "single"; row: ChannelRow }
  | { kind: "group"; group: ConfoundedGroup; rows: ChannelRow[] };

/** The channel an ROI answer is about. ROI answers always carry it; an answer
 *  about no channel is keyed by its question. */
export function answerChannel(a: Answer) {
  return a.channel ?? a.question;
}

/** Caveats every answer carries ("Not graded yet…"). Pages show these once,
 *  next to the list, and each row shows the rest, so every caveat stays
 *  visible without repeating the same sentence on every row. */
/* Both intervals an answer carries: the model's own (raw) and, for return,
 * the calibrated one decision-ready is read from (D309). Labels follow the
 * recorded level rather than assuming 90%. */
export function levelLabel(level: number | null | undefined, kind: "raw" | "calibrated") {
  const pct = `${Math.round((level ?? 0.9) * 100)}%`;
  return kind === "raw" ? `model's own ${pct} interval` : `calibrated ${pct} interval`;
}

/** The D191 verdict on the model's own interval, shown beside the calibrated one. */
export function rawVerdict(a: Answer) {
  return `Model's own interval: ${a.raw_decision_ready ? "ready" : "not ready"}`;
}

/** Every interval bound worth fitting on an axis: raw and calibrated. */
export function intervalSpans(answers: (Answer | null | undefined)[]) {
  const spans: { low: number; high: number }[] = [];
  for (const a of answers) {
    if (!a || a.ci_low == null || a.ci_high == null) continue;
    spans.push({ low: a.ci_low, high: a.ci_high });
    const cal = a.calibrated_interval;
    if (cal) spans.push({ low: cal.ci_low, high: cal.ci_high });
  }
  return spans;
}

export function sharedCaveats(answers: Answer[]): string[] {
  if (answers.length < 2) return [];
  const [first, ...rest] = answers;
  return (first!.caveats ?? []).filter((c) => rest.every((a) => (a.caveats ?? []).includes(c)));
}

/** The caveats particular to one answer: all of them except the shared ones. */
export function ownCaveats(caveats: string[], shared: string[]) {
  return caveats.filter((c) => !shared.includes(c));
}

export function channelRows(answers: Answer[], readiness: Readiness | null): ChannelBlock[] {
  const report = readiness?.report;
  const byChannel = new Map<string, ChannelRow>();
  const row = (channel: string) => {
    let r = byChannel.get(channel);
    if (!r) {
      r = { channel, answer: null, readiness: null, caveats: [] };
      byChannel.set(channel, r);
    }
    return r;
  };
  for (const a of answers) {
    const r = row(answerChannel(a));
    r.answer = a;
    r.caveats = a.caveats ?? [];
  }
  for (const c of report?.channels ?? []) row(c.channel).readiness = c;

  const score = (r: ChannelRow) => r.answer?.estimate ?? -Infinity;
  const grouped = new Set<string>();
  const blocks: (ChannelBlock & { score: number })[] = []; // score: sort key, the best estimate in the block
  for (const g of report?.groups ?? []) {
    const rows = g.channels.map(row).sort((a, b) => score(b) - score(a));
    rows.forEach((r) => grouped.add(r.channel));
    blocks.push({ kind: "group", group: g, rows, score: Math.max(...rows.map(score)) });
  }
  for (const r of byChannel.values()) {
    if (!grouped.has(r.channel)) blocks.push({ kind: "single", row: r, score: score(r) });
  }
  return blocks.sort((a, b) => b.score - a.score);
}

/** One plain sentence per failing check, worst first. The API's own
 *  explanation (with the numbers) stays in the expanded details. */
export function readinessReasons(r: ChannelReadiness, name: (id: string) => string = (id) => id) {
  const rank = { red: 0, amber: 1, green: 2 } as const;
  const tangled = r.tangled_with?.length ? r.tangled_with.map(name).join(" and ") : null;
  const plain: Record<string, (value: number | null) => string> = {
    history: (v) => `Only ${v ?? "a few"} days of spend history; a year or more is better.`,
    variation: () => "Its spend barely changes from week to week, so there's little for the model to learn from.",
    collinearity: () =>
      tangled
        ? `Its spend rises and falls with ${tangled}, so the model can't tell their effects apart.`
        : "Its spend is mostly explained by other channels and the season.",
    demand_following: () => "Its budget follows sales, which can look like the ads are working when they aren't.",
    spend_share: () => "It's a small share of spend, so its range will stay wide.",
    detectability: () => "Its likely effect is small next to normal swings in revenue.",
    geo_coverage: (v) =>
      v === null
        ? "Some of its spend isn't mapped to a region."
        : `Only ${share(v)} of its spend is mapped to a region.`,
  };
  return r.checks
    .filter((c) => c.status !== "green")
    .sort((a, b) => rank[a.status] - rank[b.status])
    .map((c) => plain[c.name]?.(c.value ?? null) ?? c.explanation);
}

/** The readiness report's KPI checks in plain English: one sentence each. */
export function kpiCheckSentence(check: Check, kpi: string) {
  const KPI = kpi.replace(/^\w/, (c) => c.toUpperCase());
  if (check.name === "kpi_coverage" && check.value !== null && check.value !== undefined) {
    const recorded = share(check.value);
    const missing = share(1 - check.value);
    if (check.status === "green")
      return `${KPI} is recorded for ${recorded} of region-days (one region on one day), so there are enough days to learn from.`;
    if (check.status === "amber")
      return `${KPI} is missing for ${missing} of region-days (one region on one day). Missing days are left out, not counted as zero, so the model has a little less to learn from.`;
    return `${KPI} is missing for ${missing} of region-days (one region on one day): too many gaps to measure anything. Fill them in before modelling.`;
  }
  if (check.name === "kpi_variation")
    return check.status === "green"
      ? `${KPI} rises and falls over time, so there's something for the model to explain.`
      : `${KPI} doesn't change over time (or is all zero), so there's nothing for the model to explain.`;
  return check.explanation;
}

export const CHECK_NAMES: Record<string, string> = {
  history: "History",
  recent_spend: "Spending up to the end",
  variation: "Spend variation",
  collinearity: "Separable from other channels",
  demand_following: "Spend follows demand",
  spend_share: "Share of budget",
  detectability: "Effect stands out from noise",
  geo_coverage: "Spend placed in a region",
  kpi: "KPI data usable",
  kpi_coverage: "KPI recorded",
  kpi_variation: "KPI varies",
};
