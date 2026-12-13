/* Formatting shared by every page. Numbers are tabular and rounded for people;
 * the API keeps full precision. */

const CHANNEL_NAMES: Record<string, string> = {
  google_search: "Google Search",
  google_pmax: "Performance Max",
  google: "Google Ads",
  meta: "Meta",
  facebook: "Facebook",
  instagram: "Instagram",
  tiktok: "TikTok",
  youtube: "YouTube",
  tv: "TV",
  ctv: "Connected TV",
  radio: "Radio",
  ooh: "Out of home",
  snap: "Snapchat",
  pinterest: "Pinterest",
  linkedin: "LinkedIn",
  microsoft: "Microsoft Ads",
  amazon: "Amazon Ads",
  reddit: "Reddit",
  email: "Email",
  affiliate: "Affiliates",
};

/** "google_search" → "Google Search"; unknown ids are title-cased. */
export function channelName(id: string) {
  return CHANNEL_NAMES[id] ?? id.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Replace raw channel ids inside API prose ("alternate meta and tiktok") with their names. */
export function humanizeChannels(text: string, ids: string[]) {
  return ids
    .slice()
    .sort((a, b) => b.length - a.length)
    .reduce((out, id) => out.replace(new RegExp(`\\b${id}\\b`, "g"), channelName(id)), text);
}

export function listJoin(items: string[]) {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

const moneyCache = new Map<string, Intl.NumberFormat>();
function moneyFormat(currency: string) {
  let f = moneyCache.get(currency);
  if (!f) {
    f = new Intl.NumberFormat("en-US", { style: "currency", currency, maximumFractionDigits: 0 });
    moneyCache.set(currency, f);
  }
  return f;
}

export const money = (value: number, currency = "USD") => moneyFormat(currency).format(value).replace("-", "−");
export const signedMoney = (value: number, currency = "USD") =>
  `${value > 0 ? "+" : value < 0 ? "−" : ""}${moneyFormat(currency).format(Math.abs(value))}`;

/** Compact money for tight cells: $1.2k, $3.4M. */
export function compactMoney(value: number, currency = "USD") {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency,
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(value);
}

/** Return on ad spend as a multiple: 3.1×. */
export const multiple = (value: number, digits = 1) => `${value.toFixed(digits)}×`;
export const intervalText = (low: number, high: number, fmt: (v: number) => string = multiple) =>
  `${fmt(low)} to ${fmt(high)}`;

export const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

/** A share (0 to 1) as a percentage that never rounds a gap away: 0.9996 is "99.9%", never
 * "100.0%", and 0.0004 is "0.1%", never "0.0%". Only exactly 1 and 0 read "100%" and "0%". */
export function share(value: number) {
  if (value >= 1) return "100%";
  if (value <= 0) return "0%";
  const tenths = value > 0.5 ? Math.floor(value * 1000) : Math.ceil(value * 1000);
  return `${(tenths / 10).toFixed(1)}%`;
}
export const signedPercent = (value: number, digits = 1) =>
  `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(digits)}%`;

const dayFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const dayShortFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });

/** Milliseconds for an API date or timestamp. A day ("2026-10-12") is midnight UTC; a
 * timestamp without an offset is UTC too. The API sends offsets, but a browser reads an
 * offset-less timestamp as local time, which once showed a fresh load as "11 hours ago". */
export function parseTime(iso: string) {
  if (iso.length === 10) return Date.parse(`${iso}T00:00:00Z`);
  return Date.parse(/(?:Z|[+-]\d\d:?\d\d)$/i.test(iso) ? iso : `${iso}Z`);
}

/** "2026-10-12" or an ISO timestamp → "Oct 12, 2026". */
export const shortDate = (iso: string) => dayFmt.format(parseTime(iso));
/** "Oct 12". A timestamp is shown in `timeZone` (the brand's reporting zone, so a decision
 * reads on the day it was made there); a calendar day ("2026-10-12") is that day anywhere. */
export function monthDay(iso: string, timeZone = "UTC") {
  if (iso.length === 10 || timeZone === "UTC") return dayShortFmt.format(parseTime(iso));
  try {
    return new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone }).format(parseTime(iso));
  } catch {
    return dayShortFmt.format(parseTime(iso)); // an unknown zone: UTC rather than nothing
  }
}

/** Whole days from `iso` to now (positive in the past). */
export function daysAgo(iso: string, now = Date.now()) {
  return Math.floor((now - parseTime(iso)) / 86_400_000);
}

const rtf = new Intl.RelativeTimeFormat("en-US", { numeric: "auto" });

/** "3 hours ago", "yesterday", "in 6 days". */
export function relativeTime(iso: string, now = Date.now()) {
  const seconds = (parseTime(iso) - now) / 1000;
  const abs = Math.abs(seconds);
  if (abs < 60) return "just now";
  if (abs < 3600) return rtf.format(Math.round(seconds / 60), "minute");
  if (abs < 86_400) return rtf.format(Math.round(seconds / 3600), "hour");
  if (abs < 86_400 * 30) return rtf.format(Math.round(seconds / 86_400), "day");
  return shortDate(iso);
}

/** "agent:budget-scout" → "budget-scout"; "user:owner@example.com" → "owner@example.com". */
export function actorName(actor: string) {
  const [kind, ...rest] = actor.split(":");
  const id = rest.join(":");
  if (kind === "system" && id === "auto-approve") return "Auto-approval";
  return id || actor;
}

export const actorKind = (actor: string) => actor.split(":")[0] ?? "user";
