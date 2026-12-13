import type { Metadata } from "next";
import { DatabaseIcon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { StatCard, StatGrid } from "@/components/blocks/stat-card";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { KpiChecks } from "@/components/caliper/kpi-checks";
import { Term } from "@/components/measure/term";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Status, type StatusTone } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { getDataHealth, getReadiness, getSettings, READINESS_KPI, WORKSPACE, type DataHealth } from "@/lib/caliper";
import { channelName, compactMoney, daysAgo, money, relativeTime, share, shortDate } from "@/lib/format";

export const metadata: Metadata = { title: "Data health" };

/* Freshness by the age of the last complete day. The prepare-data skill ends the
 * complete range 3 days before the pull, so the newest numbers have settled: up to 3
 * days is fresh; a week is worth a look; more is stale. */
const SETTLE_DAYS = 3;
function freshness(lastDay: string): { label: string; tone: StatusTone } {
  const age = daysAgo(lastDay);
  if (age <= SETTLE_DAYS) return { label: "Fresh", tone: "green" };
  if (age <= 7) return { label: `${age} days behind`, tone: "orange" };
  return { label: `Stale, ${age} days`, tone: "red" };
}

const dayGap = (from: string, to: string) => Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);

/* A channel whose spend ends well before the complete range does stopped, or its
 * export is missing days. Either way the model sees zero spend there. */
function channelSpan(c: DataHealth["channels"][number], end: string | undefined): { label: string; tone: StatusTone } {
  if (!c.last_spend_day) return { label: "Unknown", tone: "neutral" };
  // a pause the company declared (channels.active_to) is expected, not a problem
  if (c.active_to && end && c.active_to < end && c.last_spend_day <= c.active_to)
    return { label: `Paused after ${shortDate(c.active_to)}`, tone: "neutral" };
  const flags = c.flags ?? [];
  const gap = end ? dayGap(c.last_spend_day, end) : 0;
  if (gap > 7 || flags.includes("W_DATA_CHANNEL_WENT_DARK"))
    return { label: `No spend after ${shortDate(c.last_spend_day)}`, tone: "orange" };
  if (flags.includes("W_DATA_CHANNEL_ENDS_EARLY"))
    return { label: `Ends early: last spend ${shortDate(c.last_spend_day)}`, tone: "orange" };
  // green only when nothing was flagged about it at load
  if (flags.length) return { label: "Spending, flagged", tone: "orange" };
  return { label: "Spending", tone: "green" };
}

export default async function DataHealthPage() {
  const [health, settings, readiness] = await Promise.all([getDataHealth(), getSettings(), getReadiness()]);
  const kpiChecks = readiness.ok ? (readiness.data?.report.kpi_checks ?? []) : [];
  if (!health.ok) return <ApiProblem unreachable={health.unreachable} errors={health.errors} path="/data-health" />;
  const currency = settings.ok ? settings.data.brand.reporting_currency : "USD";
  const h = health.data;
  const channels = h.channels;
  const totalSpend = channels.reduce((s, c) => s + c.spend, 0);
  const geoCoverage = totalSpend ? channels.reduce((s, c) => s + c.spend * c.geo_coverage, 0) / totalSpend : null;
  const end = h.complete?.end;
  const fresh = end ? freshness(end) : null;
  const observed = h.kpi_observed_share;

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Data health</PageHeaderTitle>
          <PageHeaderDescription>
            What the newest data load holds. The model reads exactly the days your company says are complete, and
            skips days where the KPI wasn&apos;t recorded rather than reading them as zero.
          </PageHeaderDescription>
        </PageHeaderContent>
      </PageHeader>

      {!h.loaded ? (
        <NoData icon={DatabaseIcon} title="No data is loaded yet">
          Your agent prepares the data in Caliper&apos;s contract (the prepare-data skill), then checks and loads it
          with <Cmd>caliper data validate &lt;dir&gt;</Cmd> and <Cmd>caliper data load -w {WORKSPACE} &lt;dir&gt;</Cmd>.
          Only data loaded into this workspace shows here.
        </NoData>
      ) : (
        <>
          <StatGrid>
            <StatCard
              label="Complete through"
              value={end ? shortDate(end) : "Unknown"}
              hint={
                h.complete && fresh
                  ? `${fresh.label} · from ${shortDate(h.complete.start)}`
                  : "No complete range recorded"
              }
            />
            <StatCard
              label="Last KPI day recorded"
              value={h.last_observed_kpi_day ? shortDate(h.last_observed_kpi_day) : "None"}
              hint={
                h.last_observed_kpi_day && end && h.last_observed_kpi_day < end
                  ? `${dayGap(h.last_observed_kpi_day, end)} days before the range ends`
                  : `${h.kpi?.name ? capitalize(h.kpi.name) : "The KPI"}, in any region`
              }
            />
            <StatCard
              label="KPI observed"
              value={observed == null ? "Unknown" : share(observed)}
              hint="Of region-days in the range"
              progress={observed == null ? undefined : observed * 100}
              progressTone={observed != null && observed < 0.95 ? "orange" : "ink"}
            />
            <StatCard
              label="Geo coverage"
              value={geoCoverage == null ? "Unknown" : share(geoCoverage)}
              hint={totalSpend ? `Of ${compactMoney(totalSpend, currency)} spend placed in a region` : "Share of spend placed in a region"}
              progress={geoCoverage == null ? undefined : geoCoverage * 100}
              progressTone={geoCoverage != null && geoCoverage < 0.9 ? "orange" : "ink"}
            />
          </StatGrid>

          <Card className="gap-0 pb-0" data-slot="channels-health">
            <CardHeader className="pb-3">
              <CardTitle>Channels</CardTitle>
              <CardDescription>
                {h.load?.loaded_at ? `Loaded ${relativeTime(h.load.loaded_at)}` : "Load time unknown"}
                {h.load?.origin ? ` from ${h.load.origin}` : ""}.{" "}
                {h.complete ? (
                  <>
                    <Term k="completeThrough">Complete range</Term> {shortDate(h.complete.start)} to {shortDate(h.complete.end)}.
                  </>
                ) : null}
              </CardDescription>
            </CardHeader>
            {h.load && !h.load.snapshot_available ? (
              <CardContent className="pb-4">
                <p className="text-[12.5px] text-ink-3">
                  This load&apos;s snapshot isn&apos;t in this server&apos;s storage, so only its range and warnings are
                  known. Load the data again here to see each channel.
                </p>
              </CardContent>
            ) : (
              <Table className="[&_td]:px-3 [&_th]:px-3">
                <TableHeader>
                  <TableRow>
                    <TableHead>Channel</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Days with spend</TableHead>
                    <TableHead className="text-right">
                      <Term k="geoCoverage">Geo coverage</Term>
                    </TableHead>
                    <TableHead className="text-right">Spend</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {channels.map((c) => {
                    const span = channelSpan(c, end);
                    return (
                      <TableRow key={c.channel_id} data-channel={c.channel_id}>
                        <TableCell className="font-medium whitespace-nowrap">{channelName(c.channel_id)}</TableCell>
                        <TableCell>
                          <Status tone={span.tone} className="text-[12.5px]">
                            {span.label}
                          </Status>
                        </TableCell>
                        <TableCell className="whitespace-nowrap text-ink-2 tabular-nums">
                          {c.first_spend_day && c.last_spend_day
                            ? c.first_spend_day === c.last_spend_day
                              ? shortDate(c.first_spend_day)
                              : `${shortDate(c.first_spend_day)} to ${shortDate(c.last_spend_day)}`
                            : "Unknown"}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          <span className={c.geo_coverage < 0.9 ? "text-orange" : undefined}>
                            {share(c.geo_coverage)}
                          </span>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{money(c.spend, currency)}</TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </Card>

          <Card data-slot="load-warnings">
            <CardHeader>
              <CardTitle>Flagged when loaded</CardTitle>
              <CardDescription>
                Warnings from <Cmd>caliper data validate</Cmd>. The data loaded anyway; each is worth fixing at the
                source and loading again.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col">
              {h.warnings.length ? (
                h.warnings.map((w) => (
                  <div
                    key={`${w.code}-${w.table ?? ""}`}
                    data-warning={w.code}
                    className="flex flex-col gap-1 border-b border-line py-2.5 first:pt-0 last:border-b-0 last:pb-0"
                  >
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                      <span className="text-[13px] font-medium text-ink">{w.message ?? w.code}</span>
                      <code className="font-mono text-[11.5px] text-ink-3">{w.code}</code>
                    </div>
                    {w.hint ? <p className="text-[12.5px] text-ink-3">{w.hint}</p> : null}
                  </div>
                ))
              ) : (
                <p className="text-[12.5px] text-ink-3">Nothing was flagged when this data was loaded.</p>
              )}
            </CardContent>
          </Card>

          {kpiChecks.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>
                  <Term k="readiness">Readiness</Term> checks on {READINESS_KPI}
                </CardTitle>
                <CardDescription>
                  <Term k="kpiObserved">KPI coverage</Term> and other checks, in plain English.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-2">
                <KpiChecks checks={kpiChecks} kpi={READINESS_KPI} />
                {readiness.ok && readiness.data && readiness.data.source !== "live" && (
                  <p className="text-[12px] text-ink-3">From a saved readiness report, not the data loaded now.</p>
                )}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}

const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
