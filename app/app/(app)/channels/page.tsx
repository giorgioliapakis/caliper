import type { Metadata } from "next";
import { ChartLineData02Icon, DatabaseIcon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderActions,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { KpiChecks } from "@/components/caliper/kpi-checks";
import { DemoNotice, ModelStamp } from "@/components/caliper/model-stamp";
import { ReadinessList } from "@/components/caliper/readiness-list";
import { RoiTable } from "@/components/caliper/roi-table";
import { intervalDomain, intervalTicks } from "@/components/measure/interval-scale";
import { Term } from "@/components/measure/term";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { getChannelRoi, getReadiness, getRuns, READINESS_KPI, WORKSPACE } from "@/lib/caliper";
import { intervalSpans, answerChannel, channelRows, sharedCaveats } from "@/lib/channels";
import { humanizeChannels, relativeTime } from "@/lib/format";

export const metadata: Metadata = { title: "Channels" };

export default async function ChannelsPage() {
  const [roi, readiness, runs] = await Promise.all([getChannelRoi(), getReadiness(), getRuns("fit", 1)]);
  if (!roi.ok) return <ApiProblem unreachable={roi.unreachable} errors={roi.errors} path="/channels" />;

  const report = readiness.ok ? readiness.data : null;
  const latest = runs.ok ? runs.data[0] : undefined;
  const blocks = channelRows(roi.data, report);
  const shared = sharedCaveats(roi.data);
  const allChannels = [...new Set([...roi.data.map(answerChannel), ...(report?.report.channels.map((c) => c.channel) ?? [])])];
  const spans = intervalSpans(roi.data);
  const domain = spans.length ? intervalDomain(spans, { step: 1, include: [0, 1] }) : ([0, 4] as const);
  const ticks = intervalTicks(domain);

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Channels</PageHeaderTitle>
          <PageHeaderDescription>
            What each channel returns for every dollar spent, from the latest model. Every estimate comes with its{" "}
            <Term k="interval">90% interval</Term>, and only decision-ready ones are worth acting on.
          </PageHeaderDescription>
        </PageHeaderContent>
        {latest && (
          <PageHeaderActions>
            <ModelStamp run={latest} />
          </PageHeaderActions>
        )}
      </PageHeader>

      {latest && <DemoNotice run={latest} />}

      <Card>
        <CardHeader>
          <CardTitle>Return on ad spend</CardTitle>
          <CardDescription>
            Revenue per dollar of spend. Hover a bar for its exact range.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {roi.data.length ? (
            <RoiTable blocks={blocks} domain={domain} ticks={ticks} allChannels={allChannels} shared={shared} />
          ) : (
            <NoData icon={ChartLineData02Icon} title="No model has been fitted yet">
              Once data is loaded, run <Cmd>caliper fit --engine meridian</Cmd> and each channel&apos;s return shows up
              here with its interval.
            </NoData>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>
            <Term k="readiness">Can the data answer it?</Term>
          </CardTitle>
          <CardDescription>
            {report
              ? humanizeChannels(report.report.summary, allChannels)
              : "Readiness checks history, spend variation and overlap between channels, then says what would fix each gap."}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {report ? (
            <>
              {(report.report.kpi_checks ?? []).length > 0 && (
                <div className="mb-3 flex flex-col gap-2 border-b border-line pb-3">
                  <h3 className="text-[13px] font-medium text-ink">
                    {READINESS_KPI.replace(/^\w/, (c) => c.toUpperCase())} data, which every channel depends on
                  </h3>
                  <KpiChecks checks={report.report.kpi_checks ?? []} kpi={READINESS_KPI} />
                </div>
              )}
              <ReadinessList channels={report.report.channels} allChannels={allChannels} />
              {report.source !== "live" && (
                <p className="mt-3 border-t border-line pt-2.5 text-[12px] text-ink-3">
                  Saved report{report.computed_at ? `, ${relativeTime(report.computed_at)}` : ""}.{" "}
                  {report.note ?? "Not computed from the data loaded now."}
                </p>
              )}
            </>
          ) : (
            <NoData icon={DatabaseIcon} title="No data is loaded yet">
              Load your media and KPI data into this workspace with <Cmd>caliper data load -w {WORKSPACE} &lt;dir&gt;</Cmd> (the
              first-load skill walks through it). Readiness is computed from it.
            </NoData>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
