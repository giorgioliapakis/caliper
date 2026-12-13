import type { Metadata } from "next";
import Link from "next/link";
import { TestTube01Icon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { StatCard, StatGrid } from "@/components/blocks/stat-card";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { Term } from "@/components/measure/term";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Status, type StatusTone } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  getExperiment,
  getExperiments,
  WORKSPACE,
  type AuditCheck,
  type ChangeList,
  type ExperimentSummary,
  type ExperimentView,
  type Finding,
} from "@/lib/caliper";
import { channelName, share, shortDate } from "@/lib/format";
import { cn } from "@/lib/utils";

export const metadata: Metadata = { title: "Experiments" };

/* Where a test is, in a marketer's words. */
const STATUS: Record<string, { label: string; tone: StatusTone }> = {
  designed: { label: "Designed", tone: "neutral" },
  launched: { label: "Running", tone: "green" },
  ended: { label: "Post-period", tone: "orange" },
  stopped: { label: "Stopped early", tone: "orange" },
  read_out: { label: "Read out", tone: "brand" },
  calibrated: { label: "In the model", tone: "brand" },
};

const TREATMENT: Record<string, string> = {
  geo_holdout: "Holdout",
  geo_scale_down: "Scale down",
  geo_scale_up: "Scale up",
};

const CHECK_TONE: Record<string, StatusTone> = { pass: "green", warn: "orange", fail: "red" };

const FINDING: Record<string, string> = {
  leak: "Leak into holdout regions",
  campaign_missing_exclusions: "Campaign without the exclusions",
  mid_test_edit: "Changed during the test",
  delivery_drop: "Delivery dropped",
};

type Interval = [number | null, number | null] | null;

const num = (v: number, digits = 0) => v.toLocaleString("en-US", { maximumFractionDigits: digits });

function intervalText(ci: Interval, digits = 0) {
  if (!ci) return "No interval";
  const [lo, hi] = ci;
  if (lo == null) return "No interval";
  return hi == null ? `at least ${num(lo, digits)}` : `${num(lo, digits)} to ${num(hi, digits)}`;
}

function dates(e: Pick<ExperimentSummary, "start_date" | "end_date">) {
  return e.start_date && e.end_date ? `${shortDate(e.start_date)} to ${shortDate(e.end_date)}` : "Not scheduled";
}

export default async function ExperimentsPage({ searchParams }: PageProps<"/experiments">) {
  const params = await searchParams;
  const list = await getExperiments();
  if (!list.ok) return <ApiProblem unreachable={list.unreachable} errors={list.errors} path="/experiments" />;
  const tests = list.data;
  const asked = typeof params.id === "string" ? params.id : undefined;
  const selectedId = asked ?? tests[0]?.experiment_id;
  const detail = selectedId ? await getExperiment(selectedId) : null;

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Experiments</PageHeaderTitle>
          <PageHeaderDescription>
            Geo tests Caliper designed, guards and reads out. Caliper never changes your ad accounts: each step is a
            change list your agent applies once a person approves it.
          </PageHeaderDescription>
        </PageHeaderContent>
      </PageHeader>

      {!tests.length ? (
        <NoData icon={TestTube01Icon} title="No tests yet">
          Your agent designs one on the loaded data with{" "}
          <Cmd>caliper design -w {WORKSPACE} --channel &lt;channel&gt; --start &lt;day&gt; --end &lt;day&gt;</Cmd>, then
          proposes its launch for a person to approve.
        </NoData>
      ) : (
        <>
          <Card className="gap-0 pb-0" data-slot="experiments">
            <CardHeader className="pb-3">
              <CardTitle>Tests</CardTitle>
              <CardDescription>Newest first. Pick one to see its design, monitoring and readout.</CardDescription>
            </CardHeader>
            <Table className="[&_td]:px-3 [&_th]:px-3">
              <TableHeader>
                <TableRow>
                  <TableHead>Channel</TableHead>
                  <TableHead>Test</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Runs</TableHead>
                  <TableHead className="text-right">Readout due</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {tests.map((t) => {
                  const st = STATUS[t.status] ?? { label: t.status, tone: "neutral" as const };
                  const active = t.experiment_id === selectedId;
                  return (
                    <TableRow key={t.experiment_id} data-experiment={t.experiment_id} className={cn(active && "bg-inset")}>
                      <TableCell className="font-medium whitespace-nowrap">
                        <Link href={`/experiments?id=${encodeURIComponent(t.experiment_id)}`} className="hover:underline">
                          {t.channel ? channelName(t.channel) : t.name}
                        </Link>
                      </TableCell>
                      <TableCell className="text-ink-2">{TREATMENT[t.type] ?? t.type}</TableCell>
                      <TableCell>
                        <Status tone={st.tone} className="text-[12.5px]">
                          {st.label}
                        </Status>
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-ink-2 tabular-nums">{dates(t)}</TableCell>
                      <TableCell className="text-right whitespace-nowrap text-ink-2 tabular-nums">
                        {t.readout_due ? shortDate(t.readout_due) : "Not set"}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </Card>

          {detail && !detail.ok ? (
            <p className="text-[12.5px] text-ink-3">{detail.errors[0]?.message ?? "This test couldn't be loaded."}</p>
          ) : detail ? (
            <TestDetail e={detail.data} />
          ) : null}
        </>
      )}
    </div>
  );
}

function TestDetail({ e }: { e: ExperimentView }) {
  const d = e.design;
  const flags = d.flags ?? [];
  return (
    <div className="flex flex-col gap-6" data-slot="experiment-detail" data-experiment={e.experiment_id}>
      <StatGrid>
        <StatCard
          label="Revenue at risk"
          value={`${d.revenue_at_risk_pct.toFixed(1)}%`}
          hint={d.risk.roi_source === "assumed" ? "Of revenue over the test, at an assumed return" : "Of revenue over the test, from the latest fit"}
        />
        <StatCard
          label="Smallest effect it detects"
          value={share(d.mde_pct)}
          hint={`Of ${d.kpi} in the test regions`}
        />
        <StatCard
          label="Power"
          value={d.power == null ? "Unknown" : share(d.power)}
          hint={d.power == null ? "No fit says what effect to expect" : "Chance of detecting the expected effect"}
        />
        <StatCard
          label="Regions"
          value={`${d.treatment_geos.length} of ${d.treatment_geos.length + d.control_geos.length}`}
          hint={`${TREATMENT[d.treatment_type] ?? d.treatment_type} on ${channelName(d.channel)}`}
        />
      </StatGrid>

      {flags.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Before approving</CardTitle>
            <CardDescription>What the design flagged.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-1.5">
            {flags.map((f) => (
              <Status key={f.code} tone="orange" className="text-[12.5px]">
                {f.message}
              </Status>
            ))}
          </CardContent>
        </Card>
      )}

      <ChangeListCard title="Change list" list={d.change_list} description="What your agent applies to launch the test." />

      {(e.audit || e.monitoring.length > 0) && (
      <Card data-slot="guard">
        <CardHeader>
          <CardTitle>Guard</CardTitle>
          <CardDescription>
            The ad-account checks before launch, and what daily monitoring found. Each problem became a fix proposal.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {e.audit ? (
            <div className="flex flex-col gap-1.5">
              <p className="text-[12px] text-ink-3">Setup audit, {shortDate(e.audit.checked_on)}</p>
              {e.audit.checks.map((c: AuditCheck, i: number) => (
                <div key={`${c.platform}-${c.check}-${i}`} className="flex flex-wrap items-baseline gap-x-2">
                  <Status tone={CHECK_TONE[c.status] ?? "neutral"} className="text-[12.5px]">
                    {c.message}
                  </Status>
                  <span className="text-[11.5px] text-ink-3">{c.platform}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-[12.5px] text-ink-3">Not audited before launch.</p>
          )}
          {e.alerts.length ? (
            <div className="flex flex-col gap-1.5" data-slot="alerts">
              <p className="text-[12px] text-ink-3">Alerts</p>
              {e.alerts.map((f: Finding) => (
                <div key={f.finding_id} className="flex flex-col gap-0.5" data-finding={f.kind}>
                  <Status tone="red" className="text-[12.5px]">
                    {FINDING[f.kind] ?? f.kind} on {f.platform}, since {shortDate(f.first_seen)}
                  </Status>
                  <p className="pl-4 text-[12.5px] text-ink-3">{f.message}</p>
                </div>
              ))}
            </div>
          ) : e.monitoring.length ? (
            <p className="text-[12.5px] text-ink-3">
              Monitored {e.monitoring.length} platform-days; nothing leaked or changed.
            </p>
          ) : null}
        </CardContent>
      </Card>
      )}

      {e.reversal && (
        <ChangeListCard
          title="Reversal"
          list={e.reversal}
          description={`What undoes the launch. The readout waits for the post-period${e.readout_due ? `, to ${shortDate(e.readout_due)}` : ""}.`}
        />
      )}

      <Card data-slot="readout">
        <CardHeader>
          <CardTitle>Readout</CardTitle>
          <CardDescription>
            Every geo method on the same regions, each with its own <Term k="interval">interval</Term>.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {e.readout ? (
            <>
              <p className="text-[13px] text-ink">{e.readout.conclusion}</p>
              <Table className="[&_td]:px-3 [&_th]:px-3">
                <TableHeader>
                  <TableRow>
                    <TableHead>Method</TableHead>
                    <TableHead className="text-right">Effect on {d.kpi}</TableHead>
                    <TableHead className="text-right">Interval</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {e.readout.methods.map((m) => (
                    <TableRow key={m.method}>
                      <TableCell className={cn(m.method === e.readout?.primary_method && "font-medium")}>
                        {m.method.replace("_", " ")}
                        {m.method === e.readout?.primary_method ? " (the answer)" : ""}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{m.lift == null ? "None" : num(m.lift)}</TableCell>
                      <TableCell className="text-right text-ink-2 tabular-nums">{intervalText(m.ci as Interval)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              {e.calibrated_by && (
                <p className="text-[12px] text-ink-3">The model uses this readout as its prior for {channelName(d.channel)}.</p>
              )}
            </>
          ) : (
            <p className="text-[12.5px] text-ink-3">
              {e.readout_due ? `Due once the data covers ${shortDate(e.readout_due)}: ` : "After the test: "}
              <Cmd>caliper readout {e.experiment_id}</Cmd>
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function ChangeListCard({ title, list, description }: { title: string; list: ChangeList; description: string }) {
  return (
    <Card data-slot={`change-list-${list.purpose}`}>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <ol className="flex flex-col gap-2">
          {list.changes.map((c) => (
            <li key={c.change_id} className="flex gap-2 text-[13px]">
              <code className="font-mono text-[11.5px] text-ink-3">{c.change_id}</code>
              <span className="text-ink">{c.detail}</span>
            </li>
          ))}
        </ol>
        {(list.notes ?? []).length > 0 && (
          <ul className="flex flex-col gap-1 border-t border-line pt-3">
            {(list.notes ?? []).map((n) => (
              <li key={n} className="text-[12.5px] text-ink-3">
                {n}
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}
