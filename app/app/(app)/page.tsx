import type { Metadata } from "next";
import Link from "next/link";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowRight01Icon, ChartLineData02Icon, CheckmarkBadge01Icon, Clock01Icon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderActions,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { StatCard, StatGrid } from "@/components/blocks/stat-card";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { DemoNotice, ModelStamp } from "@/components/caliper/model-stamp";
import { IntervalBar } from "@/components/measure/interval-bar";
import { intervalDomain } from "@/components/measure/interval-scale";
import { ReadinessBadge } from "@/components/measure/readiness-badge";
import { Term } from "@/components/measure/term";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Status, type StatusTone } from "@/components/ui/status";
import {
  effectiveStatus,
  getActivity,
  getChannelRoi,
  getProposals,
  getReadiness,
  getRoiChanges,
  getRuns,
  getSettings,
  type ChannelChange,
  type Proposal,
  type RunSummary,
  type ActivityEvent,
} from "@/lib/caliper";
import { intervalSpans, levelLabel, rawVerdict, answerChannel, ownCaveats, sharedCaveats } from "@/lib/channels";
import {
  actorKind,
  actorName,
  channelName,
  humanizeChannels,
  listJoin,
  monthDay,
  multiple,
  parseTime,
  relativeTime,
  signedMoney,
} from "@/lib/format";
import { proposalTitle } from "@/lib/proposals";

export const metadata: Metadata = { title: "Overview" };

type FeedItem = { ts: string; tone: StatusTone; who: string; what: string; detail?: string | null };

function feed(
  runs: RunSummary[],
  events: ActivityEvent[],
  proposals: Map<string, Proposal>,
  currency: string,
): FeedItem[] {
  const title = (id: string | null) => {
    const p = id ? proposals.get(id) : undefined;
    return p ? proposalTitle(p, currency) : (id ?? "a proposal");
  };
  const items: FeedItem[] = runs
    .filter((r) => r.created_at && r.status === "succeeded")
    .map((r) => ({
      ts: r.created_at!,
      tone: r.converged === false ? "orange" : "neutral",
      who: "Model",
      what: `refreshed${r.data_through ? ` with data through ${monthDay(r.data_through)}` : ""}`,
      detail: r.reason?.replace(/^Demo data:[^.]*\.[^.]*\.\s*/, "") || null,
    }));
  for (const e of events) {
    const who = `${actorName(e.actor)}${actorKind(e.actor) === "agent" ? " (agent)" : ""}`;
    if (e.action === "proposal.create")
      items.push({ ts: e.ts, tone: "brand", who, what: `proposed: ${title(e.target)}`, detail: null });
    else if (e.action === "proposal.approve")
      items.push({ ts: e.ts, tone: "green", who, what: `approved: ${title(e.target)}`, detail: e.reason });
    else if (e.action === "proposal.reject")
      items.push({ ts: e.ts, tone: "neutral", who, what: `rejected: ${title(e.target)}`, detail: e.reason });
    else if (e.action === "proposal.expire")
      items.push({ ts: e.ts, tone: "neutral", who: "Caliper", what: "expired proposals a newer model replaced", detail: null });
    else if (e.action === "proposal.apply")
      items.push({ ts: e.ts, tone: "brand", who, what: `applied: ${title(e.target)}`, detail: null });
  }
  return items.sort((a, b) => parseTime(b.ts) - parseTime(a.ts)).slice(0, 7);
}

/* Channels whose answer moved between the latest two fits, biggest move first.
 * Each side keeps its interval; there's no difference of estimates, because
 * that number would have no interval of its own. */
function roiMoves(changes: ChannelChange[]) {
  const move = (c: ChannelChange) =>
    c.before?.estimate != null && c.after?.estimate != null ? Math.abs(c.after.estimate - c.before.estimate) : Infinity;
  return [...changes].sort((a, b) => move(b) - move(a));
}

function readyChange(c: ChannelChange) {
  const was = !!c.before?.decision_ready;
  const now = !!c.after?.decision_ready;
  if (!c.before) return "New in this model";
  if (!c.after) return "Not in this model";
  if (was === now) return null;
  return now ? "Now decision-ready" : "No longer decision-ready";
}

export default async function OverviewPage() {
  const [roi, proposals, readiness, runs, activity, settings, changes] = await Promise.all([
    getChannelRoi(),
    getProposals(),
    getReadiness(),
    getRuns("fit", 5),
    getActivity(40),
    getSettings(),
    getRoiChanges(),
  ]);
  if (!roi.ok) return <ApiProblem unreachable={roi.unreachable} errors={roi.errors} path="/" />;

  const currency = settings.ok ? settings.data.brand.reporting_currency : "USD";
  const answers = roi.data;
  const ready = answers.filter((a) => a.decision_ready && a.estimate !== null && a.ci_low !== null && a.ci_high !== null);
  const notReadyAnswers = answers.filter((a) => !a.decision_ready);
  const notReady = notReadyAnswers.map((a) => channelName(answerChannel(a)));
  const allProposals = proposals.ok ? proposals.data : [];
  const pending = allProposals.filter((p) => effectiveStatus(p) === "pending");
  const report = readiness.ok ? readiness.data?.report : undefined;
  const allChannels = [...new Set([...answers.map(answerChannel), ...(report?.channels.map((c) => c.channel) ?? [])])];
  const fits = runs.ok ? runs.data : [];
  const latest = fits[0];
  const items = feed(fits, activity.ok ? activity.data : [], new Map(allProposals.map((p) => [p.id, p])), currency);
  const domain = ready.length ? intervalDomain(intervalSpans(ready), { step: 1, include: [0, 1] }) : ([0, 4] as const);
  const readyCount = report?.channels.filter((c) => c.status === "green").length ?? 0;
  const shared = sharedCaveats(answers);
  const allIds = answers.map(answerChannel);
  const human = (c: string) => humanizeChannels(c, allIds);
  const moves = changes.ok && changes.data.status === "compared" ? roiMoves(changes.data.channels ?? []) : [];
  const notComparable = changes.ok && changes.data.status === "not_comparable" ? changes.data.reason : null;
  /* Each side's interval at its own level: two fits needn't use the same one. */
  const range = (a: ChannelChange["before"]) =>
    a?.ci_low != null && a?.ci_high != null
      ? `${Math.round((a.ci_level ?? 0.9) * 100)}% interval ${multiple(a.ci_low)} to ${multiple(a.ci_high)}`
      : "no interval";
  const calRange = (a: ChannelChange["before"]) =>
    a?.calibrated_interval
      ? `${multiple(a.calibrated_interval.ci_low)} to ${multiple(a.calibrated_interval.ci_high)}`
      : "none";

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Overview</PageHeaderTitle>
          <PageHeaderDescription>
            What changed since the last model, what you can act on, and what&apos;s waiting for your decision.
          </PageHeaderDescription>
        </PageHeaderContent>
        {latest && (
          <PageHeaderActions>
            <ModelStamp run={latest} />
          </PageHeaderActions>
        )}
      </PageHeader>

      <DemoNotice run={latest} />

      {!answers.length && (
        <NoData icon={ChartLineData02Icon} title="No model has been fitted yet">
          Load data, then run <Cmd>caliper fit --engine meridian</Cmd>. Decision-ready claims, readiness and proposals
          appear here once the first model lands.
        </NoData>
      )}

      {answers.length > 0 && (
        <StatGrid>
          <StatCard
            label="Decision-ready claims"
            value={`${ready.length} of ${answers.length}`}
            hint={ready.length ? listJoin(ready.map((a) => channelName(answerChannel(a)))) : "None yet"}
          />
          <StatCard
            label="Waiting for approval"
            value={String(pending.length)}
            hint={
              pending.length
                ? `Oldest proposed ${relativeTime(pending.reduce((o, p) => (p.created_at < o ? p.created_at : o), pending[0]!.created_at))}`
                : "Nothing to decide"
            }
          />
          <StatCard
            label="Channels ready to model"
            value={report ? `${readyCount} of ${report.channels.length}` : "Not checked"}
            hint={
              report
                ? `${report.groups.length ? `${report.groups.reduce((n, g) => n + g.channels.length, 0)} measured together` : "None tangled together"}`
                : "Load data to check"
            }
          />
          <StatCard
            label="Data through"
            value={latest?.data_through ? monthDay(latest.data_through) : "Unknown"}
            hint={latest?.created_at ? `Model fitted ${relativeTime(latest.created_at)}` : "No model yet"}
          />
        </StatGrid>
      )}

      {answers.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
          <Card>
            <CardHeader>
              <CardTitle>
                <Term k="decisionReady">Decision-ready</Term> claims
              </CardTitle>
              <CardDescription>Solid enough to act on, each with its <Term k="interval">90% interval</Term>.</CardDescription>
              <CardAction>
                <Button size="sm" variant="quiet" render={<Link href="/channels" />} nativeButton={false}>
                  All channels
                  <HugeiconsIcon icon={ArrowRight01Icon} strokeWidth={2} />
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent className="flex flex-col">
              {ready.length ? (
                ready.map((a) => {
                  const name = channelName(answerChannel(a));
                  const own = ownCaveats(a.caveats ?? [], shared);
                  return (
                    <div
                      key={a.question}
                      data-slot="claim"
                      className="grid gap-x-6 gap-y-2 border-b border-line py-3 first:pt-1 last:border-b-0 sm:grid-cols-[minmax(0,1fr)_minmax(0,14rem)] sm:items-center"
                    >
                      <p className="text-[13px] leading-relaxed text-ink-2">
                        <span className="font-medium text-ink">{name}</span> returns{" "}
                        <span className="font-medium text-ink tabular-nums">{multiple(a.estimate!)}</span> per dollar,
                        somewhere between <span className="tabular-nums">{multiple(a.ci_low!)}</span> and{" "}
                        <span className="tabular-nums">{multiple(a.ci_high!)}</span> on the model&apos;s own interval
                        {a.calibrated_interval && (
                          <span data-slot="claim-calibrated">
                            , <span className="tabular-nums">{multiple(a.calibrated_interval.ci_low)}</span> to{" "}
                            <span className="tabular-nums">{multiple(a.calibrated_interval.ci_high)}</span> calibrated
                          </span>
                        )}
                        .
                        {own.map((c) => (
                          <span key={c} className="mt-0.5 block text-[12px] text-orange">
                            {human(c)}
                          </span>
                        ))}
                      </p>
                      <IntervalBar
                        estimate={a.estimate!}
                        low={a.ci_low!}
                        high={a.ci_high!}
                        domain={domain}
                        reference={1}
                        highlight
                        format={{ style: "multiple" }}
                        label={name}
                        levelLabel={levelLabel(a.ci_level, "raw")}
                        outer={
                          a.calibrated_interval
                            ? {
                                low: a.calibrated_interval.ci_low,
                                high: a.calibrated_interval.ci_high,
                                label: levelLabel(a.calibrated_interval.ci_level, "calibrated"),
                              }
                            : undefined
                        }
                      />
                    </div>
                  );
                })
              ) : (
                <p className="py-2 text-[13px] text-ink-3">
                  No claim is decision-ready yet. Ranges are still too wide to act on.
                </p>
              )}
              {notReady.length > 0 && (
                <div className="mt-1 border-t border-line pt-2.5 text-[12px] text-ink-3">
                  <p>Not decision-ready yet: {listJoin(notReady)}.</p>
                  {notReadyAnswers.flatMap((a) =>
                    ownCaveats(a.caveats ?? [], shared).map((c) => (
                      <p key={`${answerChannel(a)}-${c}`} data-slot="not-ready-caveat" className="mt-0.5">
                        <span className="text-ink-2">{channelName(answerChannel(a))}:</span> {human(c)}
                      </p>
                    )),
                  )}
                </div>
              )}
              {shared.length > 0 && (
                <ul data-slot="shared-caveats" className="mt-1 flex flex-col gap-0.5 text-[12px] text-ink-3">
                  {shared.map((c) => (
                    <li key={c}>
                      <span className="text-ink-2">Every claim:</span> {human(c)}
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Waiting for you</CardTitle>
              <CardDescription>
                {pending.length ? `${pending.length} proposal${pending.length === 1 ? "" : "s"} from agents` : "No proposals waiting"}
              </CardDescription>
              <CardAction>
                <Button size="sm" variant="quiet" render={<Link href="/approvals" />} nativeButton={false}>
                  Review
                  <HugeiconsIcon icon={ArrowRight01Icon} strokeWidth={2} />
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent className="flex flex-col">
              {pending.length ? (
                pending.slice(0, 4).map((p) => {
                  const impact = p.expected_impact;
                  return (
                    <Link
                      key={p.id}
                      href="/approvals"
                      data-slot="pending-proposal"
                      className="-mx-1.5 flex flex-col gap-0.5 rounded-control px-1.5 py-2 transition-colors duration-150 hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand"
                    >
                      <span className="text-[13px] font-medium text-ink">{proposalTitle(p, currency)}</span>
                      <span className="text-[12px] text-ink-3 tabular-nums">
                        {impact
                          ? `${signedMoney(impact.kpi_delta, currency)} expected (${signedMoney(impact.ci_low, currency)} to ${signedMoney(impact.ci_high, currency)}) · ${Math.round(impact.prob_improvement * 100)}% chance it helps`
                          : `Proposed ${relativeTime(p.created_at)} by ${actorName(p.created_by)}`}
                      </span>
                    </Link>
                  );
                })
              ) : (
                <div className="flex items-center gap-2 py-2 text-[13px] text-ink-3">
                  <HugeiconsIcon icon={CheckmarkBadge01Icon} size={15} strokeWidth={1.8} />
                  You&apos;re all caught up.
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
        <Card>
          <CardHeader>
            <CardTitle>What changed</CardTitle>
            <CardDescription>
              {moves.length
                ? "Return per channel since the previous model, then refreshes and decisions, newest first."
                : "Model refreshes and decisions, newest first."}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3.5">
            {notComparable && (
              <p data-slot="roi-changes-unavailable" className="-mt-1 border-b border-line pb-3 text-[12.5px] text-ink-3">
                Changes in return aren&apos;t shown. {notComparable}
              </p>
            )}
            {moves.length > 0 && (
              <div data-slot="roi-changes" className="-mt-1 flex flex-col border-b border-line pb-2">
                {moves.map((c) => {
                  const flag = readyChange(c);
                  const nowCaveats = ownCaveats(c.after?.caveats ?? [], shared);
                  const thenCaveats = (c.before?.caveats ?? []).filter(
                    (x) => !shared.includes(x) && !(c.after?.caveats ?? []).includes(x),
                  );
                  return (
                    <div
                      key={c.channel}
                      data-slot="roi-change"
                      data-channel={c.channel}
                      className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-4 gap-y-0.5 border-b border-line py-2 text-[13px] last:border-b-0 sm:grid-cols-[minmax(0,9rem)_minmax(0,1fr)_auto]"
                    >
                      <span className="truncate font-medium text-ink">{channelName(c.channel)}</span>
                      <span className="order-3 col-span-2 text-ink-2 tabular-nums sm:order-none sm:col-span-1">
                        {c.before?.estimate != null ? multiple(c.before.estimate) : "Not measured"} →{" "}
                        <span className="font-medium text-ink">
                          {c.after?.estimate != null ? multiple(c.after.estimate) : "Not measured"}
                        </span>
                        <span className="block text-[12px] text-ink-3">
                          {range(c.before)} before, {range(c.after)} now
                        </span>
                        {(c.before?.calibrated_interval || c.after?.calibrated_interval) && (
                          <span data-slot="change-calibrated" className="block text-[12px] text-ink-3">
                            Calibrated {calRange(c.before)} before, {calRange(c.after)} now
                          </span>
                        )}
                        {nowCaveats.map((x) => (
                          <span key={`now-${x}`} data-slot="change-caveat" className="block text-[12px] text-orange">
                            Now: {human(x)}
                          </span>
                        ))}
                        {thenCaveats.map((x) => (
                          <span key={`then-${x}`} data-slot="change-caveat" className="block text-[12px] text-ink-3">
                            Before: {human(x)}
                          </span>
                        ))}
                      </span>
                      <span className="text-[12px] whitespace-nowrap">
                        {flag ? (
                          <Status tone={c.after?.decision_ready ? "green" : "neutral"} className="text-[12px]">
                            {flag}
                          </Status>
                        ) : (
                          <span className="text-ink-3">{c.after?.decision_ready ? "Still decision-ready" : "Still not ready"}</span>
                        )}
                        {c.after?.decision_interval === "calibrated" && (
                          <span data-slot="change-raw-verdict" className="mt-0.5 block text-[11.5px] text-ink-3">
                            {rawVerdict(c.after)}
                          </span>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
            {items.length ? (
              items.map((item, i) => (
                <div key={`${item.ts}-${i}`} data-slot="feed-item" className="flex items-start gap-3 text-[13px]">
                  <Status tone={item.tone} className="mt-[7px] w-auto" aria-hidden />
                  <div className="min-w-0 flex-1">
                    <span className="font-medium text-ink">{item.who}</span> <span className="text-ink-2">{item.what}</span>
                    {item.detail && <p className="mt-0.5 text-[12.5px] text-ink-3">{item.detail}</p>}
                  </div>
                  <span className="shrink-0 text-[12px] text-ink-3">{relativeTime(item.ts)}</span>
                </div>
              ))
            ) : (
              <div className="flex items-center gap-2 text-[13px] text-ink-3">
                <HugeiconsIcon icon={Clock01Icon} size={15} strokeWidth={1.8} />
                Nothing has happened in this workspace yet.
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>
              <Term k="readiness">Readiness</Term>
            </CardTitle>
            <CardDescription>
              {report ? humanizeChannels(report.summary, allChannels) : "Not checked yet: no data is loaded."}
            </CardDescription>
            <CardAction>
              <Button size="sm" variant="quiet" render={<Link href="/channels" />} nativeButton={false}>
                Details
                <HugeiconsIcon icon={ArrowRight01Icon} strokeWidth={2} />
              </Button>
            </CardAction>
          </CardHeader>
          {report && (
            <CardContent className="flex flex-col">
              {[...report.channels]
                .sort((a, b) => ({ red: 0, amber: 1, green: 2 })[a.status] - ({ red: 0, amber: 1, green: 2 })[b.status])
                .map((c) => (
                  <div
                    key={c.channel}
                    className="flex items-center justify-between gap-3 border-b border-line py-2 text-[13px] last:border-b-0"
                  >
                    <span className="truncate text-ink">{channelName(c.channel)}</span>
                    <ReadinessBadge status={c.status} long className="text-[12.5px]" />
                  </div>
                ))}
            </CardContent>
          )}
        </Card>
      </div>
    </div>
  );
}
