import * as React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";

import { DecisionPanel } from "@/components/caliper/decision-panel";
import { ImpactSummary } from "@/components/measure/impact-summary";
import { Term } from "@/components/measure/term";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Status, type StatusTone } from "@/components/ui/status";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { Proposal, SafetyCaps } from "@/lib/caliper";
import { actorKind, actorName, channelName, money, monthDay, relativeTime, shortDate, signedPercent } from "@/lib/format";
import { capChecks, proposalTitle, TYPE_LABEL, type DesignRisk } from "@/lib/proposals";
import { cn } from "@/lib/utils";

function Label({ children }: { children: React.ReactNode }) {
  return <h3 className="text-[11.5px] font-medium text-ink-3">{children}</h3>;
}

function Who({ actor }: { actor: string }) {
  const kind = actorKind(actor);
  return (
    <span>
      <span className="text-ink-2">{actorName(actor)}</span>
      {kind === "agent" && <span className="text-ink-3"> (agent)</span>}
    </span>
  );
}

function Changes({ proposal, currency, risk }: { proposal: Proposal; currency: string; risk: DesignRisk }) {
  const pl = proposal.payload;
  if (pl.type === "budget_change") {
    return (
      <div className="flex flex-col gap-1.5">
        <Label>Daily budget, from {shortDate(pl.effective_from)}</Label>
        <table className="w-full text-[13px] tabular-nums">
          <thead>
            <tr className="text-left text-[12px] text-ink-3">
              <th className="py-1 pr-3 font-normal">Channel</th>
              <th className="py-1 pr-3 text-right font-normal">Now</th>
              <th className="py-1 pr-3 text-right font-normal">Proposed</th>
              <th className="py-1 text-right font-normal">Change</th>
            </tr>
          </thead>
          <tbody>
            {pl.changes.map((c) => {
              const pct = c.current_daily ? (100 * (c.proposed_daily - c.current_daily)) / c.current_daily : 0;
              return (
                <tr key={c.channel} className="border-t border-line">
                  <td className="py-1.5 pr-3 text-ink">{channelName(c.channel)}</td>
                  <td className="py-1.5 pr-3 text-right text-ink-2">{money(c.current_daily, currency)}</td>
                  <td className="py-1.5 pr-3 text-right text-ink">{money(c.proposed_daily, currency)}</td>
                  <td className="py-1.5 text-right text-ink-2">{signedPercent(pct)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  }
  if (pl.type === "launch_test") {
    const rows: [React.ReactNode, React.ReactNode][] = [
      ["Test", <Term key="t" k="holdout">Geo holdout on {channelName(pl.channel)}</Term>],
      ["Paused in", pl.treatment_geos.join(", ")],
      ["Runs", `${shortDate(pl.start_date)} to ${shortDate(pl.end_date)}`],
      [
        "Revenue at risk",
        risk ? (
          <span key="r">
            {risk.estimate.toFixed(1)}% over the test{" "}
            <span className="text-ink-3">
              ({risk.ci_low.toFixed(1)}% to {risk.ci_high.toFixed(1)}%, from the design run)
            </span>
          </span>
        ) : (
          <span key="r" className="text-ink-3">Not in the design run</span>
        ),
      ],
    ];
    return (
      <div className="flex flex-col gap-1.5">
        <Label>The test</Label>
        <dl className="flex flex-col text-[13px]">
          {rows.map(([k, v], i) => (
            <div key={i} className={cn("grid grid-cols-[8rem_minmax(0,1fr)] gap-x-3 py-1.5", i > 0 && "border-t border-line")}>
              <dt className="text-ink-3">{k}</dt>
              <dd className="text-ink tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
      </div>
    );
  }
  return null;
}

function CapList({ proposal, caps, risk }: { proposal: Proposal; caps: SafetyCaps | null; risk: DesignRisk }) {
  const checks = capChecks(proposal, caps, risk);
  if (!checks.length) return null;
  const allOk = checks.every((c) => c.ok);
  return (
    <div className="flex flex-col gap-1.5" data-slot="cap-check">
      <Label>
        <Term k="caps">Cap check</Term> · {allOk ? "within every cap" : "breaks a cap"}
      </Label>
      <ul className="flex flex-col gap-1">
        {checks.map((c) => (
          <li key={c.label} className="flex items-start gap-2 text-[12.5px]">
            <span
              className={cn(
                "mt-0.5 flex size-4 shrink-0 items-center justify-center rounded-full",
                c.ok ? "bg-inset text-ink-2 shadow-hairline" : "bg-red-tint text-red",
              )}
              aria-label={c.ok ? "Within cap" : "Over cap"}
            >
              <HugeiconsIcon icon={c.ok ? Tick02Icon : Cancel01Icon} size={11} strokeWidth={2.4} />
            </span>
            <span className="min-w-0">
              <span className="text-ink tabular-nums">{c.label}</span>
              <span className="text-ink-3"> · {c.detail}</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

type EvidenceRun = NonNullable<Proposal["evidence"]>[number];

/** One cited run and, for a fit, whether it converged (D190): a budget change can only
 * cite converged fits of the current model, so the approver sees what it rests on. */
function evidenceStatus(e: EvidenceRun | undefined): { label: string; tone: StatusTone } | null {
  if (!e) return null;
  if (!e.found) return { label: "Not found", tone: "orange" };
  if (e.kind !== "fit") return { label: e.kind ? e.kind.replace(/_/g, " ") : "run", tone: "neutral" };
  if (e.converged === false) return { label: "Not converged", tone: "orange" };
  if (e.current_model === false) return { label: "Converged, superseded", tone: "orange" };
  return { label: "Converged", tone: "green" };
}

function Evidence({ runIds, evidence }: { runIds: string[]; evidence: EvidenceRun[] }) {
  const byId = new Map(evidence.map((e) => [e.run_id, e]));
  return (
    <div className="flex flex-col gap-1.5" data-slot="evidence">
      <Label>
        <Term k="evidence">Evidence</Term>
      </Label>
      {runIds.length ? (
        <ul className="flex flex-col gap-1.5">
          {runIds.map((id) => {
            const e = byId.get(id);
            const st = evidenceStatus(e);
            return (
              <li key={id} data-run={id} data-converged={e?.converged ?? undefined} className="flex min-w-0 flex-wrap items-center gap-1.5">
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <code
                        tabIndex={0}
                        className="max-w-full truncate rounded-chip bg-inset px-1.5 py-0.5 font-mono text-[11.5px] text-ink-2 shadow-hairline outline-none focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]"
                      />
                    }
                  >
                    {id}
                  </TooltipTrigger>
                  <TooltipContent className="flex-col items-start font-normal">
                    {e?.engine ? <span>{e.engine} fit</span> : null}
                    {e?.problems?.length ? <span>Failing: {e.problems.slice(0, 3).join("; ")}</span> : null}
                    <span>
                      Replay it with <span className="font-mono">caliper replay {id}</span>
                    </span>
                  </TooltipContent>
                </Tooltip>
                {st ? (
                  <Status tone={st.tone} className="text-[12px]">
                    {st.label}
                  </Status>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="text-[12.5px] text-ink-3">No model run cited.</p>
      )}
    </div>
  );
}

export function ProposalCard({
  proposal,
  caps,
  currency,
  risk = null,
  kpi = "revenue",
}: {
  proposal: Proposal;
  caps: SafetyCaps | null;
  currency: string;
  /** a geo test's revenue at risk, from its design run */
  risk?: DesignRisk;
  kpi?: string;
}) {
  const title = proposalTitle(proposal, currency);
  const impact = proposal.expected_impact;
  return (
    <Card data-slot="proposal-card" data-proposal={proposal.id} className="gap-4">
      <CardHeader className="gap-y-1">
        <div className="flex flex-wrap items-center gap-x-1.5 text-[12px] text-ink-3">
          <span className="font-medium text-ink-2">{TYPE_LABEL[proposal.type] ?? proposal.type}</span>
          <span aria-hidden>·</span>
          <span>
            Proposed by <Who actor={proposal.created_by} /> {relativeTime(proposal.created_at)}
          </span>
          {proposal.expires_at && (
            <>
              <span aria-hidden>·</span>
              <span>expires {relativeTime(proposal.expires_at)}</span>
            </>
          )}
        </div>
        <CardTitle className="text-[15px] font-semibold tracking-[-0.01em]">{title}</CardTitle>
      </CardHeader>
      <CardContent className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <div className="flex min-w-0 flex-col gap-5">
          <p className="max-w-[68ch] text-[13px] leading-relaxed text-pretty text-ink-2">{proposal.reason}</p>
          <Changes proposal={proposal} currency={currency} risk={risk} />
          <div className="flex flex-col gap-1.5">
            <Label>Expected impact</Label>
            {impact ? (
              <ImpactSummary impact={impact} kpi={kpi} format={{ style: "currency", currency, signed: true }} />
            ) : (
              <p className="text-[12.5px] text-ink-3">
                No direct change in {kpi} is claimed. A test&apos;s cost is the revenue at risk while it runs.
              </p>
            )}
          </div>
          <div className="grid gap-5 sm:grid-cols-2">
            <CapList proposal={proposal} caps={caps} risk={risk} />
            <Evidence runIds={proposal.evidence_run_ids} evidence={proposal.evidence ?? []} />
          </div>
        </div>
        <div className="flex flex-col items-stretch gap-2 lg:items-end">
          <DecisionPanel id={proposal.id} title={title} />
          <p className="max-w-80 text-[11.5px] leading-normal text-ink-3 lg:text-right">
            Approving doesn&apos;t change anything yet. Applying is a separate, logged step, and caps are checked again.
          </p>
        </div>
      </CardContent>
    </Card>
  );
}

const DECIDED: Record<string, { label: string; tone: StatusTone }> = {
  approved: { label: "Approved", tone: "green" },
  applied: { label: "Applied", tone: "brand" },
  rejected: { label: "Rejected", tone: "neutral" },
  expired: { label: "Expired", tone: "neutral" },
  pending: { label: "Pending", tone: "orange" },
};

export function DecidedRow({
  proposal,
  status,
  currency,
  timeZone = "UTC",
}: {
  proposal: Proposal;
  status: string;
  currency: string;
  /** the brand's reporting timezone: a decision at 11pm in New York is that day, not the next UTC day */
  timeZone?: string;
}) {
  const note = proposal.decision_note;
  const s = DECIDED[status] ?? { label: status, tone: "neutral" as StatusTone };
  const when = proposal.decided_at ?? proposal.expires_at ?? proposal.created_at;
  return (
    <li
      data-slot="decided-row"
      data-proposal={proposal.id}
      data-status={status}
      className="grid grid-cols-[6.5rem_minmax(0,1fr)_auto] items-start gap-x-3 gap-y-0.5 border-b border-line py-2.5 last:border-b-0"
    >
      <Status tone={s.tone} className="mt-px text-[12.5px]">
        {s.label}
      </Status>
      <div className="min-w-0">
        <div className="truncate text-[13px] text-ink">{proposalTitle(proposal, currency)}</div>
        <div className="text-[12px] text-ink-3">
          {proposal.decided_by ? (
            <>
              {actorName(proposal.decided_by)}
              {note ? <span className="whitespace-pre-line text-ink-2">: “{note}”</span> : null}
            </>
          ) : status === "expired" ? (
            "A newer model run replaced the evidence, or nobody decided in time."
          ) : null}
        </div>
      </div>
      <span className="text-[12px] whitespace-nowrap text-ink-3 tabular-nums">{when ? monthDay(when, timeZone) : ""}</span>
    </li>
  );
}
