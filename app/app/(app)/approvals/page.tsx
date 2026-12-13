import type { Metadata } from "next";
import { CheckmarkBadge01Icon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { DecidedRow, ProposalCard } from "@/components/caliper/proposal-card";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { effectiveStatus, getProposals, getRun, getSettings } from "@/lib/caliper";
import type { DesignRisk } from "@/lib/proposals";

export const metadata: Metadata = { title: "Approvals" };

export default async function ApprovalsPage() {
  const [proposals, settings] = await Promise.all([getProposals(), getSettings()]);
  if (!proposals.ok) return <ApiProblem unreachable={proposals.unreachable} errors={proposals.errors} path="/approvals" />;

  const caps = settings.ok ? settings.data.caps : null;
  const currency = settings.ok ? settings.data.brand.reporting_currency : "USD";
  const timeZone = settings.ok ? settings.data.brand.reporting_timezone : "UTC";
  const withStatus = proposals.data.map((p) => ({ p, status: effectiveStatus(p) }));
  const pending = withStatus.filter((x) => x.status === "pending").map((x) => x.p);
  const decided = withStatus.filter((x) => x.status !== "pending");
  /* A geo test's revenue at risk lives in its design run, where the caps read it too. */
  const risks = new Map<string, DesignRisk>(
    await Promise.all(
      pending.map(async (p): Promise<[string, DesignRisk]> => {
        if (p.payload.type !== "launch_test") return [p.id, null];
        const run = await getRun(p.payload.design_run_id);
        const out = run.ok ? run.data.outputs.find((o) => o.metric === "revenue_at_risk_pct") : undefined;
        return [p.id, out ? { estimate: out.estimate, ci_low: out.ci_low, ci_high: out.ci_high } : null];
      }),
    ),
  );

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Approvals</PageHeaderTitle>
          <PageHeaderDescription>
            Agents propose; you decide. Each proposal shows why it was made, what it&apos;s expected to do with its
            range, and how it sits against your caps. Nothing changes until it&apos;s approved and applied.
          </PageHeaderDescription>
        </PageHeaderContent>
      </PageHeader>

      <section aria-labelledby="pending-heading" className="flex flex-col gap-3">
        <h2 id="pending-heading" className="text-[14px] font-medium text-ink">
          Waiting for you <span className="text-ink-3 tabular-nums">{pending.length}</span>
        </h2>
        {pending.length ? (
          pending.map((p) => (
            <ProposalCard key={p.id} proposal={p} caps={caps} currency={currency} risk={risks.get(p.id) ?? null} />
          ))
        ) : (
          <NoData icon={CheckmarkBadge01Icon} title="Nothing is waiting for you">
            Agents put budget changes and tests here when the model finds something worth doing. An agent can propose
            one with the MCP <Cmd>propose</Cmd> tool or <Cmd>caliper proposals create</Cmd>.
          </NoData>
        )}
      </section>

      <Card>
        <CardHeader>
          <CardTitle>Decided</CardTitle>
          <CardDescription>Every decision and its note is in the audit log.</CardDescription>
        </CardHeader>
        <CardContent>
          {decided.length ? (
            <ul className="-mt-1 flex flex-col">
              {decided.map(({ p, status }) => (
                <DecidedRow key={p.id} proposal={p} status={status} currency={currency} timeZone={timeZone} />
              ))}
            </ul>
          ) : (
            <p className="text-[12.5px] text-ink-3">No decisions yet.</p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
