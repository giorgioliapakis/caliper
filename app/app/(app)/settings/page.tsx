import type { Metadata } from "next";
import { HugeiconsIcon } from "@hugeicons/react";
import { LockIcon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { SettingsCard, SettingsRow, SettingsSection } from "@/components/blocks/settings-section";
import { ApiProblem, Cmd } from "@/components/caliper/api-states";
import { Status } from "@/components/ui/status";
import { currentSession } from "@/lib/auth";
import { getSettings, WORKSPACE } from "@/lib/caliper";
import { channelName, listJoin } from "@/lib/format";

export const metadata: Metadata = { title: "Settings" };

const ROLE = {
  admin: "Admin: everything, including roles",
  approver: "Approver: approves and rejects proposals",
  analyst: "Analyst: proposes, can't approve",
  viewer: "Viewer: reads only",
} as Record<string, string>;

function Value({ children }: { children: React.ReactNode }) {
  return <span className="text-[13px] font-medium text-ink tabular-nums">{children}</span>;
}

export default async function SettingsPage() {
  const [settings, session] = await Promise.all([getSettings(), currentSession()]);
  if (!settings.ok) return <ApiProblem unreachable={settings.unreachable} errors={settings.errors} path="/settings" />;
  const { workspace, brand, members, caps } = settings.data;
  /* Who is signed in (the layout already sent anyone else to sign-in). */
  const you = session.ok ? session.actor.id : null;
  const yourRole = session.ok ? session.role : undefined;
  const protectedChannels = caps?.protected_channels ?? [];

  return (
    <div className="mx-auto flex w-full max-w-[1000px] flex-col gap-8 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Settings</PageHeaderTitle>
          <PageHeaderDescription>The workspace, who can decide, and the limits every proposal must fit.</PageHeaderDescription>
        </PageHeaderContent>
      </PageHeader>

      <div className="flex flex-col">
        <SettingsSection title="Workspace" description="Where this brand's runs, proposals and decisions live.">
          <SettingsCard>
            <SettingsRow label="Name">
              <Value>{workspace.name}</Value>
            </SettingsRow>
            <SettingsRow label="Workspace id" description="Agents and the CLI pass it as --workspace.">
              <Cmd>{workspace.id}</Cmd>
            </SettingsRow>
            <SettingsRow label="Reporting currency" description="Spend from every platform is converted to it.">
              <Value>{brand.reporting_currency}</Value>
            </SettingsRow>
            <SettingsRow label="Modelling region" description="The geographic unit the model learns from.">
              <Value>{brand.geo_unit.replace(/^\w/, (c) => c.toUpperCase())}</Value>
            </SettingsRow>
          </SettingsCard>
        </SettingsSection>

        <SettingsSection
          title="People"
          description={
            <>
              Roles separate who proposes from who approves.{" "}
              {you
                ? `You're signed in as ${you}, ${yourRole} here, with your personal token.`
                : "The API couldn't say who is signed in."}{" "}
              Add people with <Cmd>caliper workspace grant</Cmd>, then give each their own token with{" "}
              <Cmd>caliper auth token --for user:&lt;email&gt; -w {WORKSPACE}</Cmd>.
            </>
          }
        >
          <SettingsCard>
            {members.length ? (
              members.map((m) => (
                <SettingsRow key={m.email} label={m.email} description={ROLE[m.role] ?? m.role}>
                  <Status variant="chip" tone={m.email === you ? "brand" : "neutral"}>
                    {m.email === you ? "You" : m.role.replace(/^\w/, (c) => c.toUpperCase())}
                  </Status>
                </SettingsRow>
              ))
            ) : (
              <SettingsRow label="No one yet" description="Grant someone the approver role so proposals can be decided." />
            )}
          </SettingsCard>
        </SettingsSection>

        <SettingsSection
          title="Safety caps"
          description="Hard limits on what any proposal may do, checked against recorded budgets when it's created, approved and applied. Agents can't change them, and neither can this page."
          aside={
            <span className="inline-flex items-center gap-1.5 text-[12px] text-ink-3">
              <HugeiconsIcon icon={LockIcon} size={13} strokeWidth={1.8} />
              Read-only. Only a workspace admin can change them.
            </span>
          }
        >
          {caps ? (
            <SettingsCard data-slot="caps">
              <SettingsRow
                label="Budget change per channel"
                description="The most one channel's daily budget can move from the day before."
              >
                <Value>{caps.max_daily_change_pct_per_channel}% a day</Value>
              </SettingsRow>
              <SettingsRow
                label="Total budget moved"
                description="Across every channel and every planned change, against budgets a week earlier."
              >
                <Value>{caps.max_weekly_change_pct_total}% a week</Value>
              </SettingsRow>
              <SettingsRow label="Revenue at risk in a test" description="The most a geo holdout may put at risk while it runs.">
                <Value>{caps.max_holdout_revenue_pct}% of revenue</Value>
              </SettingsRow>
              <SettingsRow label="Protected channels" description="Their budgets never change, and they're never held out.">
                <Value>{protectedChannels.length ? listJoin(protectedChannels.map(channelName)) : "None"}</Value>
              </SettingsRow>
              <SettingsRow
                label="Auto-approval"
                description={`Approves a budget change inside the caps only when Caliper's own analysis gives at least a ${Math.round((caps.auto_approve_min_probability ?? 0.9) * 100)}% chance of improvement and no downside.`}
              >
                <Status variant="chip" tone={caps.auto_approve ? "orange" : "neutral"}>
                  {caps.auto_approve ? "On" : "Off"}
                </Status>
              </SettingsRow>
            </SettingsCard>
          ) : (
            <SettingsCard data-slot="caps">
              <SettingsRow
                label="No safety policy"
                description="Every proposal and approval is blocked until an admin sets one."
              >
                <Status variant="chip" tone="red">
                  Writes blocked
                </Status>
              </SettingsRow>
            </SettingsCard>
          )}
          <p className="text-[12px] leading-relaxed text-ink-3">
            An admin changes them with <Cmd>caliper workspace caps --set caps.json</Cmd>. Every change is in the audit
            log with its reason.
          </p>
        </SettingsSection>
      </div>
    </div>
  );
}
