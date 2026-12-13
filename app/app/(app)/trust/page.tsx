import type { Metadata } from "next";
import Link from "next/link";
import { SecurityCheckIcon } from "@hugeicons/core-free-icons";

import {
  PageHeader,
  PageHeaderContent,
  PageHeaderDescription,
  PageHeaderTitle,
} from "@/components/blocks/page-header";
import { ApiProblem, Cmd, NoData } from "@/components/caliper/api-states";
import { Term } from "@/components/measure/term";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Status, type StatusTone } from "@/components/ui/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { getTrustReport, type TrustCheck, type TrustClaim, type TrustReport } from "@/lib/caliper";
import { channelName } from "@/lib/format";
import { cn } from "@/lib/utils";

export const metadata: Metadata = { title: "Trust" };

/* Grades are ink; only the two that need attention get a coloured dot. */
const GRADE_TONE: Record<string, StatusTone> = { A: "neutral", B: "neutral", C: "orange", D: "red" };
const CHECK_TONE: Record<string, StatusTone> = {
  pass: "neutral",
  caution: "orange",
  fail: "red",
  unavailable: "neutral",
};
const COMPONENT: Record<string, string> = {
  robustness: "Other reasonable models",
  recoverability: "Simulated brands like this one",
  backtest: "Forecasting held-out weeks",
  influence: "Single weeks, regions and channels",
  agreement: "Geo tests",
};
const ORDER = ["robustness", "recoverability", "backtest", "influence", "agreement"];

const x = (v: number) => `${v.toFixed(1)}×`;

export default async function TrustPage({ searchParams }: PageProps<"/trust">) {
  const params = await searchParams;
  const res = await getTrustReport();
  if (!res.ok) return <ApiProblem unreachable={res.unreachable} errors={res.errors} path="/trust" />;
  const report = res.data;

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-6 px-4 py-6 sm:px-8 sm:py-8">
      <PageHeader>
        <PageHeaderContent>
          <PageHeaderTitle>Trust</PageHeaderTitle>
          <PageHeaderDescription>
            How well each channel&apos;s return held up when Caliper tried to break it. A grade is separate from{" "}
            <Term k="decisionReady">decision-ready</Term>: it says how much to lean on the number, not which side of
            break-even it sits.
          </PageHeaderDescription>
        </PageHeaderContent>
      </PageHeader>

      {!report ? (
        <NoData icon={SecurityCheckIcon} title="No trust report yet">
          {res.warnings[0]?.code === "W_NO_FIT" ? (
            "Fit a model first; the trust report grades its claims."
          ) : (
            <>
              Your agent runs one on the latest fit with <Cmd>{res.nextSteps[0] ?? "caliper trust run <fit run id>"}</Cmd>.
              It takes minutes: it refits the model several ways.
            </>
          )}
        </NoData>
      ) : report.status === "refused" ? (
        <Card data-slot="trust-refused">
          <CardHeader>
            <CardTitle>Not graded</CardTitle>
            <CardDescription>{report.refusal}</CardDescription>
          </CardHeader>
        </Card>
      ) : (
        <Report report={report} selected={typeof params.channel === "string" ? params.channel : undefined} />
      )}
    </div>
  );
}

function Report({ report, selected }: { report: TrustReport; selected?: string }) {
  const claims = report.claims ?? [];
  const pick = claims.find((c) => c.channel === selected) ?? claims[0];
  return (
    <>
      <p className="max-w-[72ch] text-[13px] text-ink-2" data-slot="trust-summary">
        {report.summary}
      </p>
      <Card className="gap-0 pb-0" data-slot="trust-claims">
        <CardHeader className="pb-3">
          <CardTitle>
            <Term k="roi">Return</Term> by channel
          </CardTitle>
          <CardDescription>A held up best, D least. Pick a channel to see every check.</CardDescription>
        </CardHeader>
        <Table className="[&_td]:px-3 [&_th]:px-3">
          <TableHeader>
            <TableRow>
              <TableHead>Channel</TableHead>
              <TableHead>
                <Term k="trustGrade">Grade</Term>
              </TableHead>
              <TableHead>Why</TableHead>
              <TableHead className="text-right">Return</TableHead>
              <TableHead className="text-right">Decision-ready</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {claims.map((c) => (
              <TableRow
                key={c.channel}
                data-slot="trust-claim"
                data-channel={c.channel}
                className={cn(c.channel === pick?.channel && "bg-inset")}
              >
                <TableCell className="font-medium whitespace-nowrap">
                  <Link href={`/trust?channel=${encodeURIComponent(c.channel)}`} className="hover:underline">
                    {channelName(c.channel)}
                  </Link>
                </TableCell>
                <TableCell>
                  {c.grade ? (
                    <Status tone={GRADE_TONE[c.grade] ?? "neutral"} className="font-medium text-ink">
                      {c.grade}
                    </Status>
                  ) : (
                    <span className="text-ink-3">None</span>
                  )}
                </TableCell>
                <TableCell className="max-w-[48ch] text-[12.5px] text-ink-2">{reason(c)}</TableCell>
                <TableCell className="text-right whitespace-nowrap tabular-nums">
                  {x(c.median)}
                  <span className="text-ink-3">
                    {" "}
                    ({x(c.ci_low)} to {x(c.ci_high)})
                  </span>
                </TableCell>
                <TableCell className="text-right text-ink-2">{c.decision_ready ? "Yes" : "No"}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Card>
      {pick && <Checks claim={pick} />}
      <Evidence report={report} />
    </>
  );
}

/* The grade's reason without its "Graded X: " lead, which the grade column already says. */
function reason(c: TrustClaim) {
  return c.grade_reason.replace(/^Graded [A-D]: /, "").replace(/^./, (s) => s.toUpperCase());
}

function Checks({ claim }: { claim: TrustClaim }) {
  const checks = claim.checks ?? [];
  return (
    <Card data-slot="trust-checks" data-channel={claim.channel}>
      <CardHeader>
        <CardTitle>{channelName(claim.channel)}: every check</CardTitle>
        <CardDescription>{claim.decision_ready_reason}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {ORDER.map((k) => {
          const group = checks.filter((c) => c.component === k);
          if (!group.length) return null;
          return (
            <div key={k} className="flex flex-col gap-1.5">
              <p className="text-[12px] text-ink-3">{COMPONENT[k]}</p>
              {group.map((c: TrustCheck) => (
                <div key={c.name} className="flex flex-wrap items-baseline gap-x-2" data-check={c.name}>
                  <Status tone={c.graded ? (CHECK_TONE[c.status] ?? "neutral") : "neutral"} className="text-[12.5px]">
                    {c.text.replace(/^./, (s) => s.toUpperCase())}
                  </Status>
                  {!c.graded && <span className="text-[11.5px] text-ink-3">for information</span>}
                </div>
              ))}
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}

function Evidence({ report }: { report: TrustReport }) {
  const members = (report.ensemble?.members ?? []) as { name: string; change: string; status: string }[];
  const cell = (report.recoverability?.cell ?? null) as
    | { cell: string; n_worlds: number; median_abs_log_error: number }
    | null;
  const bt = report.backtest as { origins?: unknown[]; note?: string; forecast_ratio?: number | null };
  return (
    <Card data-slot="trust-evidence">
      <CardHeader>
        <CardTitle>What was tried</CardTitle>
        <CardDescription>The same for every channel of this fit.</CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="flex flex-col gap-1.5 text-[12.5px] text-ink-2">
          {members.map((m) => (
            <li key={m.name}>
              Refitted with {m.change}
              {m.status === "ok" ? "." : `: the engine refused it.`}
            </li>
          ))}
          <li>
            {bt.origins?.length
              ? `Refitted ${bt.origins.length === 1 ? "once" : `${bt.origins.length} times`} without the latest weeks, then forecast them${
                  bt.forecast_ratio ? ` (${bt.forecast_ratio.toFixed(1)} times the error of last year's pattern)` : ""
                }.`
              : (bt.note ?? "No backtest.")}
          </li>
          <li>
            {cell
              ? `On ${cell.n_worlds} simulated brands like this one (${cell.cell.replace("/", ", ")}), return was off by ${x(
                  Math.exp(cell.median_abs_log_error),
                )} at the median.`
              : "No simulated evidence for brands like this one."}
          </li>
          {(report.warnings ?? []).map((w) => (
            <li key={w} className="text-ink-3">
              {w}
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}
