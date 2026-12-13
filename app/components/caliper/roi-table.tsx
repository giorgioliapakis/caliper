import * as React from "react";

import { IntervalAxis, IntervalBar } from "@/components/measure/interval-bar";
import { type IntervalDomain, tickDigits } from "@/components/measure/interval-scale";
import { ReadinessBadge } from "@/components/measure/readiness-badge";
import { Term } from "@/components/measure/term";
import { Status } from "@/components/ui/status";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { levelLabel, ownCaveats, rawVerdict, type ChannelBlock, type ChannelRow } from "@/lib/channels";
import { channelName, humanizeChannels, listJoin, multiple } from "@/lib/format";
import { cn } from "@/lib/utils";

/* Return on ad spend per channel: one row per channel on a shared axis.
 * Channels the data can't separate sit together in an inset panel labelled
 * "Measured together". Mobile stacks each row: name and flag, the numbers,
 * then the bar across the full width. Every caveat is shown: the ones all
 * answers share once under the table, the rest on their row. */

const COLS = "md:grid-cols-[minmax(0,10rem)_6.5rem_minmax(0,1fr)_8rem_7.5rem]";
const ROI_FORMAT = { style: "multiple" } as const;

export function RoiTable({
  blocks,
  domain,
  ticks,
  allChannels,
  shared = [],
  compact = false,
}: {
  blocks: ChannelBlock[];
  domain: IntervalDomain;
  ticks: number[];
  allChannels: string[];
  /** caveats every answer carries, shown once under the table */
  shared?: string[];
  /** hide the trust-grade column and readiness (Overview) */
  compact?: boolean;
}) {
  const calibrated = blocks.some((b) =>
    (b.kind === "single" ? [b.row] : b.rows).some((r) => r.answer?.calibrated_interval),
  );
  return (
    <div data-slot="roi-table" className="flex flex-col">
      <div
        className={cn(
          "hidden items-end gap-x-4 border-b border-line pb-2 text-[12px] text-ink-3 md:grid",
          COLS,
          compact && "md:grid-cols-[minmax(0,10rem)_6.5rem_minmax(0,1fr)_8rem]",
        )}
      >
        <span>Channel</span>
        <span>
          <Term k="roi">Return</Term>
        </span>
        <IntervalAxis domain={domain} ticks={ticks} format={{ style: "multiple", digits: tickDigits(ticks) }} />
        <span>
          <Term k="decisionReady">Decision-ready</Term>
        </span>
        {!compact && (
          <span>
            <Term k="trustGrade">Trust grade</Term>
          </span>
        )}
      </div>
      {blocks.map((block) =>
        block.kind === "single" ? (
          <RoiRow
            key={block.row.channel}
            row={block.row}
            domain={domain}
            ticks={ticks}
            allChannels={allChannels}
            shared={shared}
            compact={compact}
          />
        ) : (
          <div
            key={block.group.channels.join("+")}
            data-slot="roi-group"
            className="-mx-2.5 my-1.5 rounded-control bg-inset px-2.5 pt-2 pb-0.5 shadow-hairline first:mt-2"
          >
            <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-[12px]">
              <span className="font-medium text-ink">
                <Term k="measuredTogether">Measured together</Term>
              </span>
              <span className="text-ink-3">
                {block.group.joint_answerable
                  ? `The data can't split credit between ${listJoin(block.group.channels.map(channelName))}; read their returns as one.`
                  : `The data can't separate ${listJoin(block.group.channels.map(channelName))}, even combined.`}
              </span>
            </div>
            {block.rows.map((row) => (
              <RoiRow
                key={row.channel}
                row={row}
                domain={domain}
                ticks={ticks}
                allChannels={allChannels}
                shared={shared}
                compact={compact}
                inGroup
              />
            ))}
          </div>
        ),
      )}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-3 text-[12px] text-ink-3">
        <span className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full bg-ink" aria-hidden />
          Best estimate
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-1.5 w-5 rounded-full bg-hover-2 shadow-[inset_0_0_0_1px_var(--line-strong)]" aria-hidden />
          <Term k="interval">Model&apos;s own interval</Term>
        </span>
        {calibrated && (
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-5 rounded-full shadow-[inset_0_0_0_1px_var(--line-strong)]" aria-hidden />
            <Term k="calibrated">Calibrated interval</Term>
          </span>
        )}
        <span className="inline-flex items-center gap-1.5">
          <span
            className="h-1.5 w-5 rounded-full bg-green-tint shadow-[inset_0_0_0_1px_color-mix(in_oklch,var(--green)_45%,transparent)]"
            aria-hidden
          />
          Decision-ready
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-0 border-l border-dashed border-ink-3/60" aria-hidden />
          <Term k="breakEven">Break-even (1.0×)</Term>
        </span>
      </div>
      {shared.length > 0 && (
        <ul data-slot="shared-caveats" className="mt-2.5 flex flex-col gap-1 border-t border-line pt-2.5 text-[12px] text-ink-3">
          {shared.map((c) => (
            <li key={c}>
              <span className="text-ink-2">Every measured channel:</span> {humanizeChannels(c, allChannels)}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function RoiRow({
  row,
  domain,
  ticks,
  allChannels,
  shared,
  compact,
  inGroup = false,
}: {
  row: ChannelRow;
  domain: IntervalDomain;
  ticks: number[];
  allChannels: string[];
  shared: string[];
  compact: boolean;
  inGroup?: boolean;
}) {
  const a = row.answer;
  const name = channelName(row.channel);
  const ready = !!a?.decision_ready;
  const hasInterval = a && a.estimate !== null && a.ci_low !== null && a.ci_high !== null;
  const cal = a?.calibrated_interval ?? null;
  const rawLabel = levelLabel(a?.ci_level, "raw");
  const calLabel = levelLabel(cal?.ci_level, "calibrated");
  const caveats = ownCaveats(row.caveats, shared).map((c) => humanizeChannels(c, allChannels));

  return (
    <div
      data-slot="roi-row"
      data-channel={row.channel}
      className={cn(
        "grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1.5 py-2.5",
        COLS,
        compact && "md:grid-cols-[minmax(0,10rem)_6.5rem_minmax(0,1fr)_8rem]",
        !inGroup && "border-b border-line last:border-b-0",
        inGroup && "border-t border-line first-of-type:border-t-0",
      )}
    >
      <div className="order-1 flex min-w-0 items-center gap-2 md:order-none">
        <span className="truncate text-[13px] font-medium text-ink">{name}</span>
        {!compact && row.readiness && (
          <ReadinessBadge status={row.readiness.status} className="text-[12px] md:hidden" />
        )}
      </div>
      <div className="order-3 flex items-baseline gap-2 tabular-nums md:order-none md:flex-col md:items-start md:gap-0">
        {hasInterval ? (
          <>
            <span className="text-[14px] font-semibold tracking-[-0.01em] text-ink">{multiple(a.estimate!)}</span>
            <span data-slot="raw-interval" title={a.interval_label ?? undefined} className="text-[12px] text-ink-3">
              {cal && "Model "}
              {multiple(a.ci_low!)} to {multiple(a.ci_high!)}
            </span>
            {cal && (
              <span data-slot="calibrated-interval" className="text-[12px] text-ink-3">
                Calibrated {multiple(cal.ci_low)} to {multiple(cal.ci_high)}
              </span>
            )}
          </>
        ) : (
          <span className="text-[12px] text-ink-3">Not measured</span>
        )}
      </div>
      <div className="order-5 col-span-2 md:order-none md:col-span-1">
        {hasInterval ? (
          <IntervalBar
            estimate={a.estimate!}
            low={a.ci_low!}
            high={a.ci_high!}
            domain={domain}
            ticks={ticks}
            reference={1}
            highlight={ready}
            animate
            format={ROI_FORMAT}
            label={name}
            levelLabel={rawLabel}
            outer={cal ? { low: cal.ci_low, high: cal.ci_high, label: calLabel } : undefined}
          />
        ) : (
          <div className="h-6 rounded-[4px] bg-[repeating-linear-gradient(135deg,var(--line)_0_1px,transparent_1px_6px)]" />
        )}
      </div>
      <div className="order-2 justify-self-end md:order-none md:justify-self-start">
        {a ? (
          <Tooltip>
            <TooltipTrigger
              render={<span tabIndex={0} className="cursor-default rounded-chip outline-none focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]" />}
            >
              <Status tone={ready ? "green" : "neutral"} className="text-[12.5px]">
                {ready ? "Decision-ready" : "Not yet"}
              </Status>
            </TooltipTrigger>
            <TooltipContent className="flex-col items-start font-normal">
              <span>
                {inGroup && !ready
                  ? "Its split with the channels it moves with isn't measurable yet."
                  : (a.decision_ready_reason ??
                    (ready ? "Solid enough to act on." : "The range is too wide to act on yet."))}
              </span>
              {a.decision_interval === "calibrated" && <span>Read from the {calLabel}.</span>}
              {caveats.map((c) => (
                <span key={c}>{c}</span>
              ))}
            </TooltipContent>
          </Tooltip>
        ) : (
          <span className="text-[12.5px] text-ink-3">No estimate</span>
        )}
        {a?.decision_interval === "calibrated" && (
          <span data-slot="raw-verdict" className="mt-0.5 block text-[11.5px] text-ink-3">
            {rawVerdict(a)}
          </span>
        )}
      </div>
      {!compact && (
        <div className="order-4 text-[12.5px] text-ink-3 md:order-none">
          {a?.trust_grade ? (
            <span className="font-medium text-ink tabular-nums">{a.trust_grade}</span>
          ) : (
            <span className="max-md:hidden">Not graded yet</span>
          )}
        </div>
      )}
      {caveats.length > 0 && (
        <ul data-slot="row-caveats" className="order-6 col-span-full flex flex-col gap-0.5 text-[12px] text-orange">
          {caveats.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
