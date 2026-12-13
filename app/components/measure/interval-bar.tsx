"use client";

import * as React from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { intervalTicks, type IntervalDomain as Domain } from "@/components/measure/interval-scale";
import { formatValue, type ValueFormatter } from "@/components/measure/value-format";
import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * INTERVAL BAR — a point estimate inside its interval, on an axis
 * shared by every row, so ranges compare at a glance.
 *
 *   <IntervalAxis domain={[0, 4]} ticks={[0, 1, 2, 3, 4]} format={{ style: "multiple" }} />
 *   <IntervalBar
 *     estimate={3.1} low={2.4} high={3.9}
 *     domain={[0, 4]} ticks={[0, 1, 2, 3, 4]}
 *     reference={1}                 dashed line, e.g. break-even
 *     highlight                     the decision-ready signal (green); else ink
 *     format={{ style: "multiple" }} label="Google Search"
 *   />
 *
 * Uncertainty is never dropped: there is no way to draw the point without
 * its range. Colour carries one meaning (decision-ready); everything else is
 * ink. The one beat: on first paint the band opens out from the estimate.
 * ───────────────────────────────────────────────────────── */


const pos = (value: number, [min, max]: Domain) =>
  `${(Math.min(Math.max((value - min) / (max - min || 1), 0), 1) * 100).toFixed(3)}%`;

function IntervalAxis({
  domain,
  ticks = intervalTicks(domain),
  format = { style: "number", digits: 0 },
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "children"> & {
  domain: Domain;
  ticks?: number[];
  format?: ValueFormatter;
}) {
  return (
    <div
      data-slot="interval-axis"
      aria-hidden
      className={cn("relative h-4 text-[11px] text-ink-3 tabular-nums", className)}
      {...props}
    >
      {ticks.map((t, i) => (
        <span
          key={t}
          className={cn(
            "absolute top-0 whitespace-nowrap",
            i === 0 ? "translate-x-0" : i === ticks.length - 1 ? "-translate-x-full" : "-translate-x-1/2",
          )}
          style={{ left: pos(t, domain) }}
        >
          {formatValue(t, format)}
        </span>
      ))}
    </div>
  );
}

function IntervalBar({
  estimate,
  low,
  high,
  domain,
  ticks,
  reference,
  highlight = false,
  animate = false,
  format: formatSpec,
  label,
  levelLabel = "90% interval",
  size = "md",
  outer,
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "children"> & {
  estimate: number;
  low: number;
  high: number;
  domain: Domain;
  /** faint gridlines at these values */
  ticks?: number[];
  /** a dashed reference line (break-even, zero) */
  reference?: number;
  /** the decision-ready signal: the only thing that gets colour */
  highlight?: boolean;
  /** open the band out from the estimate on first paint */
  animate?: boolean;
  format?: ValueFormatter;
  /** what the bar measures, for the accessible name and tooltip */
  label?: string;
  levelLabel?: string;
  size?: "sm" | "md";
  /** a second, wider interval drawn as an outline behind the band (the calibrated one, D309) */
  outer?: { low: number; high: number; label: string };
}) {
  const format = (v: number) => formatValue(v, formatSpec);
  const left = pos(low, domain);
  const right = pos(high, domain);
  const point = pos(estimate, domain);
  const width = `calc(${right} - ${left})`;
  const summary =
    `${label ? `${label}: ` : ""}${format(estimate)}, ${levelLabel} ${format(low)} to ${format(high)}` +
    (outer ? `, ${outer.label} ${format(outer.low)} to ${format(outer.high)}` : "");
  const origin = `${(((estimate - low) / (high - low || 1)) * 100).toFixed(2)}% 50%`;

  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <div
            data-slot="interval-bar"
            data-highlight={highlight || undefined}
            role="img"
            aria-label={summary}
            tabIndex={0}
            className={cn(
              "group/interval relative w-full rounded-[4px] outline-none focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
              size === "sm" ? "h-4" : "h-6",
              className,
            )}
            {...props}
          />
        }
      >
        {ticks?.map((t) => (
          <span key={t} aria-hidden className="absolute inset-y-0 w-px bg-line" style={{ left: pos(t, domain) }} />
        ))}
        {reference !== undefined && (
          <span
            aria-hidden
            data-slot="interval-reference"
            className="absolute -inset-y-0.5 w-0 border-l border-dashed border-ink-3/60"
            style={{ left: pos(reference, domain) }}
          />
        )}
        {outer && (
          <span
            aria-hidden
            data-slot="interval-outer"
            className={cn(
              "absolute top-1/2 -translate-y-1/2 rounded-full",
              size === "sm" ? "h-3" : "h-4",
              highlight
                ? "shadow-[inset_0_0_0_1px_color-mix(in_oklch,var(--green)_45%,transparent)]"
                : "shadow-[inset_0_0_0_1px_var(--line-strong)]",
            )}
            style={{ left: pos(outer.low, domain), width: `calc(${pos(outer.high, domain)} - ${pos(outer.low, domain)})` }}
          />
        )}
        <span
          aria-hidden
          data-slot="interval-band"
          className={cn(
            "absolute top-1/2 -translate-y-1/2 rounded-full transition-[scale,background-color] duration-150 ease-out-strong",
            size === "sm" ? "h-1.5" : "h-2",
            highlight
              ? "bg-green-tint shadow-[inset_0_0_0_1px_color-mix(in_oklch,var(--green)_45%,transparent)]"
              : "bg-hover-2 shadow-[inset_0_0_0_1px_var(--line-strong)] group-hover/interval:bg-hover",
            animate && "duration-[380ms] starting:scale-x-0",
          )}
          style={{ left, width, transformOrigin: origin }}
        />
        <span
          aria-hidden
          data-slot="interval-point"
          className={cn(
            "absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full shadow-[0_0_0_2px_var(--surface)]",
            size === "sm" ? "size-2" : "size-2.5",
            highlight ? "bg-green" : "bg-ink",
          )}
          style={{ left: point }}
        />
      </TooltipTrigger>
      <TooltipContent className="flex-col items-start gap-0.5 font-normal">
        <span className="font-medium tabular-nums">
          {label ? `${label} · ` : ""}
          {format(estimate)}
        </span>
        <span className="text-(--tooltip-muted) tabular-nums">
          {levelLabel}: {format(low)} to {format(high)}
        </span>
        {outer && (
          <span className="text-(--tooltip-muted) tabular-nums">
            {outer.label}: {format(outer.low)} to {format(outer.high)}
          </span>
        )}
      </TooltipContent>
    </Tooltip>
  );
}

export { IntervalAxis, IntervalBar };
