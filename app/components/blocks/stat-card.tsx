"use client";

import * as React from "react";
import { Area, AreaChart, YAxis } from "recharts";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDownRight01Icon, ArrowUpRight01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { Progress, type ProgressTone } from "@/components/ui/progress";

/* ─────────────────────────────────────────────────────────
 * STAT CARD — one KPI: label, big tabular value, a colored delta
 *
 *   <StatGrid>                  1 → 2 → 4 columns by its own width
 *     <StatCard
 *       label="Revenue" value="$18,420"
 *       delta={12.4}            number → "+12.4%", green up / red down
 *       invert                  for metrics where down is good (waste, churn)
 *       hint="92% of weekly target"
 *       progress={92}           a thin bar under the value…
 *       sparkline={[…]}         …or a tiny area chart along the bottom edge
 *       icon={<HugeiconsIcon … />}
 *     />
 *
 * Deltas are colored text, never badges. The one crafted beat: when the
 * value changes (a new range, a live update) it rises into place, so the
 * eye catches *that* it changed. Pass a <RollingNumber> as `value` if you
 * want digits to roll instead.
 * ───────────────────────────────────────────────────────── */

type StatTrend = "up" | "down" | "flat";

function formatPercent(delta: number) {
  if (delta === 0) return "0.0%";
  return `${delta > 0 ? "+" : "−"}${Math.abs(delta).toFixed(1)}%`;
}

/* Colored delta text with a direction arrow. Usable on its own in tables. */
function StatDelta({
  value,
  format = formatPercent,
  invert = false,
  className,
  ...props
}: Omit<React.ComponentProps<"span">, "children"> & {
  value: number;
  format?: (value: number) => React.ReactNode;
  /** true when a decrease is the good direction (waste, refunds, churn) */
  invert?: boolean;
}) {
  const trend: StatTrend = value > 0 ? "up" : value < 0 ? "down" : "flat";
  const good = trend === "flat" ? null : (trend === "up") !== invert;

  return (
    <span
      data-slot="stat-delta"
      data-trend={trend}
      className={cn(
        "inline-flex items-center gap-0.5 text-[12px] font-medium whitespace-nowrap tabular-nums",
        good === null ? "text-ink-3" : good ? "text-green" : "text-red",
        className,
      )}
      {...props}
    >
      {trend !== "flat" && (
        <HugeiconsIcon
          icon={trend === "up" ? ArrowUpRight01Icon : ArrowDownRight01Icon}
          size={13}
          strokeWidth={2.2}
          aria-hidden
        />
      )}
      {format(value)}
    </span>
  );
}

/* The value re-enters (8px rise + fade, 380ms ease-out-strong) only when it
 * changes after mount. Derived during render, React's "adjust state when a
 * prop changes" pattern, so there's no effect and no flash. */
function StatValue({ value, className }: { value: React.ReactNode; className?: string }) {
  const comparable = typeof value === "string" || typeof value === "number" ? String(value) : null;
  const [previous, setPrevious] = React.useState(comparable);
  const [changes, setChanges] = React.useState(0);
  if (comparable !== previous) {
    setPrevious(comparable);
    setChanges((n) => n + 1);
  }

  return (
    <CardTitle
      data-slot="stat-value"
      className={cn(
        "text-[24px] leading-8 font-semibold tracking-[-0.02em] whitespace-nowrap tabular-nums",
        className,
      )}
    >
      <span key={changes} className={cn("inline-block", changes > 0 && "animate-fade-up")}>
        {value}
      </span>
    </CardTitle>
  );
}

function StatSparkline({
  data,
  id,
  label,
  format,
}: {
  data: number[];
  id: string;
  label: string;
  format?: (value: number) => React.ReactNode;
}) {
  const config = { value: { label, color: "var(--ink-2)" } } satisfies ChartConfig;
  const points = data.map((value, index) => ({ index, value }));
  const gradient = `stat-fill-${id}`;

  return (
    <ChartContainer
      data-slot="stat-sparkline"
      config={config}
      className="-mt-0.5 aspect-auto h-11 w-full"
      initialDimension={{ width: 240, height: 44 }}
    >
      <AreaChart data={points} margin={{ top: 4, right: 0, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--color-value)" stopOpacity={0.14} />
            <stop offset="100%" stopColor="var(--color-value)" stopOpacity={0} />
          </linearGradient>
        </defs>
        <YAxis hide domain={["dataMin - 0.25 * (dataMax - dataMin)", "dataMax"]} />
        <ChartTooltip
          cursor={false}
          content={
            <ChartTooltipContent
              hideLabel
              className="min-w-0"
              formatter={(v) => (
                <span className="flex flex-1 justify-between gap-3">
                  <span className="text-(--tooltip-muted)">{label}</span>
                  <span className="font-medium tabular-nums">{format ? format(Number(v)) : String(v)}</span>
                </span>
              )}
            />
          }
        />
        <Area
          dataKey="value"
          type="monotone"
          stroke="var(--color-value)"
          strokeWidth={1.5}
          fill={`url(#${gradient})`}
          activeDot={{ r: 3, strokeWidth: 2 }}
          isAnimationActive={false}
        />
      </AreaChart>
    </ChartContainer>
  );
}

type StatCardProps = Omit<React.ComponentProps<typeof Card>, "title"> & {
  label: React.ReactNode;
  value: React.ReactNode;
  /** percent change; formatted with `deltaFormat` */
  delta?: number;
  deltaFormat?: (value: number) => React.ReactNode;
  /** true when a decrease is the good direction */
  invert?: boolean;
  hint?: React.ReactNode;
  /** 0–100; draws a thin bar under the value */
  progress?: number;
  progressTone?: ProgressTone;
  /** a short series drawn as a tiny area chart along the bottom edge */
  sparkline?: number[];
  /** formats sparkline points in the tooltip */
  sparklineFormat?: (value: number) => React.ReactNode;
  /** a 14px icon before the label */
  icon?: React.ReactNode;
};

function StatCard({
  label,
  value,
  delta,
  deltaFormat,
  invert,
  hint,
  progress,
  progressTone = "ink",
  sparkline,
  sparklineFormat,
  icon,
  className,
  children,
  ...props
}: StatCardProps) {
  const id = React.useId().replace(/[^\w-]/g, "");
  const labelText = typeof label === "string" ? label : "Value";
  const hasSparkline = !!sparkline?.length;

  return (
    <Card
      data-slot="stat-card"
      className={cn("min-w-0 gap-2.5", hasSparkline && "gap-2 overflow-hidden pb-0", className)}
      {...props}
    >
      <CardHeader>
        <CardDescription className="flex min-w-0 items-center gap-1.5 text-[12.5px]">
          {icon && (
            <span className="flex shrink-0 text-ink-3 [&_svg:not([class*='size-'])]:size-3.5" aria-hidden>
              {icon}
            </span>
          )}
          <span className="truncate">{label}</span>
        </CardDescription>
        {delta !== undefined && (
          <CardAction>
            <StatDelta value={delta} format={deltaFormat} invert={invert} />
          </CardAction>
        )}
        <StatValue value={value} />
      </CardHeader>
      {(progress !== undefined || hint || children) && (
        <CardContent className="flex flex-col gap-2">
          {progress !== undefined && (
            <Progress
              value={progress}
              tone={progressTone}
              aria-label={`${labelText}, ${Math.round(progress)}% of target`}
            />
          )}
          {hint && <p className="truncate text-[12px] text-ink-3">{hint}</p>}
          {children}
        </CardContent>
      )}
      {sparkline && hasSparkline && <StatSparkline data={sparkline} id={id} label={labelText} format={sparklineFormat} />}
    </Card>
  );
}

/* Responds to its own width: 1 column, 2 from ~512px, `columns` from ~896px
 * (or ~672px for 3), so it lays out the same inside a sidebar or a docs page. */
function StatGrid({
  columns = 4,
  className,
  children,
  ...props
}: React.ComponentProps<"div"> & { columns?: 2 | 3 | 4 }) {
  return (
    <div data-slot="stat-grid" className={cn("@container/stat-grid w-full min-w-0", className)} {...props}>
      <div
        className={cn(
          "grid grid-cols-1 gap-3 @lg/stat-grid:grid-cols-2",
          columns === 3 && "@2xl/stat-grid:grid-cols-3",
          columns === 4 && "@4xl/stat-grid:grid-cols-4",
        )}
      >
        {children}
      </div>
    </div>
  );
}

export default StatCard;
export { StatCard, StatGrid, StatDelta };
export type { StatCardProps };
