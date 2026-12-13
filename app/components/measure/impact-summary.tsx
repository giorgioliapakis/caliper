import * as React from "react";

import { IntervalBar } from "@/components/measure/interval-bar";
import { Term } from "@/components/measure/term";
import { formatValue, type ValueFormatter } from "@/components/measure/value-format";
import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * IMPACT SUMMARY — what a change is expected to do, with its uncertainty
 *
 *   <ImpactSummary
 *     impact={{ kpi_delta: 4180, ci_low: -1250, ci_high: 9600, ci_level: 0.9,
 *               prob_improvement: 0.86, downside: -1250, horizon_days: 28 }}
 *     kpi="revenue" format={{ style: "currency", currency: "USD", signed: true }}
 *   />
 *
 * Three readings side by side (expected change with its interval, chance it
 * improves on doing nothing, the bad-but-plausible case) over an interval bar
 * centred on zero. The bar turns green only when the whole interval is above
 * zero, the same decision-ready signal as everywhere else.
 * ───────────────────────────────────────────────────────── */

type Impact = {
  kpi_delta: number;
  ci_low: number;
  ci_high: number;
  ci_level?: number;
  prob_improvement: number;
  downside: number;
  horizon_days: number;
};

function ImpactSummary({
  impact,
  kpi = "revenue",
  format: formatSpec = { style: "number", digits: 0, signed: true },
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "children"> & {
  impact: Impact;
  /** the KPI's name in prose ("revenue", "orders") */
  kpi?: string;
  format?: ValueFormatter;
}) {
  const format = (v: number) => formatValue(v, formatSpec);
  const level = Math.round((impact.ci_level ?? 0.9) * 100);
  const reach = Math.max(Math.abs(impact.ci_low), Math.abs(impact.ci_high), Math.abs(impact.downside)) * 1.1 || 1;
  const confident = impact.ci_low > 0;
  const p = Math.round(impact.prob_improvement * 100);

  return (
    <div data-slot="impact-summary" className={cn("flex flex-col gap-3", className)} {...props}>
      <dl className="grid grid-cols-1 gap-3 min-[420px]:grid-cols-3">
        <div className="flex min-w-0 flex-col gap-0.5">
          <dt className="text-[11.5px] text-ink-3">Expected change in {kpi}</dt>
          <dd className="text-[17px] leading-6 font-semibold tracking-[-0.01em] text-ink tabular-nums">
            {format(impact.kpi_delta)}
          </dd>
          <dd className="text-[12px] text-ink-3 tabular-nums">
            <Term k="interval" definition={`${level}% interval: the range the true change probably sits in.`}>
              {level}% interval
            </Term>{" "}
            {format(impact.ci_low)} to {format(impact.ci_high)}
          </dd>
        </div>
        <div className="flex min-w-0 flex-col gap-0.5">
          <dt className="text-[11.5px] text-ink-3">
            <Term k="probImprovement">Chance it helps</Term>
          </dt>
          <dd className="text-[17px] leading-6 font-semibold tracking-[-0.01em] text-ink tabular-nums">{p}%</dd>
          <dd className="flex items-center gap-2">
            <span
              className="h-1 w-full max-w-24 overflow-hidden rounded-full bg-hover-2"
              role="img"
              aria-label={`${p} in 100 plausible outcomes improve ${kpi}`}
            >
              <span className="block h-full rounded-full bg-ink-2" style={{ width: `${p}%` }} />
            </span>
          </dd>
        </div>
        <div className="flex min-w-0 flex-col gap-0.5">
          <dt className="text-[11.5px] text-ink-3">
            <Term k="downside">Downside</Term>
          </dt>
          <dd
            className={cn(
              "text-[17px] leading-6 font-semibold tracking-[-0.01em] tabular-nums",
              impact.downside < 0 ? "text-red" : "text-ink",
            )}
          >
            {format(impact.downside)}
          </dd>
          <dd className="text-[12px] text-ink-3">1 in 20 outcomes is worse</dd>
        </div>
      </dl>
      <div className="flex flex-col gap-1">
        <IntervalBar
          size="sm"
          estimate={impact.kpi_delta}
          low={impact.ci_low}
          high={impact.ci_high}
          domain={[-reach, reach]}
          reference={0}
          highlight={confident}
          format={formatSpec}
          label={`Change in ${kpi}`}
          levelLabel={`${level}% interval`}
        />
        <div className="flex justify-between text-[11px] text-ink-3">
          <span>Worse</span>
          <span>No change</span>
          <span>Better</span>
        </div>
      </div>
      <p className="text-[12px] text-ink-3">Over the next {impact.horizon_days} days.</p>
    </div>
  );
}

export { ImpactSummary };
export type { Impact };
