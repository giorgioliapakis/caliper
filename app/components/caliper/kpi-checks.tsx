import * as React from "react";

import { Status } from "@/components/ui/status";
import type { Check } from "@/lib/caliper";
import { CHECK_NAMES, kpiCheckSentence } from "@/lib/channels";
import { cn } from "@/lib/utils";

const TONE = { green: "green", amber: "orange", red: "red" } as const;

/* The readiness report's KPI checks (is the KPI recorded, does it vary), one
 * plain sentence each. Every channel's answer depends on these. */
export function KpiChecks({ checks, kpi, className }: { checks: Check[]; kpi: string; className?: string }) {
  if (!checks.length) return null;
  return (
    <ul data-slot="kpi-checks" className={cn("grid gap-2", className)}>
      {checks.map((c) => (
        <li
          key={c.name}
          data-check={c.name}
          data-status={c.status}
          className="grid gap-x-3 gap-y-0.5 text-[12.5px] sm:grid-cols-[11.5rem_minmax(0,1fr)]"
        >
          <Status tone={TONE[c.status]} className="text-[12.5px] text-ink">
            {CHECK_NAMES[c.name] ?? c.name}
          </Status>
          <span className="text-ink-2">{kpiCheckSentence(c, kpi)}</span>
        </li>
      ))}
    </ul>
  );
}
