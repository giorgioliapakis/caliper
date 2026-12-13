import * as React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Status } from "@/components/ui/status";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { RunSummary } from "@/lib/caliper";
import { monthDay, relativeTime } from "@/lib/format";

/* Which model a page is reading, and how fresh its data is. */
export function ModelStamp({ run }: { run: RunSummary }) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <span
            tabIndex={0}
            className="rounded-full outline-none focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]"
          />
        }
      >
        <Status variant="chip" tone={run.converged === false ? "orange" : "neutral"}>
          {run.data_through ? `Data through ${monthDay(run.data_through)}` : "Latest model"}
          {run.created_at && <span className="text-ink-3">· fitted {relativeTime(run.created_at)}</span>}
        </Status>
      </TooltipTrigger>
      <TooltipContent className="flex-col items-start font-normal">
        <span className="font-mono text-[11.5px]">{run.run_id}</span>
        <span className="text-(--tooltip-muted)">
          {run.engine} engine{run.converged === false ? " · didn't converge" : " · converged"}
        </span>
      </TooltipContent>
    </Tooltip>
  );
}

export const isDemo = (run?: RunSummary) => !!run?.reason?.startsWith("Demo data");

/* Say so when the numbers are the demo seed's, not a measurement. */
export function DemoNotice({ run }: { run?: RunSummary }) {
  if (!isDemo(run)) return null;
  return (
    <Alert data-slot="demo-notice">
      <HugeiconsIcon icon={InformationCircleIcon} strokeWidth={1.8} />
      <AlertTitle>You&apos;re looking at demo data</AlertTitle>
      <AlertDescription>
        The demo seed invented these numbers to show how Caliper reads. They aren&apos;t a measurement of any brand.
      </AlertDescription>
    </Alert>
  );
}
