import * as React from "react";

import { Status, type StatusTone } from "@/components/ui/status";

/* ─────────────────────────────────────────────────────────
 * READINESS BADGE — can the data answer this question?
 * A Status dot: green ready, amber (orange) with caveats, red not yet.
 *
 *   <ReadinessBadge status="amber" />                 "Caveats"
 *   <ReadinessBadge status="red" variant="chip" />    a hairline pill
 *   <ReadinessBadge status="green" label="Ready to model" />
 * ───────────────────────────────────────────────────────── */

type ReadinessStatus = "green" | "amber" | "red";

const READINESS: Record<ReadinessStatus, { tone: StatusTone; label: string; long: string }> = {
  green: { tone: "green", label: "Ready", long: "Ready to model" },
  amber: { tone: "orange", label: "Caveats", long: "Model with caveats" },
  red: { tone: "red", label: "Not yet", long: "Can't answer yet" },
};

function ReadinessBadge({
  status,
  label,
  long = false,
  ...props
}: Omit<React.ComponentProps<typeof Status>, "tone" | "color" | "children"> & {
  status: ReadinessStatus | string;
  label?: React.ReactNode;
  /** the longer label ("Model with caveats") */
  long?: boolean;
}) {
  const r = READINESS[status as ReadinessStatus] ?? { tone: "neutral" as StatusTone, label: status, long: status };
  return (
    <Status tone={r.tone} data-readiness={status} {...props}>
      {label ?? (long ? r.long : r.label)}
    </Status>
  );
}

export { ReadinessBadge, READINESS };
export type { ReadinessStatus };
