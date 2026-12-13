import * as React from "react";

import { cn } from "@/lib/utils";

/* Placeholder block. A soft sheen sweeps across instead of the whole block
 * pulsing; the sheen is a lighter token in both themes. Reduced motion
 * leaves the static fill. */
function Skeleton({ className, style, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="skeleton"
      aria-hidden
      className={cn(
        `rounded-control bg-hover-2 bg-size-[200%_100%] [--skeleton-sheen:var(--surface)]
         dark:[--skeleton-sheen:var(--line-strong)]
         bg-[linear-gradient(100deg,transparent_30%,var(--skeleton-sheen)_50%,transparent_70%)]`,
        className,
      )}
      style={{ animation: "shimmer-text 1.8s ease-in-out infinite", ...style }}
      {...props}
    />
  );
}

export { Skeleton };
