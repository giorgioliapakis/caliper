import * as React from "react";

import { cn } from "@/lib/utils";

/* Small keycaps for shortcuts. Inside a tooltip they flip to a translucent
 * cap on the inverted surface. */
function Kbd({ className, ...props }: React.ComponentProps<"kbd">) {
  return (
    <kbd
      data-slot="kbd"
      className={cn(
        `pointer-events-none inline-flex h-5 align-middle w-fit min-w-5 items-center justify-center gap-0.5 rounded-[5px] bg-field px-1
         font-sans text-[11px] leading-none font-medium text-ink-2 tabular-nums shadow-hairline select-none`,
        "[&_svg:not([class*='size-'])]:size-3",
        `[[data-slot=tooltip-content]_&]:bg-tooltip-foreground/15 [[data-slot=tooltip-content]_&]:text-tooltip-foreground
         [[data-slot=tooltip-content]_&]:shadow-none`,
        className,
      )}
      {...props}
    />
  );
}

function KbdGroup({ className, ...props }: React.ComponentProps<"div">) {
  return <kbd data-slot="kbd-group" className={cn("inline-flex items-center gap-1 align-middle font-sans", className)} {...props} />;
}

export { Kbd, KbdGroup };
