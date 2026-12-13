"use client";

import * as ResizablePrimitive from "react-resizable-panels";

import { cn } from "@/lib/utils";

/* Resizable — shadcn's names (ResizablePanelGroup / ResizablePanel /
 * ResizableHandle) over react-resizable-panels v4 (Group / Panel / Separator).
 *
 * v4 notes: sizes are strings for percentages ("30%" or "30") and numbers for
 * pixels; the group takes `orientation` (not `direction`). The separator
 * exposes its interaction state as data-separator="inactive|hover|active|focus|disabled",
 * which drives the hairline → brand highlight below. */

function ResizablePanelGroup({ className, ...props }: ResizablePrimitive.GroupProps) {
  return (
    <ResizablePrimitive.Group
      data-slot="resizable-panel-group"
      className={cn("flex h-full w-full aria-[orientation=vertical]:flex-col", className)}
      {...props}
    />
  );
}

function ResizablePanel({ ...props }: ResizablePrimitive.PanelProps) {
  return <ResizablePrimitive.Panel data-slot="resizable-panel" {...props} />;
}

function ResizableHandle({
  withHandle,
  className,
  ...props
}: ResizablePrimitive.SeparatorProps & {
  withHandle?: boolean;
}) {
  return (
    <ResizablePrimitive.Separator
      data-slot="resizable-handle"
      className={cn(
        // the visible hairline; `after` widens the hit area to 8px
        `group/handle relative flex w-px items-center justify-center bg-line outline-none
         transition-colors duration-150 ease-out
         after:absolute after:inset-y-0 after:left-1/2 after:w-2 after:-translate-x-1/2
         data-[separator=hover]:bg-line-strong data-[separator=active]:bg-brand focus-visible:bg-brand`,
        // horizontal separators (between stacked panels in a vertical group)
        `aria-[orientation=horizontal]:h-px aria-[orientation=horizontal]:w-full
         aria-[orientation=horizontal]:after:left-0 aria-[orientation=horizontal]:after:h-2
         aria-[orientation=horizontal]:after:w-full aria-[orientation=horizontal]:after:translate-x-0
         aria-[orientation=horizontal]:after:-translate-y-1/2 [&[aria-orientation=horizontal]>div]:rotate-90`,
        className,
      )}
      {...props}
    >
      {withHandle && (
        <div
          className={cn(
            `z-10 flex h-6 w-3 items-center justify-center gap-[2px] rounded-full bg-surface shadow-btn
             transition-[transform,box-shadow] duration-150 ease-out-strong`,
            `group-data-[separator=hover]/handle:scale-110 group-data-[separator=active]/handle:scale-110
             group-data-[separator=active]/handle:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
             group-focus-visible/handle:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]`,
          )}
        >
          <span className="h-2.5 w-px rounded-full bg-ink-3" />
          <span className="h-2.5 w-px rounded-full bg-ink-3" />
        </div>
      )}
    </ResizablePrimitive.Separator>
  );
}

export { ResizableHandle, ResizablePanel, ResizablePanelGroup };
