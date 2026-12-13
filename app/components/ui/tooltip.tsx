"use client";

import * as React from "react";
import { Tooltip as TooltipPrimitive } from "@base-ui/react/tooltip";

import { cn } from "@/lib/utils";

/* 300ms before the first tooltip; once one is showing, neighbours open
 * instantly (Base UI's grouping `timeout`), so scanning a toolbar feels fast. */
function TooltipProvider({ delay = 300, ...props }: TooltipPrimitive.Provider.Props) {
  return <TooltipPrimitive.Provider data-slot="tooltip-provider" delay={delay} {...props} />;
}

function Tooltip({ ...props }: TooltipPrimitive.Root.Props) {
  return <TooltipPrimitive.Root data-slot="tooltip" {...props} />;
}

function TooltipTrigger({ ...props }: TooltipPrimitive.Trigger.Props) {
  return <TooltipPrimitive.Trigger data-slot="tooltip-trigger" {...props} />;
}

/* Inverted chip. Arrowless by default (`showArrow` to opt in). Any `<kbd>`
 * inside (or <TooltipKbd>) renders as a muted shortcut hint. */
function TooltipContent({
  className,
  side = "top",
  sideOffset = 6,
  align = "center",
  alignOffset = 0,
  showArrow = false,
  children,
  ...props
}: TooltipPrimitive.Popup.Props &
  Pick<TooltipPrimitive.Positioner.Props, "align" | "alignOffset" | "side" | "sideOffset"> & {
    showArrow?: boolean;
  }) {
  return (
    <TooltipPrimitive.Portal>
      <TooltipPrimitive.Positioner
        align={align}
        alignOffset={alignOffset}
        side={side}
        sideOffset={sideOffset}
        className="isolate z-50"
      >
        <TooltipPrimitive.Popup
          data-slot="tooltip-content"
          className={cn(
            "relative z-50 flex w-fit max-w-64 origin-(--transform-origin) items-center gap-1.5 rounded-control bg-tooltip px-2 py-1 text-[12px] leading-[1.35] font-medium text-balance text-tooltip-foreground shadow-[0_0_0_1px_var(--tooltip-border),0_4px_12px_oklch(0_0_0/0.14)]",
            "transition-[opacity,scale,translate] duration-120 ease-out-strong",
            "data-starting-style:scale-[0.96] data-starting-style:opacity-0 data-ending-style:scale-[0.96] data-ending-style:opacity-0 data-ending-style:duration-100",
            "data-[side=bottom]:data-starting-style:-translate-y-[2px] data-[side=top]:data-starting-style:translate-y-[2px] data-[side=left]:data-starting-style:translate-x-[2px] data-[side=right]:data-starting-style:-translate-x-[2px]",
            /* hopping between grouped tooltips swaps without re-animating */
            "data-instant:transition-none",
            "[&_kbd]:inline-flex [&_kbd]:h-4 [&_kbd]:min-w-4 [&_kbd]:items-center [&_kbd]:justify-center [&_kbd]:rounded-[4px] [&_kbd]:bg-[oklch(1_0_0/0.1)] [&_kbd]:px-1 [&_kbd]:font-sans [&_kbd]:text-[11px] [&_kbd]:font-normal [&_kbd]:text-(--tooltip-muted)",
            className,
          )}
          {...props}
        >
          {children}
          {showArrow && (
            <TooltipPrimitive.Arrow className="z-50 size-2.5 rotate-45 rounded-[2px] bg-tooltip data-[side=bottom]:-top-1 data-[side=left]:-right-1 data-[side=right]:-left-1 data-[side=top]:-bottom-1" />
          )}
        </TooltipPrimitive.Popup>
      </TooltipPrimitive.Positioner>
    </TooltipPrimitive.Portal>
  );
}

/* shortcut hint — `<TooltipKbd>⌘</TooltipKbd><TooltipKbd>K</TooltipKbd>` */
function TooltipKbd({ className, ...props }: React.ComponentProps<"kbd">) {
  return <kbd data-slot="tooltip-kbd" className={cn("first-of-type:ml-0.5", className)} {...props} />;
}

export { Tooltip, TooltipTrigger, TooltipContent, TooltipProvider, TooltipKbd };
