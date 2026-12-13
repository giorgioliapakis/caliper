"use client";

import * as React from "react";
import { Dialog as SheetPrimitive } from "@base-ui/react/dialog";
import { HugeiconsIcon } from "@hugeicons/react";
import { Cancel01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

function Sheet({ ...props }: SheetPrimitive.Root.Props) {
  return <SheetPrimitive.Root data-slot="sheet" {...props} />;
}

function SheetTrigger({ ...props }: SheetPrimitive.Trigger.Props) {
  return <SheetPrimitive.Trigger data-slot="sheet-trigger" {...props} />;
}

function SheetClose({ ...props }: SheetPrimitive.Close.Props) {
  return <SheetPrimitive.Close data-slot="sheet-close" {...props} />;
}

function SheetPortal({ ...props }: SheetPrimitive.Portal.Props) {
  return <SheetPrimitive.Portal data-slot="sheet-portal" {...props} />;
}

function SheetOverlay({ className, ...props }: SheetPrimitive.Backdrop.Props) {
  return (
    <SheetPrimitive.Backdrop
      data-slot="sheet-overlay"
      className={cn(
        "fixed inset-0 z-50 bg-[oklch(0.2_0.01_260/0.18)] backdrop-blur-[2px] dark:bg-[oklch(0.1_0.005_260/0.5)]",
        "transition-opacity duration-300 ease-out data-starting-style:opacity-0 data-ending-style:opacity-0 data-ending-style:duration-200",
        className,
      )}
      {...props}
    />
  );
}

/* The panel floats 8px off the viewport edge with window radius — a sheet of
 * paper laid over the page rather than a slab bolted to it. */
function SheetContent({
  className,
  children,
  side = "right",
  showCloseButton = true,
  ...props
}: SheetPrimitive.Popup.Props & {
  side?: "top" | "right" | "bottom" | "left";
  showCloseButton?: boolean;
}) {
  return (
    <SheetPortal>
      <SheetOverlay />
      <SheetPrimitive.Popup
        data-slot="sheet-content"
        data-side={side}
        className={cn(
          "fixed z-50 flex flex-col gap-4 overflow-hidden rounded-window bg-surface text-ink shadow-overlay outline-none",
          /* slides fully off its edge; enter 380ms ease-out-strong, exit 200ms ease-in-out-strong */
          "transition-[translate] duration-[380ms] ease-out-strong data-ending-style:duration-200 data-ending-style:ease-in-out-strong",
          side === "right" &&
            "inset-y-2 right-2 w-[calc(75%-0.5rem)] data-ending-style:translate-x-[calc(100%+0.5rem)] data-starting-style:translate-x-[calc(100%+0.5rem)] sm:max-w-sm",
          side === "left" &&
            "inset-y-2 left-2 w-[calc(75%-0.5rem)] data-ending-style:-translate-x-[calc(100%+0.5rem)] data-starting-style:-translate-x-[calc(100%+0.5rem)] sm:max-w-sm",
          side === "top" &&
            "inset-x-2 top-2 h-auto data-ending-style:-translate-y-[calc(100%+0.5rem)] data-starting-style:-translate-y-[calc(100%+0.5rem)]",
          side === "bottom" &&
            "inset-x-2 bottom-2 h-auto data-ending-style:translate-y-[calc(100%+0.5rem)] data-starting-style:translate-y-[calc(100%+0.5rem)]",
          className,
        )}
        {...props}
      >
        {children}
        {showCloseButton && (
          <SheetPrimitive.Close
            data-slot="sheet-close"
            className="primitive-icon-button absolute top-3 right-3 text-ink-3 transition-[color,background-color,scale] duration-100 outline-none hover:bg-hover hover:text-ink focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)] active:scale-[0.94] disabled:pointer-events-none"
          >
            <HugeiconsIcon icon={Cancel01Icon} size={14} strokeWidth={2.2} />
            <span className="sr-only">Close</span>
          </SheetPrimitive.Close>
        )}
      </SheetPrimitive.Popup>
    </SheetPortal>
  );
}

function SheetHeader({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="sheet-header" className={cn("flex flex-col gap-1 px-5 pt-5 pr-12", className)} {...props} />;
}

function SheetFooter({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="sheet-footer"
      className={cn("mt-auto flex flex-col gap-2 border-t border-line primitive-card-footer px-3", className)}
      {...props}
    />
  );
}

function SheetTitle({ className, ...props }: SheetPrimitive.Title.Props) {
  return (
    <SheetPrimitive.Title
      data-slot="sheet-title"
      className={cn("text-[15px] leading-snug font-semibold tracking-[-0.01em] text-ink", className)}
      {...props}
    />
  );
}

function SheetDescription({ className, ...props }: SheetPrimitive.Description.Props) {
  return (
    <SheetPrimitive.Description
      data-slot="sheet-description"
      className={cn("text-[13px] leading-relaxed text-ink-2", className)}
      {...props}
    />
  );
}

export { Sheet, SheetTrigger, SheetClose, SheetContent, SheetHeader, SheetFooter, SheetTitle, SheetDescription };
