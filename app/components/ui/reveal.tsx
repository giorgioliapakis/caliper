"use client";

import * as React from "react";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * REVEAL — morph content open and shut, in place
 * The library's height grammar, packaged: grid-template-rows 0fr → 1fr with
 * a fade and a 4px settle, so the space opens as the content arrives. No
 * measuring, no unmounting: children stay mounted (and `inert` while shut),
 * so closing reverses mid-flight and state inside survives. Closing runs a
 * touch faster than opening. Once fully open the clip lifts, so shadows and
 * focus rings inside aren't cut off.
 * For a trigger + panel with Base UI semantics use Collapsible (`animated`);
 * Reveal is for any open/closed state you already hold.
 * ───────────────────────────────────────────────────────── */

const EASE = "cubic-bezier(0.23, 1, 0.32, 1)";

function Reveal({
  open,
  duration = 200,
  className,
  style,
  children,
  onTransitionEnd,
  ...props
}: React.ComponentProps<"div"> & {
  open: boolean;
  /** opening duration in ms; closing runs at 80% of it */
  duration?: number;
}) {
  /* the clip lifts once the opening morph has landed */
  const [settled, setSettled] = React.useState({ open, done: open });
  if (settled.open !== open) setSettled({ open, done: open && duration === 0 });

  const ms = open ? duration : Math.round(duration * 0.8);

  return (
    <div
      data-slot="reveal"
      data-open={open ? "" : undefined}
      data-closed={open ? undefined : ""}
      className={cn("grid", className)}
      style={{
        gridTemplateRows: open ? "1fr" : "0fr",
        opacity: open ? 1 : 0,
        translate: open ? "0 0" : "0 -4px",
        transitionProperty: "grid-template-rows, opacity, translate",
        transitionDuration: `${ms}ms`,
        transitionTimingFunction: EASE,
        ...style,
      }}
      onTransitionEnd={(event) => {
        if (event.target === event.currentTarget && event.propertyName === "grid-template-rows" && open) {
          setSettled({ open, done: true });
        }
        onTransitionEnd?.(event);
      }}
      {...props}
    >
      <div
        data-slot="reveal-content"
        inert={!open}
        className={cn("min-h-0", settled.done ? "overflow-visible" : "overflow-hidden")}
      >
        {children}
      </div>
    </div>
  );
}

export { Reveal };
