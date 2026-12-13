"use client";

import { Switch as SwitchPrimitive } from "@base-ui/react/switch";

import { cn } from "@/lib/utils";

/* Pill track; on = ink. The thumb is sized from CSS vars so it can squash
 * (widen toward the travel direction) while pressed and still land flush
 * against the far edge: translate = track − thumb − 2×inset. */
function Switch({
  className,
  size = "default",
  ...props
}: SwitchPrimitive.Root.Props & {
  size?: "sm" | "default";
}) {
  return (
    <SwitchPrimitive.Root
      data-slot="switch"
      data-size={size}
      className={cn(
        `peer group/switch relative inline-flex h-(--switch-h) w-(--switch-w) shrink-0 items-center rounded-full p-0.5 outline-none
         [--switch-h:20px] [--switch-w:34px] [--thumb:16px]
         data-[size=sm]:[--switch-h:16px] data-[size=sm]:[--switch-w:26px] data-[size=sm]:[--thumb:12px]
         not-data-disabled:active:[--thumb:20px] data-[size=sm]:not-data-disabled:active:[--thumb:15px]
         transition-[background-color,box-shadow] duration-200 ease-out
         data-unchecked:bg-hover-2 data-unchecked:inset-ring data-unchecked:inset-ring-line-strong
         data-checked:bg-ink
         focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand focus-visible:outline-solid
         aria-invalid:ring-[3px] aria-invalid:ring-red-tint aria-invalid:inset-ring-red
         data-disabled:cursor-not-allowed data-disabled:opacity-50`,
        className,
      )}
      {...props}
    >
      <SwitchPrimitive.Thumb
        data-slot="switch-thumb"
        className={cn(
          `pointer-events-none block h-[calc(var(--switch-h)-4px)] w-(--thumb) rounded-full
           shadow-[0_1px_2px_oklch(0_0_0/0.14),0_0_0_0.5px_oklch(0_0_0/0.04)]
           transition-[translate,width,background-color] duration-200 ease-out-strong
           data-unchecked:translate-x-0 data-unchecked:bg-surface dark:data-unchecked:bg-ink
           data-checked:translate-x-[calc(var(--switch-w)-var(--thumb)-4px)] data-checked:bg-canvas`,
        )}
      />
    </SwitchPrimitive.Root>
  );
}

export { Switch };
