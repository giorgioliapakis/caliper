"use client";

import { Checkbox as CheckboxPrimitive } from "@base-ui/react/checkbox";
import { HugeiconsIcon } from "@hugeicons/react";
import { MinusSignIcon, Tick02Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";

/* ApprovalCard's checkbox: a 16px square with a 1.5px inset ring that fills
 * with ink when checked. The tick pops in rather than blinking on.
 * Base UI: pass `indeterminate` (boolean) for the mixed state. */
function Checkbox({ className, ...props }: CheckboxPrimitive.Root.Props) {
  return (
    <CheckboxPrimitive.Root
      data-slot="checkbox"
      className={cn(
        `peer group/checkbox relative inline-flex size-4 shrink-0 items-center justify-center rounded-[5px] text-canvas
         outline-none inset-ring-[1.5px] inset-ring-line-strong
         transition-[background-color,box-shadow,scale] duration-150 ease-out
         not-data-disabled:active:scale-[0.9]
         data-checked:bg-ink data-checked:inset-ring-ink
         data-indeterminate:bg-ink data-indeterminate:inset-ring-ink
         focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand focus-visible:outline-solid
         aria-invalid:ring-[3px] aria-invalid:ring-red-tint aria-invalid:inset-ring-red
         data-disabled:cursor-not-allowed data-disabled:opacity-50
         after:absolute after:-inset-1.5 after:content-['']`,
        className,
      )}
      {...props}
    >
      <CheckboxPrimitive.Indicator
        keepMounted
        data-slot="checkbox-indicator"
        className="grid place-content-center text-current transition-[scale,opacity] duration-200 ease-out-strong data-unchecked:not-data-indeterminate:scale-50 data-unchecked:not-data-indeterminate:opacity-0"
      >
        <HugeiconsIcon
          icon={Tick02Icon}
          size={12}
          strokeWidth={3}
          className="group-data-indeterminate/checkbox:hidden"
        />
        <HugeiconsIcon
          icon={MinusSignIcon}
          size={12}
          strokeWidth={3}
          className="hidden group-data-indeterminate/checkbox:block"
        />
      </CheckboxPrimitive.Indicator>
    </CheckboxPrimitive.Root>
  );
}

export { Checkbox };
