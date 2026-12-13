import * as React from "react";

import { cn } from "@/lib/utils";

/* Grows with its content (`field-sizing: content`), same surface, ring and
 * focus/invalid halos as Input. */
function Textarea({ className, ...props }: React.ComponentProps<"textarea">) {
  return (
    <textarea
      data-slot="textarea"
      className={cn(
        `flex field-sizing-content min-h-16 w-full rounded-control bg-surface px-2.5 py-[7px] text-[13px] leading-[1.45]
         text-ink shadow-btn outline-none transition-[box-shadow,background-color] duration-150 ease-out
         placeholder:text-ink-3 selection:bg-brand-tint
         disabled:cursor-not-allowed disabled:opacity-50`,
        "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
        "aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]",
        className,
      )}
      {...props}
    />
  );
}

export { Textarea };
