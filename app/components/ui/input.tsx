import * as React from "react";
import { Input as InputPrimitive } from "@base-ui/react/input";

import { cn } from "@/lib/utils";

/* A 32px field: white surface with the hairline `shadow-btn` ring, a brand
 * focus halo, and a red halo when `aria-invalid` is set. Built on Base UI's
 * Input so it picks up Field state when composed inside Base UI forms. */
function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <InputPrimitive
      type={type}
      data-slot="input"
      className={cn(
        `h-8 w-full min-w-0 rounded-control bg-surface px-2.5 text-[13px] text-ink shadow-btn outline-none
         transition-[box-shadow,background-color] duration-150 ease-out
         placeholder:text-ink-3 selection:bg-brand-tint
         file:mr-2 file:inline-flex file:h-6 file:border-0 file:bg-transparent file:text-[13px] file:font-medium file:text-ink
         disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50
         read-only:bg-inset`,
        "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
        "aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]",
        className,
      )}
      {...props}
    />
  );
}

export { Input };
