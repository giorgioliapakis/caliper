"use client";

import * as React from "react";

import { cn } from "@/lib/utils";

/* A plain <label> (as in shadcn's Base UI style). Dims itself when it sits
 * after a disabled control (`peer`), or inside a disabled group. */
function Label({ className, ...props }: React.ComponentProps<"label">) {
  return (
    <label
      data-slot="label"
      className={cn(
        `flex items-center gap-2 text-[13px] leading-none font-medium text-ink select-none
         group-data-[disabled=true]:pointer-events-none group-data-[disabled=true]:opacity-50
         peer-disabled:cursor-not-allowed peer-disabled:opacity-50
         peer-data-disabled:cursor-not-allowed peer-data-disabled:opacity-50`,
        className,
      )}
      {...props}
    />
  );
}

export { Label };
