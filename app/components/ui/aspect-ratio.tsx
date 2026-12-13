import * as React from "react";

import { cn } from "@/lib/utils";

/* Locks its content to a width/height ratio with CSS aspect-ratio (no
 * primitive needed). Children fill it: drop in an <img className="size-full object-cover" />. */
function AspectRatio({ ratio, className, style, ...props }: React.ComponentProps<"div"> & { ratio: number }) {
  return (
    <div
      data-slot="aspect-ratio"
      style={{ "--ratio": ratio, ...style } as React.CSSProperties}
      className={cn("relative aspect-(--ratio)", className)}
      {...props}
    />
  );
}

export { AspectRatio };
