import * as React from "react";

import { cn } from "@/lib/utils";

/* Compact Beautiful UI card: 10px radius, hairline-ringed card shadow, and a
 * 12px / 10px padding rhythm (primitive-card-pad / primitive-card-footer)
 * instead of shadcn's roomy py-6 gap-6. Same parts and slots as shadcn. */
function Card({
  className,
  size = "default",
  ...props
}: React.ComponentProps<"div"> & { size?: "default" | "sm" }) {
  return (
    <div
      data-slot="card"
      data-size={size}
      className={cn(
        "group/card flex flex-col gap-3 rounded-card bg-surface py-3 text-[13px] text-ink shadow-card",
        "data-[size=sm]:gap-2 data-[size=sm]:py-2.5",
        className,
      )}
      {...props}
    />
  );
}

function CardHeader({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="card-header"
      className={cn(
        "@container/card-header grid auto-rows-min grid-rows-[auto_auto] items-start gap-x-3 gap-y-0.5 px-3 group-data-[size=sm]/card:px-2.5",
        "has-data-[slot=card-action]:grid-cols-[1fr_auto] [.border-b]:border-line [.border-b]:pb-3",
        className,
      )}
      {...props}
    />
  );
}

function CardTitle({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="card-title"
      className={cn("text-[14px] leading-5 font-medium text-ink group-data-[size=sm]/card:text-[13px]", className)}
      {...props}
    />
  );
}

function CardDescription({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="card-description"
      className={cn("text-[13px] leading-[1.45] text-ink-2", className)}
      {...props}
    />
  );
}

function CardAction({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="card-action"
      className={cn(
        "col-start-2 row-span-2 row-start-1 self-start justify-self-end",
        className,
      )}
      {...props}
    />
  );
}

function CardContent({ className, ...props }: React.ComponentProps<"div">) {
  return <div data-slot="card-content" className={cn("px-3 group-data-[size=sm]/card:px-2.5", className)} {...props} />;
}

function CardFooter({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="card-footer"
      className={cn(
        "flex items-center gap-2 px-2.5 [.border-t]:border-line [.border-t]:pt-2.5 last:-mb-0.5",
        className,
      )}
      {...props}
    />
  );
}

export {
  Card,
  CardHeader,
  CardFooter,
  CardTitle,
  CardAction,
  CardDescription,
  CardContent,
};
