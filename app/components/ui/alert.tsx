import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

/* A card-weight callout (tints are layered over surface so the alpha tints of
 * dark mode never let the backdrop through). Put a Hugeicon first and it takes the left column.
 * Color stays a condiment: tones tint the card and the icon, the text stays ink. */
const alertVariants = cva(
  `relative grid w-full grid-cols-[0_1fr] items-start gap-y-0.5 rounded-card px-3 py-2.5 text-[13px] text-ink
   has-[>svg]:grid-cols-[16px_1fr] has-[>svg]:gap-x-2.5 [&>svg]:size-4 [&>svg]:translate-y-0.5
   has-data-[slot=alert-action]:grid-cols-[0_1fr_auto] has-[>svg]:has-data-[slot=alert-action]:grid-cols-[16px_1fr_auto]`,
  {
    variants: {
      variant: {
        default: "bg-surface shadow-card [&>svg]:text-ink-2",
        destructive: `bg-surface bg-[linear-gradient(var(--red-tint),var(--red-tint))] shadow-[0_0_0_1px_color-mix(in_oklch,var(--red)_22%,transparent)] [&>svg]:text-red *:data-[slot=alert-title]:text-red`,
        success: `bg-surface bg-[linear-gradient(var(--green-tint),var(--green-tint))] shadow-[0_0_0_1px_color-mix(in_oklch,var(--green)_22%,transparent)] [&>svg]:text-green`,
        warning: `bg-surface bg-[linear-gradient(var(--orange-tint),var(--orange-tint))] shadow-[0_0_0_1px_color-mix(in_oklch,var(--orange)_22%,transparent)] [&>svg]:text-orange`,
        info: `bg-surface bg-[linear-gradient(var(--brand-tint),var(--brand-tint))] shadow-[0_0_0_1px_color-mix(in_oklch,var(--brand)_22%,transparent)] [&>svg]:text-brand`,
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Alert({ className, variant, ...props }: React.ComponentProps<"div"> & VariantProps<typeof alertVariants>) {
  return (
    <div
      data-slot="alert"
      data-variant={variant}
      role="alert"
      className={cn(alertVariants({ variant }), className)}
      {...props}
    />
  );
}

function AlertTitle({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="alert-title"
      className={cn("col-start-2 min-h-4 leading-5 font-medium text-pretty", className)}
      {...props}
    />
  );
}

function AlertDescription({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="alert-description"
      className={cn(
        "col-start-2 grid justify-items-start gap-1 text-[12.5px] leading-[1.5] text-ink-2 [&_p]:leading-relaxed",
        className,
      )}
      {...props}
    />
  );
}

/* Top-right slot for a small action (e.g. a size="xs" Button), like shadcn's. It takes its own
 * grid column beside the title (nudged to sit 8px from the top-right corner), so long titles
 * wrap next to it instead of running underneath. */
function AlertAction({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="alert-action"
      className={cn("col-start-3 row-start-1 -mt-0.5 -mr-1 -mb-1.5 ml-3 self-start", className)}
      {...props}
    />
  );
}

export { Alert, AlertTitle, AlertDescription, AlertAction };
