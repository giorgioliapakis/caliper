import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * BADGE — small pills for status, counts and labels
 *   shadcn variants: default · secondary · destructive · outline · ghost · link
 *   tones (ValuePill): neutral · green · orange · red · brand, ringed with a
 *                      28% mix of the hue
 *   dot    — leading status dot in the current color
 *   color  — any base hue, derived into a pastel pill via .status-tag
 *            (e.g. color="oklch(0.671 0.118 219.351)")
 *   render — compose onto another element, e.g. render={<a href="/x" />}
 * ───────────────────────────────────────────────────────── */
const badgeVariants = cva(
  `inline-flex w-fit shrink-0 items-center justify-center gap-1 overflow-hidden rounded-full border border-transparent
   font-medium whitespace-nowrap tabular-nums transition-[color,background-color,box-shadow] duration-150
   focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)] focus-visible:outline-none
   aria-invalid:border-red [&>svg]:pointer-events-none [&>svg]:size-3`,
  {
    variants: {
      variant: {
        default: "bg-ink text-canvas [a&]:hover:opacity-90",
        secondary: "bg-hover-2 text-ink [a&]:hover:bg-line-strong",
        destructive: `bg-red-tint text-red border-[color-mix(in_oklch,var(--red)_28%,transparent)] [a&]:hover:brightness-95`,
        outline: "border-line-strong text-ink [a&]:hover:bg-hover",
        ghost: "text-ink-2 [a&]:hover:bg-hover [a&]:hover:text-ink",
        link: "text-brand-ink underline-offset-4 [a&]:hover:underline",
        neutral: "border-line bg-field text-ink-2",
        green: `bg-green-tint text-green border-[color-mix(in_oklch,var(--green)_28%,transparent)]`,
        orange: `bg-orange-tint text-orange border-[color-mix(in_oklch,var(--orange)_28%,transparent)]`,
        red: `bg-red-tint text-red border-[color-mix(in_oklch,var(--red)_28%,transparent)]`,
        brand: `bg-brand-tint text-brand-ink border-[color-mix(in_oklch,var(--brand)_28%,transparent)]`,
      },
      size: {
        sm: "h-5 px-1.5 text-[11.5px]",
        default: "h-[22px] px-2 text-[12px]",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

function Badge({
  className,
  variant = "default",
  size = "default",
  dot = false,
  color,
  style,
  render,
  children,
  ...props
}: useRender.ComponentProps<"span"> &
  VariantProps<typeof badgeVariants> & {
    /** leading status dot in the badge's text color */
    dot?: boolean;
    /** base hue for a .status-tag pill; overrides the variant's colors */
    color?: string;
  }) {
  return useRender({
    defaultTagName: "span",
    props: mergeProps<"span">(
      {
        className: cn(
          badgeVariants({ variant: color ? null : variant, size }),
          color && "status-tag",
          dot && (size === "sm" ? "pl-1.5" : "pl-[7px]"),
          className,
        ),
        style: color ? ({ "--tag-base": color, ...style } as React.CSSProperties) : style,
        children: (
          <>
            {dot && <span aria-hidden data-slot="badge-dot" className="size-1.5 shrink-0 rounded-full bg-current" />}
            {children}
          </>
        ),
      },
      props,
    ),
    render,
    state: {
      slot: "badge",
      variant: color ? "tag" : variant,
    },
  });
}

export { Badge, badgeVariants };
