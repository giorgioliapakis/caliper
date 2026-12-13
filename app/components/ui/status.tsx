import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * STATUS — the quiet way to show state
 * Neutral ink-2 text with a small colored dot: color is a signal, not a
 * fill. Use it for status columns and lists; keep Badge for the rare pill
 * that should shout.
 *   variant  dot (default) · chip (neutral hairline pill around the dot)
 *   tone     neutral · green · orange · red · brand, or `color` for any hue
 *   pulse    a soft ring for live states (running, syncing)
 * ───────────────────────────────────────────────────────── */

const statusVariants = cva(
  "inline-flex w-fit shrink-0 items-center gap-1.5 whitespace-nowrap text-ink-2 tabular-nums",
  {
    variants: {
      variant: {
        dot: "text-[13px]",
        chip: "h-[22px] rounded-full bg-surface pr-2 pl-[7px] text-[12px] font-medium shadow-hairline",
      },
    },
    defaultVariants: { variant: "dot" },
  },
);

const TONES = {
  neutral: "var(--ink-3)",
  green: "var(--green)",
  orange: "var(--orange)",
  red: "var(--red)",
  brand: "var(--brand)",
} as const;

export type StatusTone = keyof typeof TONES;

function Status({
  className,
  variant = "dot",
  tone = "neutral",
  color,
  pulse = false,
  render,
  children,
  ...props
}: useRender.ComponentProps<"span"> &
  VariantProps<typeof statusVariants> & {
    tone?: StatusTone;
    /** any CSS color for the dot; overrides tone */
    color?: string;
    /** soft expanding ring for live states */
    pulse?: boolean;
  }) {
  const dotColor = color ?? TONES[tone];

  return useRender({
    defaultTagName: "span",
    props: mergeProps<"span">(
      {
        className: cn(statusVariants({ variant }), className),
        children: (
          <>
            <span
              aria-hidden
              data-slot="status-dot"
              className="relative size-1.5 shrink-0 rounded-full"
              style={{ background: dotColor }}
            >
              {pulse && (
                <span
                  className="absolute inset-0 animate-ping rounded-full opacity-60 [animation-duration:1.6s]"
                  style={{ background: dotColor }}
                />
              )}
            </span>
            {children}
          </>
        ),
      },
      props,
    ),
    render,
    state: { slot: "status", variant, tone },
  });
}

export { Status, statusVariants };
