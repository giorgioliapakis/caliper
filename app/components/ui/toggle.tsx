"use client";

import { Toggle as TogglePrimitive } from "@base-ui/react/toggle";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

/* A two-state button. Off is quiet ink-2 on nothing; on is the library's
 * "selected" treatment: solid ink with canvas text. */
const toggleVariants = cva(
  `inline-flex shrink-0 items-center justify-center gap-1.5 rounded-control font-medium whitespace-nowrap text-ink-2
   outline-none select-none transition-[background-color,box-shadow,color,transform] duration-150 ease-out
   hover:bg-hover hover:text-ink active:scale-[0.96]
   focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
   disabled:pointer-events-none disabled:opacity-50 data-disabled:pointer-events-none data-disabled:opacity-50
   aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]
   data-pressed:bg-ink data-pressed:text-canvas data-pressed:hover:bg-ink data-pressed:hover:text-canvas
   [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4`,
  {
    variants: {
      variant: {
        default: "bg-transparent",
        outline: "bg-surface shadow-btn hover:bg-inset",
      },
      size: {
        default: "h-8 min-w-8 px-2 text-[13px]",
        sm: "h-7 min-w-7 px-1.5 text-[12px] [&_svg:not([class*='size-'])]:size-3.5",
        lg: "h-9 min-w-9 px-2.5 text-[13px]",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

function Toggle({
  className,
  variant = "default",
  size = "default",
  ...props
}: TogglePrimitive.Props & VariantProps<typeof toggleVariants>) {
  return (
    <TogglePrimitive
      data-slot="toggle"
      className={cn(toggleVariants({ variant, size, className }))}
      {...props}
    />
  );
}

export { Toggle, toggleVariants };
