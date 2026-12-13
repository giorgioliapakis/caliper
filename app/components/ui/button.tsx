"use client";

import { Button as ButtonPrimitive } from "@base-ui/react/button";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";
import { Spinner } from "@/components/ui/spinner";

const filledShadow = "shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]";

/* Pill-shaped by default — the core button style. Explicit symmetric padding
 * (not a fixed height) on `md` so top/bottom spacing is always equal.
 *
 * Variants are Beautiful UI's (primary, secondary, ghost, brand, success,
 * quiet) plus shadcn's names (default, destructive, outline, link) so
 * shadcn-authored code drops in unchanged.
 *
 * Built on Base UI: compose with `render` instead of `asChild`, e.g.
 * <Button render={<Link href="/app" />} nativeButton={false}>Open</Button>
 *
 * `loading` leads with a spinner (icon buttons swap their icon for it) and
 * disables the button while keeping focus on it, so a submit doesn't drop
 * the user's place. */
export const buttonVariants = cva(
  `inline-flex shrink-0 items-center justify-center font-medium whitespace-nowrap select-none outline-none
   transition-[transform,background-color,box-shadow,color,opacity] duration-150 ease-out
   active:scale-[0.96] disabled:pointer-events-none disabled:opacity-50 data-disabled:pointer-events-none data-disabled:opacity-50
   focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2 focus-visible:outline-brand
   aria-invalid:shadow-[0_0_0_1px_var(--red)]
   [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4`,
  {
    variants: {
      variant: {
        primary: `bg-ink text-canvas hover:opacity-90 ${filledShadow}`,
        secondary: "bg-surface text-ink shadow-btn hover:bg-inset aria-expanded:bg-hover data-popup-open:bg-hover",
        ghost: "bg-hover-2 text-ink hover:bg-line-strong",
        brand: `bg-brand text-white hover:bg-brand-ink ${filledShadow}`,
        success: `bg-green text-white hover:brightness-95 ${filledShadow}`,
        /* transparent until hovered — for dense toolbars/action rows */
        quiet: "text-ink hover:bg-hover aria-expanded:bg-hover data-popup-open:bg-hover",
        /* shadcn aliases */
        default: `bg-ink text-canvas hover:opacity-90 ${filledShadow}`,
        destructive: `bg-red text-white hover:brightness-95 ${filledShadow}`,
        outline: "bg-surface text-ink shadow-btn hover:bg-inset aria-expanded:bg-hover data-popup-open:bg-hover",
        link: "text-brand-ink underline-offset-4 hover:underline active:scale-100",
      },
      size: {
        /* compact toolbar pill — fixed height, lighter weight */
        xs: "h-7 gap-1 rounded-full px-2.5 text-[12px] leading-none font-normal [&_svg:not([class*='size-'])]:size-3.5",
        /* canonical action pill — 27px tall, roomy sides */
        sm: "h-[27px] gap-1.5 rounded-full px-3 text-[13px] leading-none [&_svg:not([class*='size-'])]:size-3.5",
        md: "gap-2 rounded-full px-4 py-[9px] text-sm leading-none",
        lg: "h-10 gap-2 rounded-full px-5 text-[14.5px] leading-none",
        /* shadcn aliases */
        default: "gap-2 rounded-full px-4 py-[9px] text-sm leading-none",
        icon: "size-8 rounded-control",
        "icon-xs": "size-6 rounded-chip [&_svg:not([class*='size-'])]:size-3.5",
        "icon-sm": "size-7 rounded-control [&_svg:not([class*='size-'])]:size-3.5",
        "icon-lg": "size-9 rounded-control",
      },
    },
    defaultVariants: { variant: "secondary", size: "md" },
  },
);

export type ButtonVariant = NonNullable<VariantProps<typeof buttonVariants>["variant"]>;
export type ButtonSize = NonNullable<VariantProps<typeof buttonVariants>["size"]>;

export type ButtonProps = ButtonPrimitive.Props &
  VariantProps<typeof buttonVariants> & {
    /** shows a spinner and disables the button (focus stays put) */
    loading?: boolean;
  };

function Button({
  className,
  variant,
  size,
  loading = false,
  disabled,
  focusableWhenDisabled,
  children,
  ...props
}: ButtonProps) {
  const iconOnly = size?.startsWith("icon");
  const small = size === "xs" || size === "sm" || size === "icon-xs" || size === "icon-sm";
  return (
    <ButtonPrimitive
      data-slot="button"
      data-variant={variant}
      data-size={size}
      data-loading={loading || undefined}
      aria-busy={loading || undefined}
      disabled={disabled || loading}
      focusableWhenDisabled={loading || focusableWhenDisabled}
      className={cn(buttonVariants({ variant, size }), loading && "disabled:opacity-70 data-disabled:opacity-70", className)}
      {...props}
    >
      {loading && <Spinner className={cn(small && "size-3.5")} />}
      {loading && iconOnly ? null : children}
    </ButtonPrimitive>
  );
}

export { Button };
