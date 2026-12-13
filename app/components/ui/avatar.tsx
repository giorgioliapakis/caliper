"use client";

import * as React from "react";
import { Avatar as AvatarPrimitive } from "@base-ui/react/avatar";

import { cn } from "@/lib/utils";

/* Round avatar. The fallback is Beautiful UI's Monogram (see EntityChip): a
 * colored disc with a white initial. Pass `color` to AvatarFallback (any CSS
 * color) or let it derive a stable hue from its text. */
/* style-ok-start: avatar initials scale with the avatar (9–16px) and sit white on identity colours */
function Avatar({
  className,
  size = "default",
  ...props
}: AvatarPrimitive.Root.Props & {
  size?: "default" | "sm" | "lg" | "xs" | "xl";
}) {
  return (
    <AvatarPrimitive.Root
      data-slot="avatar"
      data-size={size}
      className={cn(
        `group/avatar relative flex size-8 shrink-0 rounded-full select-none
         data-[size=xs]:size-5 data-[size=sm]:size-6 data-[size=lg]:size-10 data-[size=xl]:size-12`,
        className,
      )}
      {...props}
    />
  );
}

function AvatarImage({ className, ...props }: AvatarPrimitive.Image.Props) {
  return (
    <AvatarPrimitive.Image
      data-slot="avatar-image"
      className={cn("aspect-square size-full rounded-full object-cover", className)}
      {...props}
    />
  );
}

/* Warm-to-cool monogram hues, picked so white text stays legible in both themes. */
const MONOGRAM_COLORS = [
  "#e08a3c", // Monogram default (apricot)
  "#6b7cff", // periwinkle
  "#25a878", // mint
  "#d9608a", // raspberry
  "#16a6c7", // lagoon
  "#9b6bdf", // ube
  "#c9962b", // honeycomb
  "#e0664a", // blood orange
];

function monogramColor(seed: string) {
  let h = 0;
  for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) | 0;
  return MONOGRAM_COLORS[Math.abs(h) % MONOGRAM_COLORS.length];
}

function AvatarFallback({
  className,
  color,
  style,
  children,
  ...props
}: AvatarPrimitive.Fallback.Props & { color?: string }) {
  const seed = typeof children === "string" ? children : "";
  return (
    <AvatarPrimitive.Fallback
      data-slot="avatar-fallback"
      className={cn(
        `flex size-full items-center justify-center rounded-full text-[11.5px] leading-none font-semibold text-white
         group-data-[size=xs]/avatar:text-[9px] group-data-[size=sm]/avatar:text-[10px]
         group-data-[size=lg]/avatar:text-[14px] group-data-[size=xl]/avatar:text-[16px]`,
        className,
      )}
      style={(state) => ({
        background: color ?? monogramColor(seed),
        ...(typeof style === "function" ? style(state) : style),
      })}
      {...props}
    >
      {children}
    </AvatarPrimitive.Fallback>
  );
}

function AvatarBadge({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="avatar-badge"
      className={cn(
        "absolute right-0 bottom-0 z-10 inline-flex items-center justify-center rounded-full bg-green text-white ring-2 ring-surface select-none",
        "group-data-[size=xs]/avatar:size-1.5 group-data-[size=xs]/avatar:[&>svg]:hidden",
        "group-data-[size=sm]/avatar:size-2 group-data-[size=sm]/avatar:[&>svg]:hidden",
        "group-data-[size=default]/avatar:size-2.5 group-data-[size=default]/avatar:[&>svg]:size-2",
        "group-data-[size=lg]/avatar:size-3 group-data-[size=lg]/avatar:[&>svg]:size-2",
        "group-data-[size=xl]/avatar:size-3.5 group-data-[size=xl]/avatar:[&>svg]:size-2.5",
        className,
      )}
      {...props}
    />
  );
}

/* Overlapping stack. Each avatar gets a surface-colored ring so the discs
 * read as cut-outs; hovering one lifts it slightly above its neighbours. */
function AvatarGroup({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="avatar-group"
      className={cn(
        `group/avatar-group flex -space-x-2 has-data-[size=sm]:-space-x-1.5 has-data-[size=xs]:-space-x-1
         *:data-[slot=avatar]:ring-2 *:data-[slot=avatar]:ring-surface
         *:data-[slot=avatar]:transition-transform *:data-[slot=avatar]:duration-200 *:data-[slot=avatar]:ease-out-strong
         [@media(hover:hover)]:*:data-[slot=avatar]:hover:z-10 [@media(hover:hover)]:*:data-[slot=avatar]:hover:-translate-y-0.5`,
        className,
      )}
      {...props}
    />
  );
}

function AvatarGroupCount({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="avatar-group-count"
      className={cn(
        `relative flex size-8 shrink-0 items-center justify-center rounded-full bg-inset text-[11.5px] font-medium
         text-ink-2 tabular-nums ring-2 ring-surface
         group-has-data-[size=xs]/avatar-group:size-5 group-has-data-[size=xs]/avatar-group:text-[9px]
         group-has-data-[size=sm]/avatar-group:size-6 group-has-data-[size=sm]/avatar-group:text-[10px]
         group-has-data-[size=lg]/avatar-group:size-10 group-has-data-[size=lg]/avatar-group:text-[13px]
         group-has-data-[size=xl]/avatar-group:size-12 group-has-data-[size=xl]/avatar-group:text-[14px]
         [&>svg]:size-4 group-has-data-[size=lg]/avatar-group:[&>svg]:size-5 group-has-data-[size=sm]/avatar-group:[&>svg]:size-3`,
        className,
      )}
      {...props}
    />
  );
}

/* style-ok-end */

export { Avatar, AvatarImage, AvatarFallback, AvatarBadge, AvatarGroup, AvatarGroupCount };
