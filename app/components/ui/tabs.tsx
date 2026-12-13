"use client";

import { Tabs as TabsPrimitive } from "@base-ui/react/tabs";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

/* Tabs — shadcn's API (Tabs, TabsList, TabsTrigger, TabsContent,
 * tabsListVariants) on Base UI, in Beautiful UI's language.
 *
 * `default` is a segmented control: a field-colored pill track with ONE raised
 * thumb that glides to the active trigger. `line` is an underline that slides.
 * Both are Base UI's Tabs.Indicator, positioned from the
 * --active-tab-left/top/width/height vars it measures. The indicator stays
 * hidden until it has been measured, so it appears in place on first paint and
 * only glides (220ms ease-out-strong) once it is on screen. */

function Tabs({ className, orientation = "horizontal", ...props }: TabsPrimitive.Root.Props) {
  return (
    <TabsPrimitive.Root
      data-slot="tabs"
      data-orientation={orientation}
      orientation={orientation}
      className={cn("group/tabs flex gap-3 data-[orientation=horizontal]:flex-col", className)}
      {...props}
    />
  );
}

const tabsListVariants = cva(
  `group/tabs-list relative isolate inline-flex w-fit items-center justify-center text-ink-2
   group-data-[orientation=vertical]/tabs:h-fit group-data-[orientation=vertical]/tabs:flex-col
   group-data-[orientation=vertical]/tabs:items-stretch`,
  {
    variants: {
      variant: {
        default: `rounded-full bg-field p-0.5 group-data-[orientation=horizontal]/tabs:h-8
          group-data-[orientation=vertical]/tabs:rounded-card`,
        line: `gap-1 bg-transparent group-data-[orientation=horizontal]/tabs:h-9
          group-data-[orientation=horizontal]/tabs:shadow-[inset_0_-1px_0_var(--line)]
          group-data-[orientation=vertical]/tabs:shadow-[inset_-1px_0_0_var(--line)]`,
      },
    },
    defaultVariants: { variant: "default" },
  },
);

const indicatorVariants = cva(
  `pointer-events-none absolute -z-10 rounded-full
   transition-[translate,width,height] duration-220 ease-out-strong`,
  {
    variants: {
      variant: {
        // raised thumb covering the active trigger
        default: `top-0 left-0 h-(--active-tab-height) w-(--active-tab-width)
          translate-x-(--active-tab-left) translate-y-(--active-tab-top)
          bg-surface shadow-btn dark:bg-hover-2 group-data-[orientation=vertical]/tabs:rounded-control`,
        // underline on the list's edge: bottom when horizontal, right when vertical
        line: `bg-ink
          group-data-[orientation=horizontal]/tabs:bottom-0 group-data-[orientation=horizontal]/tabs:left-0
          group-data-[orientation=horizontal]/tabs:h-0.5 group-data-[orientation=horizontal]/tabs:w-(--active-tab-width)
          group-data-[orientation=horizontal]/tabs:translate-x-(--active-tab-left)
          group-data-[orientation=vertical]/tabs:top-0 group-data-[orientation=vertical]/tabs:right-0
          group-data-[orientation=vertical]/tabs:w-0.5 group-data-[orientation=vertical]/tabs:h-(--active-tab-height)
          group-data-[orientation=vertical]/tabs:translate-y-(--active-tab-top)`,
      },
    },
    defaultVariants: { variant: "default" },
  },
);

function TabsList({
  className,
  variant = "default",
  children,
  ...props
}: TabsPrimitive.List.Props & VariantProps<typeof tabsListVariants>) {
  return (
    <TabsPrimitive.List
      data-slot="tabs-list"
      data-variant={variant}
      className={cn(tabsListVariants({ variant }), className)}
      {...props}
    >
      <TabsPrimitive.Indicator
        aria-hidden
        data-slot="tabs-indicator"
        className={indicatorVariants({ variant })}
      />
      {children}
    </TabsPrimitive.List>
  );
}

function TabsTrigger({ className, ...props }: TabsPrimitive.Tab.Props) {
  return (
    <TabsPrimitive.Tab
      data-slot="tabs-trigger"
      className={cn(
        `relative inline-flex flex-1 items-center justify-center gap-1.5 text-[13px] font-medium whitespace-nowrap
         text-ink-2 outline-none select-none transition-[color,box-shadow,transform] duration-150 ease-out
         hover:text-ink data-active:text-ink disabled:pointer-events-none disabled:opacity-50
         data-disabled:pointer-events-none data-disabled:opacity-50
         focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5
         [&_svg]:text-ink-3 hover:[&_svg]:text-ink-2 data-active:[&_svg]:text-ink`,
        // default: pill segments
        `group-data-[variant=default]/tabs-list:h-7 group-data-[variant=default]/tabs-list:rounded-full
         group-data-[variant=default]/tabs-list:px-3 group-data-[variant=default]/tabs-list:active:scale-[0.97]`,
        `group-data-[orientation=vertical]/tabs:w-full group-data-[orientation=vertical]/tabs:justify-start
         group-data-[orientation=vertical]/tabs:group-data-[variant=default]/tabs-list:rounded-control`,
        // line: text tabs sitting on the hairline
        `group-data-[variant=line]/tabs-list:h-full group-data-[variant=line]/tabs-list:rounded-chip
         group-data-[variant=line]/tabs-list:px-2
         group-data-[orientation=vertical]/tabs:group-data-[variant=line]/tabs-list:h-8
         group-data-[orientation=vertical]/tabs:group-data-[variant=line]/tabs-list:pr-4`,
        className,
      )}
      {...props}
    />
  );
}

function TabsContent({ className, ...props }: TabsPrimitive.Panel.Props) {
  return (
    <TabsPrimitive.Panel
      data-slot="tabs-content"
      className={cn(
        "flex-1 text-[13px] text-ink outline-none animate-fade-in",
        "focus-visible:rounded-card focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
        className,
      )}
      {...props}
    />
  );
}

export { Tabs, TabsList, TabsTrigger, TabsContent, tabsListVariants };
