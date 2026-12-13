"use client";

import * as React from "react";
import { DayPicker, getDefaultClassNames, type DayButton, type Locale } from "react-day-picker";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon, ArrowLeft01Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Button, buttonVariants } from "@/components/ui/button";

/* Calendar — shadcn's wrapper (Calendar, CalendarDayButton, `buttonVariant`,
 * captionLayout) adapted to react-day-picker v10 and restyled compact:
 * 32px day cells, ink selections, a soft hover-2 band for ranges, and a small
 * brand dot under today. */

function Calendar({
  className,
  classNames,
  showOutsideDays = true,
  captionLayout = "label",
  buttonVariant = "quiet",
  locale,
  formatters,
  components,
  ...props
}: React.ComponentProps<typeof DayPicker> & {
  buttonVariant?: React.ComponentProps<typeof Button>["variant"];
}) {
  const defaultClassNames = getDefaultClassNames();

  return (
    <DayPicker
      showOutsideDays={showOutsideDays}
      className={cn(
        "group/calendar bg-surface p-2.5 text-[13px] text-ink [--cell-size:--spacing(8)]",
        "[[data-slot=card-content]_&]:bg-transparent [[data-slot=popover-content]_&]:bg-transparent",
        String.raw`rtl:**:[.rdp-button\_next>svg]:rotate-180`,
        String.raw`rtl:**:[.rdp-button\_previous>svg]:rotate-180`,
        className,
      )}
      captionLayout={captionLayout}
      locale={locale}
      formatters={{
        formatMonthDropdown: (date) => date.toLocaleString(locale?.code ?? "en-US", { month: "short" }),
        ...formatters,
      }}
      classNames={{
        root: cn("w-fit", defaultClassNames.root),
        months: cn("relative flex flex-col gap-4 md:flex-row", defaultClassNames.months),
        month: cn("flex w-full flex-col gap-2", defaultClassNames.month),
        nav: cn("absolute inset-x-0 top-0 flex w-full items-center justify-between gap-1", defaultClassNames.nav),
        button_previous: cn(
          buttonVariants({ variant: buttonVariant, size: "icon-sm" }),
          "size-(--cell-size) rounded-full p-0 text-ink-2 select-none hover:text-ink aria-disabled:opacity-40",
          defaultClassNames.button_previous,
        ),
        button_next: cn(
          buttonVariants({ variant: buttonVariant, size: "icon-sm" }),
          "size-(--cell-size) rounded-full p-0 text-ink-2 select-none hover:text-ink aria-disabled:opacity-40",
          defaultClassNames.button_next,
        ),
        month_caption: cn(
          "flex h-(--cell-size) w-full items-center justify-center px-(--cell-size)",
          defaultClassNames.month_caption,
        ),
        dropdowns: cn(
          "flex h-(--cell-size) w-full items-center justify-center gap-1.5 text-[13px] font-medium",
          defaultClassNames.dropdowns,
        ),
        dropdown_root: cn(
          "relative rounded-control bg-surface shadow-btn transition-shadow duration-150",
          "has-focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
          defaultClassNames.dropdown_root,
        ),
        dropdown: cn("absolute inset-0 cursor-pointer bg-surface opacity-0", defaultClassNames.dropdown),
        caption_label: cn(
          "font-medium tracking-[-0.01em] select-none",
          captionLayout === "label"
            ? "text-[13px]"
            : "flex h-7 items-center gap-1 rounded-control pr-1.5 pl-2.5 text-[13px] [&>svg]:size-3 [&>svg]:text-ink-3",
          defaultClassNames.caption_label,
        ),
        month_grid: cn("w-full border-collapse", defaultClassNames.month_grid),
        weekdays: cn("flex", defaultClassNames.weekdays),
        weekday: cn(
          "flex h-7 flex-1 items-center justify-center text-[11px] font-medium text-ink-3 select-none",
          defaultClassNames.weekday,
        ),
        week: cn("mt-0.5 flex w-full", defaultClassNames.week),
        week_number_header: cn("w-(--cell-size) select-none", defaultClassNames.week_number_header),
        week_number: cn("text-[11px] text-ink-3 tabular-nums select-none", defaultClassNames.week_number),
        day: cn(
          "group/day relative aspect-square h-full w-full p-0 text-center select-none",
          "[&:last-child[data-selected=true]_button]:rounded-r-control",
          props.showWeekNumber
            ? "[&:nth-child(2)[data-selected=true]_button]:rounded-l-control"
            : "[&:first-child[data-selected=true]_button]:rounded-l-control",
          defaultClassNames.day,
        ),
        // the band behind a range: start/end cells carry the rounded caps
        range_start: cn("rounded-l-control bg-hover-2", defaultClassNames.range_start),
        range_middle: cn("rounded-none", defaultClassNames.range_middle),
        range_end: cn("rounded-r-control bg-hover-2", defaultClassNames.range_end),
        today: cn("", defaultClassNames.today),
        outside: cn("text-ink-3 aria-selected:text-ink-3", defaultClassNames.outside),
        disabled: cn("text-ink-3 opacity-50", defaultClassNames.disabled),
        hidden: cn("invisible", defaultClassNames.hidden),
        ...classNames,
      }}
      components={{
        Root: ({ className, rootRef, ...props }) => {
          return <div data-slot="calendar" ref={rootRef} className={cn(className)} {...props} />;
        },
        Chevron: ({ className, orientation, ...props }) => {
          const icon =
            orientation === "left" ? ArrowLeft01Icon : orientation === "right" ? ArrowRight01Icon : ArrowDown01Icon;
          return (
            <HugeiconsIcon
              {...props}
              icon={icon}
              size={orientation === "left" || orientation === "right" ? 15 : 12}
              strokeWidth={2}
              className={cn(className)}
            />
          );
        },
        DayButton: (props) => <CalendarDayButton locale={locale} {...props} />,
        WeekNumber: ({ children, ...props }) => {
          return (
            <th {...props}>
              <div className="flex size-(--cell-size) items-center justify-center text-center">{children}</div>
            </th>
          );
        },
        ...components,
      }}
      {...props}
    />
  );
}

function CalendarDayButton({
  className,
  day,
  modifiers,
  locale,
  ...props
}: React.ComponentProps<typeof DayButton> & { locale?: Partial<Locale> }) {
  const defaultClassNames = getDefaultClassNames();

  const ref = React.useRef<HTMLButtonElement>(null);
  React.useEffect(() => {
    if (modifiers.focused) ref.current?.focus();
  }, [modifiers.focused]);

  const selectedSingle =
    modifiers.selected && !modifiers.range_start && !modifiers.range_end && !modifiers.range_middle;

  return (
    <Button
      ref={ref}
      variant="quiet"
      size="icon"
      // pinned fallback: the runtime default differs between server and browser,
      // which would break hydration
      data-day={day.date.toLocaleDateString(locale?.code ?? "en-US")}
      data-today={modifiers.today || undefined}
      data-selected-single={selectedSingle}
      data-range-start={modifiers.range_start}
      data-range-end={modifiers.range_end}
      data-range-middle={modifiers.range_middle}
      className={cn(
        // base cell
        `relative flex aspect-square size-auto w-full min-w-(--cell-size) flex-col gap-1 rounded-control
         text-[13px] leading-none font-normal text-inherit tabular-nums hover:bg-hover active:scale-[0.94]`,
        // keyboard focus
        `group-data-[focused=true]/day:relative group-data-[focused=true]/day:z-10
         group-data-[focused=true]/day:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
         focus-visible:outline-none`,
        // today: a small brand dot under the number
        `data-[today=true]:font-medium data-[today=true]:after:absolute data-[today=true]:after:bottom-1
         data-[today=true]:after:left-1/2 data-[today=true]:after:size-1 data-[today=true]:after:-translate-x-1/2
         data-[today=true]:after:rounded-full data-[today=true]:after:bg-brand`,
        // single selection and range caps: ink
        `data-[selected-single=true]:bg-ink data-[selected-single=true]:font-medium data-[selected-single=true]:text-canvas
         data-[today=true]:data-[selected-single=true]:after:bg-canvas
         data-[range-start=true]:bg-ink data-[range-start=true]:font-medium data-[range-start=true]:text-canvas
         data-[today=true]:data-[range-start=true]:after:bg-canvas
         data-[range-end=true]:bg-ink data-[range-end=true]:font-medium data-[range-end=true]:text-canvas
         data-[today=true]:data-[range-end=true]:after:bg-canvas
         data-[selected-single=true]:hover:bg-ink data-[range-start=true]:hover:bg-ink data-[range-end=true]:hover:bg-ink`,
        // range middle: the soft band
        `data-[range-middle=true]:rounded-none data-[range-middle=true]:bg-hover-2 data-[range-middle=true]:text-ink
         data-[range-middle=true]:hover:bg-line-strong`,
        "[&>span]:text-[11px] [&>span]:opacity-70",
        defaultClassNames.day,
        className,
      )}
      {...props}
    />
  );
}

export { Calendar, CalendarDayButton };
