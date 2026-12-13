"use client";

import * as React from "react";
import {
  differenceInCalendarDays,
  endOfMonth,
  format as formatDate,
  isSameDay,
  isSameYear,
  startOfDay,
  startOfMonth,
  subDays,
  subMonths,
} from "date-fns";
import type { DateRange, Matcher, PropsBase } from "react-day-picker";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowDown01Icon, Calendar03Icon, Cancel01Icon } from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { glideLayerClass, useMenuGlide } from "@/hooks/use-menu-glide";
import { useIsMobile } from "@/hooks/use-mobile";
import { Button } from "@/components/ui/button";
import { Calendar } from "@/components/ui/calendar";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

/* Date picker — shadcn's "Calendar inside a Popover" pattern packaged as two
 * components. The trigger is one of our field controls (32px, surface,
 * hairline, brand halo on focus); the popup is our Calendar. The range picker
 * adds a preset rail with the gliding highlight and a span summary footer.
 *
 * Hydration: nothing here reads the clock during the server render. "Today"
 * comes from the `today` prop or, on the client, from a synced store whose
 * server snapshot is null, so presets resolve only once the popup can open. */

type DateRangePreset = {
  label: string;
  /** A fixed range, or a function of today (keeps relative presets fresh and SSR-safe). */
  range: DateRange | ((today: Date) => DateRange);
};

const DEFAULT_PRESETS: DateRangePreset[] = [
  { label: "Today", range: (t) => ({ from: t, to: t }) },
  { label: "Yesterday", range: (t) => ({ from: subDays(t, 1), to: subDays(t, 1) }) },
  { label: "Last 7 days", range: (t) => ({ from: subDays(t, 6), to: t }) },
  { label: "Last 30 days", range: (t) => ({ from: subDays(t, 29), to: t }) },
  { label: "This month", range: (t) => ({ from: startOfMonth(t), to: t }) },
  {
    label: "Last month",
    range: (t) => ({ from: startOfMonth(subMonths(t, 1)), to: endOfMonth(subMonths(t, 1)) }),
  },
];

/* ── today, without a hydration mismatch ─────────────────── */

let cachedToday: Date | null = null;
const subscribeNever = () => () => {};
function readToday() {
  const now = new Date();
  if (!cachedToday || !isSameDay(cachedToday, now)) cachedToday = startOfDay(now);
  return cachedToday;
}

function useToday(todayProp?: Date) {
  const clientToday = React.useSyncExternalStore(subscribeNever, readToday, () => null);
  return todayProp ? startOfDay(todayProp) : clientToday;
}

/* ── controlled / uncontrolled ───────────────────────────── */

function useControllable<T>(value: T | undefined, defaultValue: T | undefined, onChange?: (next: T) => void) {
  const [inner, setInner] = React.useState(defaultValue);
  const controlled = value !== undefined;
  const current = controlled ? value : inner;
  const set = React.useCallback(
    (next: T) => {
      if (!controlled) setInner(next);
      onChange?.(next);
    },
    [controlled, onChange],
  );
  return [current, set] as const;
}

/* ── formatting ──────────────────────────────────────────── */

type Formatting = {
  /** date-fns format string for each date shown in the trigger. */
  formatStr?: string;
  /** Or a formatter for each date shown in the trigger (wins over `formatStr`). */
  format?: (date: Date) => string;
};

function formatOne(date: Date, { formatStr, format }: Formatting, fallback = "MMM d, yyyy") {
  if (format) return format(date);
  return formatDate(date, formatStr ?? fallback);
}

function formatRange(range: DateRange | undefined, opts: Formatting) {
  if (!range?.from) return null;
  if (!range.to) return `${formatOne(range.from, opts)} –`;
  if (opts.format || opts.formatStr) return `${formatOne(range.from, opts)} – ${formatOne(range.to, opts)}`;
  if (isSameDay(range.from, range.to)) return formatDate(range.from, "MMM d, yyyy");
  /* drop the repeated year: "Sep 1 – Sep 14, 2026" */
  const head = isSameYear(range.from, range.to) ? "MMM d" : "MMM d, yyyy";
  return `${formatDate(range.from, head)} – ${formatDate(range.to, "MMM d, yyyy")}`;
}

function spanSummary(range: DateRange | undefined) {
  if (!range?.from) return "Pick a start date";
  if (!range.to) return `${formatDate(range.from, "MMM d")} – pick an end date`;
  const days = differenceInCalendarDays(range.to, range.from) + 1;
  const span = isSameDay(range.from, range.to)
    ? formatDate(range.from, "MMM d")
    : `${formatDate(range.from, "MMM d")} – ${formatDate(range.to, "MMM d")}`;
  return `${span} · ${days} ${days === 1 ? "day" : "days"}`;
}

const sameRange = (a?: DateRange, b?: DateRange) =>
  !!a?.from && !!a.to && !!b?.from && !!b.to && isSameDay(a.from, b.from) && isSameDay(a.to, b.to);

/* the calendar opens so the range's last month is the rightmost one */
function monthFor(anchor: Date, months: number) {
  return subMonths(startOfMonth(anchor), months - 1);
}

/* ── the trigger: a field control, plus an optional quiet clear ── */

type TriggerProps = Omit<React.ComponentProps<"button">, "value" | "defaultValue" | "onChange" | "children"> & {
  label: string | null;
  placeholder: string;
  showClear: boolean;
  onClear: () => void;
  disabled?: boolean;
};

function DatePickerField({
  label,
  placeholder,
  showClear,
  onClear,
  disabled,
  className,
  style,
  ...props
}: TriggerProps) {
  return (
    <div
      data-slot="date-picker"
      data-disabled={disabled || undefined}
      className={cn("group/date-picker relative inline-flex w-fit min-w-44", className)}
      style={style}
    >
      <PopoverTrigger
        data-slot="date-picker-trigger"
        data-placeholder={label ? undefined : ""}
        disabled={disabled}
        className={cn(
          `flex h-8 w-full min-w-0 items-center gap-2 rounded-control bg-surface pr-2 pl-2.5 text-left text-[13px] whitespace-nowrap text-ink
           shadow-btn outline-none select-none transition-[box-shadow,background-color] duration-150 ease-out
           hover:bg-inset data-popup-open:bg-inset
           focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]
           aria-invalid:shadow-[0_0_0_1px_var(--red),0_0_0_3px_var(--red-tint)]
           disabled:cursor-not-allowed disabled:opacity-50 data-disabled:cursor-not-allowed data-disabled:opacity-50`,
          showClear && "pr-8",
        )}
        {...props}
      >
        <HugeiconsIcon
          icon={Calendar03Icon}
          size={14}
          strokeWidth={2}
          className="pointer-events-none size-3.5 shrink-0 text-ink-3"
        />
        <span
          data-slot="date-picker-value"
          className={cn("flex-1 truncate tabular-nums", !label && "text-ink-3")}
        >
          {label ?? placeholder}
        </span>
        {!showClear && (
          <HugeiconsIcon
            icon={ArrowDown01Icon}
            size={14}
            strokeWidth={2}
            className="pointer-events-none size-3.5 shrink-0 text-ink-3 transition-transform duration-200 ease-out-strong in-data-popup-open:rotate-180"
          />
        )}
      </PopoverTrigger>
      {showClear && (
        <button
          type="button"
          data-slot="date-picker-clear"
          aria-label="Clear date"
          disabled={disabled}
          onClick={onClear}
          className="absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 animate-pop-in items-center justify-center rounded-chip text-ink-3 outline-none transition-[color,background-color] duration-150 hover:bg-hover hover:text-ink focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)] active:scale-[0.94] disabled:pointer-events-none"
        >
          <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2} className="size-3" />
        </button>
      )}
    </div>
  );
}

/* ── shared props ────────────────────────────────────────── */

type SharedProps = Formatting &
  Omit<React.ComponentProps<"button">, "value" | "defaultValue" | "onChange" | "children" | "disabled"> & {
    placeholder?: string;
    disabled?: boolean;
    /** Show a quiet × that clears the value. */
    clearable?: boolean;
    /** Popup alignment against the trigger. */
    align?: "start" | "center" | "end";
    open?: boolean;
    onOpenChange?: (open: boolean) => void;
    /** Pin "today" (tests, SSR, time zones). Defaults to the client's today after hydration. */
    today?: Date;
    /** Days that can't be picked, as a react-day-picker matcher. */
    disabledDates?: Matcher | Matcher[];
    /** Extra props for the Calendar (e.g. `startMonth`, `endMonth`, `weekStartsOn`, `locale`). */
    calendarProps?: Partial<PropsBase>;
    /** Class for the popup. */
    contentClassName?: string;
  };

/* ── DatePicker (single) ─────────────────────────────────── */

type DatePickerProps = SharedProps & {
  value?: Date | null;
  defaultValue?: Date | null;
  onValueChange?: (date: Date | null) => void;
};

function DatePicker({
  value: valueProp,
  defaultValue = null,
  onValueChange,
  placeholder = "Pick a date",
  disabled,
  clearable,
  align = "start",
  open: openProp,
  onOpenChange,
  today: todayProp,
  disabledDates,
  calendarProps,
  contentClassName,
  formatStr,
  format,
  ...props
}: DatePickerProps) {
  const [value, setValue] = useControllable<Date | null>(valueProp, defaultValue, onValueChange);
  const [open, setOpen] = useControllable<boolean>(openProp, false, onOpenChange);
  const today = useToday(todayProp);

  return (
    <Popover open={open} onOpenChange={(next) => setOpen(next)}>
      <DatePickerField
        label={value ? formatOne(value, { formatStr, format }) : null}
        placeholder={placeholder}
        showClear={!!clearable && !!value}
        onClear={() => setValue(null)}
        disabled={disabled}
        {...props}
      />
      <PopoverContent align={align} className={cn("w-auto p-0", contentClassName)}>
        <Calendar
          {...calendarProps}
          mode="single"
          required
          selected={value ?? undefined}
          defaultMonth={value ?? today ?? undefined}
          today={today ?? undefined}
          disabled={disabledDates}
          onSelect={(date) => {
            setValue(date);
            setOpen(false);
          }}
        />
      </PopoverContent>
    </Popover>
  );
}

/* ── DateRangePicker ─────────────────────────────────────── */

type DateRangePickerProps = SharedProps & {
  value?: DateRange | null;
  defaultValue?: DateRange | null;
  onValueChange?: (range: DateRange | null) => void;
  /** Quick ranges in a left rail. Pass `[]` to hide the rail. */
  presets?: DateRangePreset[];
  /** Stage changes behind Cancel / Apply instead of committing on selection. */
  requireApply?: boolean;
  /** Months shown side by side on desktop (mobile always shows one). */
  numberOfMonths?: number;
};

function DateRangePicker({
  value: valueProp,
  defaultValue = null,
  onValueChange,
  placeholder = "Pick a range",
  disabled,
  clearable,
  align = "start",
  open: openProp,
  onOpenChange,
  today: todayProp,
  disabledDates,
  calendarProps,
  contentClassName,
  presets = DEFAULT_PRESETS,
  requireApply,
  numberOfMonths = 2,
  formatStr,
  format,
  className,
  ...props
}: DateRangePickerProps) {
  const [value, setValue] = useControllable<DateRange | null>(valueProp, defaultValue, onValueChange);
  const [open, setOpenState] = useControllable<boolean>(openProp, false, onOpenChange);
  const today = useToday(todayProp);
  const isMobile = useIsMobile();
  const months = isMobile ? 1 : numberOfMonths;

  const [draft, setDraft] = React.useState<DateRange | undefined>(value ?? undefined);
  const [month, setMonth] = React.useState<Date | undefined>(undefined);

  const resolved = React.useMemo(
    () =>
      today
        ? presets.map((p) => ({ label: p.label, range: typeof p.range === "function" ? p.range(today) : p.range }))
        : [],
    [presets, today],
  );

  /* the draft and the visible month reset every time the popup opens */
  const setOpen = (next: boolean) => {
    if (next) {
      setDraft(value ?? undefined);
      const anchor = value?.to ?? value?.from ?? today;
      setMonth(anchor ? monthFor(anchor, months) : undefined);
    }
    setOpenState(next);
  };

  const commit = (range: DateRange | undefined) => {
    setValue(range?.from ? range : null);
    setOpenState(false);
  };

  const pick = (range: DateRange | undefined) => {
    setDraft(range);
    if (!requireApply && range?.from && range.to) commit(range);
  };

  const pickPreset = (range: DateRange) => {
    if (range.to) setMonth(monthFor(range.to, months));
    pick(range);
  };

  return (
    <Popover open={open} onOpenChange={(next) => setOpen(next)}>
      <DatePickerField
        label={formatRange(value ?? undefined, { formatStr, format })}
        placeholder={placeholder}
        showClear={!!clearable && !!value?.from}
        onClear={() => setValue(null)}
        disabled={disabled}
        className={cn("min-w-60", className)}
        {...props}
      />
      <PopoverContent
        align={align}
        data-slot="date-range-picker-content"
        className={cn("w-auto max-w-[calc(100vw-1rem)] overflow-hidden p-0", contentClassName)}
      >
        <div className="flex flex-col md:flex-row">
          {resolved.length > 0 && (
            <DateRangePresets
              presets={resolved}
              active={draft}
              onPick={pickPreset}
              className="border-b border-line md:border-r md:border-b-0"
            />
          )}
          <Calendar
            {...calendarProps}
            mode="range"
            resetOnSelect
            numberOfMonths={months}
            showOutsideDays={months === 1}
            selected={draft}
            month={month}
            onMonthChange={setMonth}
            today={today ?? undefined}
            disabled={disabledDates}
            onSelect={(range) => pick(range)}
            className={cn("mx-auto", calendarProps?.className)}
          />
        </div>
        <div
          data-slot="date-range-picker-footer"
          className="flex min-h-12 items-center justify-between gap-3 border-t border-line primitive-card-footer pl-4!"
        >
          <span
            aria-live="polite"
            className={cn(
              "truncate text-[12.5px] tabular-nums",
              draft?.from && draft.to ? "text-ink-2" : "text-ink-3",
            )}
          >
            {spanSummary(draft)}
          </span>
          {requireApply && (
            <div className="flex shrink-0 items-center gap-1.5">
              <Button variant="quiet" size="sm" onClick={() => setOpenState(false)}>
                Cancel
              </Button>
              <Button variant="primary" size="sm" disabled={!draft?.from || !draft.to} onClick={() => commit(draft)}>
                Apply
              </Button>
            </div>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

/* ── the preset rail: a flat highlight glides on hover/focus, the preset
 *    that matches the current selection is raised ─────────── */

const findPreset = (root: HTMLElement) =>
  root.querySelector<HTMLElement>("[data-slot=date-picker-preset][data-highlighted]");

function DateRangePresets({
  presets,
  active,
  onPick,
  className,
}: {
  presets: { label: string; range: DateRange }[];
  active: DateRange | undefined;
  onPick: (range: DateRange) => void;
  className?: string;
}) {
  const glideRef = useMenuGlide(undefined, findPreset);
  const [highlighted, setHighlighted] = React.useState<number | null>(null);

  return (
    <div
      ref={glideRef}
      role="group"
      aria-label="Quick ranges"
      data-slot="date-picker-presets"
      onPointerLeave={() => setHighlighted(null)}
      className={cn(
        "no-scrollbar relative flex shrink-0 gap-1 overflow-x-auto p-2 md:w-36 md:flex-col md:overflow-visible",
        className,
      )}
    >
      <span aria-hidden data-glide-layer className={glideLayerClass} />
      {presets.map((preset, i) => {
        const isActive = sameRange(preset.range, active);
        return (
          <button
            key={preset.label}
            type="button"
            data-slot="date-picker-preset"
            data-active={isActive || undefined}
            data-highlighted={highlighted === i ? "" : undefined}
            aria-pressed={isActive}
            onPointerEnter={() => setHighlighted(i)}
            onFocus={(e) => e.currentTarget.matches(":focus-visible") && setHighlighted(i)}
            onBlur={() => setHighlighted((h) => (h === i ? null : h))}
            onClick={() => onPick(preset.range)}
            className={cn(
              `relative flex h-8 shrink-0 items-center rounded-chip px-2 text-left text-[13px] whitespace-nowrap text-ink-2
               outline-none select-none transition-[color,background-color,box-shadow] duration-150
               hover:text-ink focus-visible:text-ink active:scale-[0.97]
               data-active:bg-surface data-active:text-ink data-active:shadow-btn`,
            )}
          >
            {preset.label}
          </button>
        );
      })}
    </div>
  );
}

export { DatePicker, DateRangePicker, DEFAULT_PRESETS as dateRangePresets };
export type { DatePickerProps, DateRangePickerProps, DateRangePreset };
