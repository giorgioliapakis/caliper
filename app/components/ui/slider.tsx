"use client";

import * as React from "react";
import { Slider as SliderPrimitive } from "@base-ui/react/slider";

import { cn } from "@/lib/utils";

type SliderThumbProps = Omit<SliderPrimitive.Thumb.Props, "index" | "className"> & { className?: string };

/* Thin hover-2 track, ink range, a white thumb with the `shadow-btn` ring
 * that swells slightly while it's being dragged.
 * The accessible name belongs on the thumb's input, so `aria-label` and
 * `aria-labelledby` are forwarded to every thumb (not the root). Ranges can
 * name each thumb with `getAriaLabel`; `thumbProps` reaches the thumbs directly. */
function Slider({
  className,
  defaultValue,
  value,
  min = 0,
  max = 100,
  "aria-label": ariaLabel,
  "aria-labelledby": ariaLabelledBy,
  getAriaLabel,
  getAriaValueText,
  thumbProps,
  ...props
}: SliderPrimitive.Root.Props & {
  /** names each thumb of a range, e.g. `(i) => (i ? "Maximum price" : "Minimum price")` */
  getAriaLabel?: SliderPrimitive.Thumb.Props["getAriaLabel"];
  getAriaValueText?: SliderPrimitive.Thumb.Props["getAriaValueText"];
  /** props for every thumb, or a function of the thumb index */
  thumbProps?: SliderThumbProps | ((index: number) => SliderThumbProps);
}) {
  /* one thumb per value: a number (or nothing) is a single thumb, an array a range */
  const _values = React.useMemo(() => {
    const current = value ?? defaultValue;
    if (Array.isArray(current)) return current;
    return [typeof current === "number" ? current : min];
  }, [value, defaultValue, min]);

  return (
    <SliderPrimitive.Root
      data-slot="slider"
      defaultValue={defaultValue}
      value={value}
      min={min}
      max={max}
      thumbAlignment="edge"
      className={cn("data-[orientation=horizontal]:w-full data-[orientation=vertical]:h-full", className)}
      {...props}
    >
      <SliderPrimitive.Control
        className={`relative flex w-full touch-none items-center select-none data-disabled:cursor-not-allowed data-disabled:opacity-50
          data-[orientation=horizontal]:h-5
          data-[orientation=vertical]:h-full data-[orientation=vertical]:min-h-44 data-[orientation=vertical]:w-5 data-[orientation=vertical]:flex-col`}
      >
        <SliderPrimitive.Track
          data-slot="slider-track"
          className="relative grow overflow-hidden rounded-full bg-hover-2 select-none data-[orientation=horizontal]:h-1 data-[orientation=horizontal]:w-full data-[orientation=vertical]:h-full data-[orientation=vertical]:w-1"
        >
          <SliderPrimitive.Indicator
            data-slot="slider-range"
            className="rounded-full bg-ink select-none data-[orientation=horizontal]:h-full data-[orientation=vertical]:w-full"
          />
        </SliderPrimitive.Track>
        {Array.from({ length: _values.length }, (_, index) => {
          const { className: thumbClassName, ...thumb } =
            (typeof thumbProps === "function" ? thumbProps(index) : thumbProps) ?? {};
          return (
            <SliderPrimitive.Thumb
              data-slot="slider-thumb"
              key={index}
              index={index}
              aria-label={ariaLabel}
              aria-labelledby={ariaLabelledBy}
              getAriaLabel={getAriaLabel}
              /* style-ok-start: the thumb stays a white knob in both themes */
              getAriaValueText={getAriaValueText}
              {...thumb}
              className={cn(
                `block size-4 shrink-0 cursor-grab rounded-full bg-white shadow-btn select-none
              outline-none transition-[scale,box-shadow] duration-150 ease-out-strong
              hover:scale-110 active:scale-[1.2] data-dragging:scale-[1.2] active:cursor-grabbing
              has-[:focus-visible]:shadow-[0_0_0_1px_var(--brand),0_0_0_4px_var(--brand-tint)]
              data-disabled:pointer-events-none`,
                thumbClassName,
              )}
            />
          );
        })}
      </SliderPrimitive.Control>
    </SliderPrimitive.Root>
  );
}

export { Slider };
