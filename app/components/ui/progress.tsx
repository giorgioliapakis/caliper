"use client";

import * as React from "react";
import { Progress as ProgressPrimitive } from "@base-ui/react/progress";

import { cn } from "@/lib/utils";

type ProgressTone = "ink" | "brand" | "green" | "orange" | "red";

/* A thin track with an ink bar that eases (never jumps) to its value. With no
 * value (or `null`) it goes indeterminate: a soft band sweeps along the track.
 * Children (ProgressLabel / ProgressValue) sit above the track, like shadcn's. */
function Progress({
  className,
  children,
  value = null,
  tone = "ink",
  style,
  ...props
}: Omit<ProgressPrimitive.Root.Props, "value"> & {
  value?: number | null;
  tone?: ProgressTone;
}) {
  return (
    <ProgressPrimitive.Root
      value={value}
      data-slot="progress"
      data-tone={tone}
      className={cn("flex w-full flex-wrap gap-x-3 gap-y-2", className)}
      style={
        typeof style === "function"
          ? (state) => ({ "--progress-tone": `var(--${tone})`, ...style(state) }) as React.CSSProperties
          : ({ "--progress-tone": `var(--${tone})`, ...style } as React.CSSProperties)
      }
      {...props}
    >
      {children}
      <ProgressTrack>
        <ProgressIndicator />
      </ProgressTrack>
    </ProgressPrimitive.Root>
  );
}

function ProgressTrack({ className, ...props }: ProgressPrimitive.Track.Props) {
  return (
    <ProgressPrimitive.Track
      data-slot="progress-track"
      className={cn("relative flex h-1.5 w-full items-center overflow-hidden rounded-full bg-hover-2", className)}
      {...props}
    />
  );
}

/* Base UI sizes the bar with an inline width; it eases there over 500ms. The
 * indeterminate band is a tone-colored gradient panned by `shimmer-text`. */
function ProgressIndicator({ className, ...props }: ProgressPrimitive.Indicator.Props) {
  return (
    <ProgressPrimitive.Indicator
      data-slot="progress-indicator"
      className={cn(
        `h-full rounded-full bg-[color:var(--progress-tone,var(--ink))]
         transition-[width] duration-500 ease-out-strong
         data-indeterminate:w-full data-indeterminate:bg-transparent
         data-indeterminate:bg-[image:linear-gradient(90deg,transparent_25%,var(--progress-tone,var(--ink))_50%,transparent_75%)]
         data-indeterminate:bg-[length:200%_100%]
         data-indeterminate:animate-[shimmer-text_1.4s_var(--ease-in-out-strong)_infinite]`,
        className,
      )}
      {...props}
    />
  );
}

function ProgressLabel({ className, ...props }: ProgressPrimitive.Label.Props) {
  return (
    <ProgressPrimitive.Label
      data-slot="progress-label"
      className={cn("text-[13px] font-medium text-ink", className)}
      {...props}
    />
  );
}

function ProgressValue({ className, ...props }: ProgressPrimitive.Value.Props) {
  return (
    <ProgressPrimitive.Value
      data-slot="progress-value"
      className={cn("ml-auto font-mono text-[12px] text-ink-2 tabular-nums", className)}
      {...props}
    />
  );
}

export { Progress, ProgressTrack, ProgressIndicator, ProgressLabel, ProgressValue };
export type { ProgressTone };
