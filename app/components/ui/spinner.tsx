import * as React from "react";

import { cn } from "@/lib/utils";

/* ─────────────────────────────────────────────────────────
 * SPINNER
 *   ring   — a thin arc on a faint track (default)
 *   pixel  — LoadingState's 3×3 grid: a chevron wavefront driving right
 *   dots   — the same wavefront on round cells
 *   orbit  — a comet lapping the grid perimeter
 * All variants draw in currentColor and size with `size-*`.
 * ───────────────────────────────────────────────────────── */

type SpinnerVariant = "ring" | "pixel" | "dots" | "orbit";

const chevron = Array.from({ length: 9 }, (_, i) => {
  const r = Math.floor(i / 3);
  const c = i % 3;
  return (c + Math.abs(r - 1)) * 90;
});

const ORBIT_ORDER = [0, 1, 2, 5, 8, 7, 6, 3];
const orbit = Array.from({ length: 9 }, (_, i) => {
  const k = ORBIT_ORDER.indexOf(i);
  return k === -1 ? null : k * 110;
});

const GRIDS: Record<Exclude<SpinnerVariant, "ring">, { delays: (number | null)[]; dur: number; round: boolean }> = {
  pixel: { delays: chevron, dur: 650, round: false },
  dots: { delays: chevron, dur: 650, round: true },
  orbit: { delays: orbit, dur: 950, round: false },
};

function Spinner({
  className,
  variant = "ring",
  ...props
}: React.ComponentProps<"svg"> & { variant?: SpinnerVariant }) {
  if (variant === "ring") {
    return (
      <svg
        role="status"
        aria-label="Loading"
        data-slot="spinner"
        data-variant="ring"
        viewBox="0 0 24 24"
        fill="none"
        className={cn("size-4 shrink-0 animate-[spin_700ms_linear_infinite]", className)}
        {...props}
      >
        <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="2.5" opacity="0.18" />
        <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
      </svg>
    );
  }

  const { delays, dur, round } = GRIDS[variant];
  return (
    <svg
      role="status"
      aria-label="Loading"
      data-slot="spinner"
      data-variant={variant}
      viewBox="0 0 15 15"
      fill="currentColor"
      className={cn("size-4 shrink-0", className)}
      {...props}
    >
      {delays.map((delay, i) => (
        <rect
          key={i}
          x={(i % 3) * 5.5}
          y={Math.floor(i / 3) * 5.5}
          width="4"
          height="4"
          rx={round ? 2 : 1}
          style={{
            opacity: delay === null ? 0.07 : 0.15,
            animation: delay === null ? "none" : `pixel-on ${dur}ms ease-in-out ${delay}ms infinite`,
          }}
        />
      ))}
    </svg>
  );
}

export { Spinner };
export type { SpinnerVariant };
