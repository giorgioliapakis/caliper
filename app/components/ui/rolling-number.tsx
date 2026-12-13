"use client";

import * as React from "react";

import { cn } from "@/lib/utils";
import { useReducedMotion } from "@/hooks/use-reduced-motion";

/* ─────────────────────────────────────────────────────────
 * ROLLING NUMBER — a number that shows *that* it changed
 * Each digit is a column that rolls vertically to its new value: up when the
 * value rises, down when it falls, and digits that didn't change stay put.
 * Columns are keyed from the right, so 999 → 1,000 rolls the three nines over
 * and the new leading 1 rolls in from 0. CSS transitions only, so a new value
 * mid-roll simply retargets. tabular-nums keeps every column the same width.
 *
 * Each column holds 0–9 three times; the resting digit sits in the middle
 * band so a wrap (9 → 0 while rising) keeps rolling the same way, then snaps
 * back to the middle band, invisibly, once the roll ends.
 * ───────────────────────────────────────────────────────── */

const EASE = "cubic-bezier(0.23, 1, 0.32, 1)";
const CELLS = Array.from({ length: 30 }, (_, i) => i % 10);
const MIDDLE = 10;

type Dir = -1 | 0 | 1;

function nextPos(from: number, digit: number, dir: Dir) {
  const bands = [digit, digit + 10, digit + 20];
  if (dir > 0) return bands.find((p) => p > from) ?? digit + 20;
  if (dir < 0) return [...bands].reverse().find((p) => p < from) ?? digit;
  return digit + MIDDLE;
}

function DigitColumn({
  digit,
  dir,
  enter,
  instant,
  duration,
}: {
  digit: number;
  dir: Dir;
  /** mounted after the first render (a new leading digit): roll in from 0 */
  enter: boolean;
  instant: boolean;
  duration: number;
}) {
  const start = enter && !instant ? 0 : digit;
  const [roll, setRoll] = React.useState({ digit: start, pos: start + MIDDLE, animate: false, armed: start === digit });

  /* an entering column paints once at 0, then rolls to its digit */
  React.useEffect(() => {
    if (roll.armed) return;
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => setRoll((r) => ({ ...r, armed: true })));
    });
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
    };
  }, [roll.armed]);

  /* retarget during render: a new digit becomes a new transform */
  if (roll.armed && roll.digit !== digit) {
    setRoll(
      instant
        ? { digit, pos: digit + MIDDLE, animate: false, armed: true }
        : { digit, pos: nextPos(roll.pos, digit, dir || 1), animate: true, armed: true },
    );
  }

  return (
    <span
      className="relative inline-block"
      style={{
        maskImage: "linear-gradient(transparent, #000 0.1em, #000 calc(100% - 0.1em), transparent)",
        WebkitMaskImage: "linear-gradient(transparent, #000 0.1em, #000 calc(100% - 0.1em), transparent)",
      }}
    >
      <span className="invisible">{digit}</span>
      <span
        className="absolute inset-x-0 top-0 flex flex-col"
        style={{
          transform: `translateY(${(-roll.pos * 100) / CELLS.length}%)`,
          transition: roll.animate ? `transform ${duration}ms ${EASE}` : "none",
        }}
        onTransitionEnd={(event) => {
          if (event.target !== event.currentTarget) return;
          /* back to the middle band, no transition: same digit, same pixels */
          setRoll((r) => (r.pos === r.digit + MIDDLE ? r : { ...r, pos: r.digit + MIDDLE, animate: false }));
        }}
      >
        {CELLS.map((n, i) => (
          <span key={i} className="block">
            {n}
          </span>
        ))}
      </span>
    </span>
  );
}

function RollingNumber({
  value,
  format,
  locales = "en-US",
  prefix,
  suffix,
  trend = false,
  duration = 400,
  className,
  style,
  ...props
}: Omit<React.ComponentProps<"span">, "children" | "prefix"> & {
  value: number;
  /** Intl.NumberFormat options, e.g. { style: "currency", currency: "USD" } */
  format?: Intl.NumberFormatOptions;
  /** locale(s) for Intl.NumberFormat. Pinned by default so server and client agree. */
  locales?: Intl.LocalesArgument;
  /** static text before the number (not rolled) */
  prefix?: React.ReactNode;
  /** static text after the number (not rolled) */
  suffix?: React.ReactNode;
  /** briefly tint the number green on a rise, red on a fall */
  trend?: boolean;
  /** roll duration in ms */
  duration?: number;
}) {
  const reduced = useReducedMotion();
  const formatted = new Intl.NumberFormat(locales, format).format(value);

  /* previous value → direction; `changes` counts updates (0 = first render) */
  const [track, setTrack] = React.useState({ value, dir: 0 as Dir, changes: 0 });
  if (track.value !== value && !(Number.isNaN(track.value) && Number.isNaN(value))) {
    setTrack({ value, dir: value > track.value ? 1 : -1, changes: track.changes + 1 });
  }

  /* the trend tint fades out once the roll has landed */
  const [settled, setSettled] = React.useState(0);
  const flashing = trend && track.changes !== settled && track.dir !== 0;
  React.useEffect(() => {
    if (!trend || track.changes === 0) return;
    const t = setTimeout(() => setSettled(track.changes), duration + 250);
    return () => clearTimeout(t);
  }, [trend, track.changes, duration]);

  const chars = Array.from(formatted);

  return (
    <span
      data-slot="rolling-number"
      data-trend={flashing ? (track.dir > 0 ? "up" : "down") : undefined}
      className={cn("inline-block whitespace-pre tabular-nums", className)}
      style={{
        color: flashing ? (track.dir > 0 ? "var(--green)" : "var(--red)") : undefined,
        transition: `color ${flashing ? 120 : 600}ms ease`,
        ...style,
      }}
      {...props}
    >
      {/* screen readers get the settled value once; the digit strips are hidden */}
      <span className="sr-only">
        {prefix}
        {formatted}
        {suffix}
      </span>
      <span aria-hidden>
        {prefix}
        {chars.map((ch, i) => {
          const fromRight = chars.length - 1 - i;
          if (ch >= "0" && ch <= "9") {
            return (
              <DigitColumn
                key={`${fromRight}-d`}
                digit={+ch}
                dir={track.dir}
                enter={track.changes > 0}
                instant={reduced}
                duration={duration}
              />
            );
          }
          /* typographic minus for a leading sign */
          return <span key={`${fromRight}-${ch}`}>{ch === "-" ? "−" : ch}</span>;
        })}
        {suffix}
      </span>
    </span>
  );
}

export { RollingNumber };
