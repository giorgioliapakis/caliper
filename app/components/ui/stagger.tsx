"use client";

import * as React from "react";

import { cn } from "@/lib/utils";
import { useReducedMotion } from "@/hooks/use-reduced-motion";

/* ─────────────────────────────────────────────────────────
 * STAGGER — items arrive one beat apart, to show order
 * Children fade up (the foundation's `fade-up`) 80ms apart when the group
 * mounts. It runs once: after the entrance, children added later simply
 * appear, and re-renders never replay it (change the group's `key` to replay).
 * Reduced motion skips it, delays included (the foundation only clamps
 * durations, so a long delay would otherwise hold items invisible).
 *
 * `Stagger` merges the animation into each child's `style`, so children must
 * be elements that accept one. For rows you render yourself (a table body,
 * a mapped list) use `useStagger(count)` and spread `stagger(i)` instead.
 * ───────────────────────────────────────────────────────── */

const EASE = "cubic-bezier(0.23, 1, 0.32, 1)";

type StaggerOptions = {
  /** gap between items in ms */
  interval?: number;
  /** each item's fade-up in ms */
  duration?: number;
  /** wait before the first item, ms */
  delay?: number;
};

function useStagger(count: number, { interval = 80, duration = 320, delay = 0 }: StaggerOptions = {}) {
  const reduced = useReducedMotion();
  const [done, setDone] = React.useState(false);
  const total = delay + Math.max(0, count - 1) * interval + duration;

  React.useEffect(() => {
    if (done) return;
    const t = setTimeout(() => setDone(true), total + 50);
    return () => clearTimeout(t);
    // the entrance is timed from mount; later count changes don't extend it
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [done]);

  return React.useCallback(
    (index: number): React.CSSProperties | undefined =>
      reduced || done
        ? undefined
        : { animation: `fade-up ${duration}ms ${EASE} ${delay + index * interval}ms both` },
    [reduced, done, duration, delay, interval],
  );
}

function Stagger({
  interval,
  duration,
  delay,
  className,
  children,
  ...props
}: React.ComponentProps<"div"> & StaggerOptions) {
  const items = React.Children.toArray(children).filter(React.isValidElement);
  const stagger = useStagger(items.length, { interval, duration, delay });

  return (
    <div data-slot="stagger" className={cn(className)} {...props}>
      {items.map((child, i) => {
        const element = child as React.ReactElement<{ style?: React.CSSProperties }>;
        const style = stagger(i);
        return style ? React.cloneElement(element, { style: { ...element.props.style, ...style } }) : element;
      })}
    </div>
  );
}

export { Stagger, useStagger };
