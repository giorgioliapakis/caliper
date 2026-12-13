import * as React from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

function subscribe(onChange: () => void) {
  const mql = window.matchMedia(QUERY);
  mql.addEventListener("change", onChange);
  return () => mql.removeEventListener("change", onChange);
}

/* True when the user asks for less motion. The foundation already clamps CSS
 * durations, so reach for this where JS decides what moves: staggered delays,
 * rolling digits, anything scheduled with timers. Reads the media query
 * through useSyncExternalStore, so the server (and the first hydration pass)
 * answers `false` and it follows the OS setting live. */
export function useReducedMotion() {
  return React.useSyncExternalStore(
    subscribe,
    () => window.matchMedia(QUERY).matches,
    () => false,
  );
}
