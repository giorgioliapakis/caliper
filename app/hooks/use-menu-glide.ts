"use client";

import * as React from "react";

/* ─────────────────────────────────────────────────────────
 * Gliding highlight — the library's signature. Instead of each row painting
 * its own background, one layer glides to whichever row Base UI marks
 * `data-highlighted`, so pointer and keyboard both drive it. Pass the ref to
 * the menu's Popup (Base UI renders Portal > Positioner > Popup); submenus
 * are separate popups with their own layer. The glide runs
 * on transform/size only; rows keep a plain bg-hover fallback that the
 * content suppresses while the layer is in charge.
 * ───────────────────────────────────────────────────────── */

export const GLIDE_TRANSITION =
  "transform 220ms cubic-bezier(0.23,1,0.32,1), width 220ms cubic-bezier(0.23,1,0.32,1), height 220ms cubic-bezier(0.23,1,0.32,1), opacity 150ms ease, background-color 150ms ease";

export const glideLayerClass =
  "pointer-events-none absolute top-0 left-0 rounded-chip bg-hover opacity-0 data-[variant=destructive]:bg-red-tint";

/* rows paint nothing themselves while a glide layer is present */
export const glideContainerClass =
  "relative **:data-[highlighted]:bg-transparent! [&_[data-slot$=sub-trigger][data-popup-open]]:bg-transparent!";

/* the highlighted row that belongs to this menu popup (role="menu"), falling
 * back to the sub-trigger whose submenu is open while the pointer is inside it */
export function findActiveRow(root: HTMLElement) {
  const own = (selector: string) =>
    Array.from(root.querySelectorAll<HTMLElement>(selector)).find(
      (el) => (el.closest('[role="menu"]') ?? root) === root,
    );
  return own("[data-highlighted]") ?? own('[data-slot$="sub-trigger"][data-popup-open]') ?? null;
}

function assignRef<T>(ref: React.Ref<T> | undefined, value: T | null) {
  if (typeof ref === "function") ref(value);
  else if (ref) (ref as React.RefObject<T | null>).current = value;
}

export function useMenuGlide(
  forwardedRef: React.Ref<HTMLDivElement> | undefined,
  find: (root: HTMLElement) => HTMLElement | null = findActiveRow,
) {
  return React.useCallback(
    (node: HTMLDivElement | null) => {
      assignRef(forwardedRef, node);
      if (!node) return;
      const layer = node.querySelector<HTMLElement>(":scope > [data-glide-layer]");
      if (!layer) return;

      let shown = false;
      let hideTimer = 0;

      const place = () => {
        const row = find(node);
        if (!row) {
          /* brief grace period so crossing a separator or label keeps the glide */
          if (shown && !hideTimer) {
            hideTimer = window.setTimeout(() => {
              hideTimer = 0;
              shown = false;
              layer.style.opacity = "0";
            }, 90);
          }
          return;
        }
        window.clearTimeout(hideTimer);
        hideTimer = 0;

        let top = 0;
        let left = 0;
        let el: HTMLElement | null = row;
        while (el && el !== node) {
          top += el.offsetTop;
          left += el.offsetLeft;
          el = el.offsetParent as HTMLElement | null;
        }

        const style = layer.style;
        if (!shown) style.transition = "none";
        style.transform = `translate(${left}px, ${top}px)`;
        style.width = `${row.offsetWidth}px`;
        style.height = `${row.offsetHeight}px`;
        layer.dataset.variant = row.dataset.variant ?? "";
        if (!shown) {
          void layer.offsetWidth; // commit the snap before re-enabling the glide
          style.transition = GLIDE_TRANSITION;
        }
        style.opacity = "1";
        shown = true;
      };

      place();
      const observer = new MutationObserver(place);
      observer.observe(node, {
        subtree: true,
        childList: true,
        attributes: true,
        attributeFilter: ["data-highlighted", "data-popup-open"],
      });
      /* focus moves (e.g. arrowing along a menubar) don't touch attributes */
      node.addEventListener("focusin", place);
      node.addEventListener("focusout", place);
      return () => {
        observer.disconnect();
        node.removeEventListener("focusin", place);
        node.removeEventListener("focusout", place);
        window.clearTimeout(hideTimer);
      };
    },
    [forwardedRef, find],
  );
}
